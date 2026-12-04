# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

"""Connector for ready compressed histories and their GPU read leases."""

import json
from collections import Counter
from collections.abc import Mapping
from dataclasses import dataclass, field
from math import lcm
from time import monotonic
from typing import TYPE_CHECKING, Any
from uuid import uuid4

from vllm.agentic_kv.cpu_checkpoints import CopyTicket, CPUCheckpointCopies
from vllm.agentic_kv.cpu_placement import CPUPlacement, RetireTicket, StageTicket
from vllm.agentic_kv.gdn import ResidentGDN
from vllm.agentic_kv.history import (
    HistoryDescriptor,
    HistoryKey,
    HistoryLease,
    SavedHistory,
)
from vllm.agentic_kv.save import AsyncSave, SaveJob
from vllm.agentic_kv.store import HistoryStore
from vllm.distributed.kv_transfer.kv_connector.v1.base import (
    KVConnectorBase_V1,
    KVConnectorMetadata,
    KVConnectorRole,
    KVConnectorWorkerMetadata,
    SupportsHMA,
)
from vllm.logger import init_logger
from vllm.v1.core.external_prefix_manager import (
    ExternalPrefixFullAttentionManager,
    ExternalPrefixGDNManager,
    configure_external_prefix_groups,
    register_external_prefix_coverage,
    withdraw_external_prefix_coverage,
)
from vllm.v1.kv_cache_interface import KVCacheGroupRole, MambaSpec
from vllm.v1.request import RequestStatus

if TYPE_CHECKING:
    import torch

    from vllm.agentic_kv.attention.plans import HistoryLayer
    from vllm.agentic_kv.cpu_storage import CPUHistoryStorage
    from vllm.agentic_kv.research.observations import QueryObservations
    from vllm.agentic_kv.save import SaveCodec
    from vllm.agentic_kv.worker import ResidentDecode
    from vllm.config import VllmConfig
    from vllm.v1.core.kv_cache_manager import KVCacheBlocks, KVCacheManager
    from vllm.v1.core.sched.output import SchedulerOutput
    from vllm.v1.kv_cache_interface import KVCacheConfig
    from vllm.v1.outputs import KVConnectorOutput
    from vllm.v1.request import Request

logger = init_logger(__name__)


@dataclass
class AgenticKVMetadata(KVConnectorMetadata):
    histories: dict[str, HistoryDescriptor]
    continuing_histories: dict[str, HistoryDescriptor] = field(default_factory=dict)
    save_job: SaveJob | None = None
    retired_histories: tuple[HistoryDescriptor, ...] = ()
    stages: tuple[StageTicket, ...] = ()
    retired_gpu: tuple[RetireTicket, ...] = ()
    checkpoint_copies: tuple[CopyTicket, ...] = ()
    discarded_checkpoint_sources: tuple[str, ...] = ()

    def get_external_prefix_lengths(self) -> dict[str, int]:
        return {
            req_id: history.key.prefix_tokens
            for req_id, history in self.histories.items()
        }


@dataclass
class AgenticKVReady(KVConnectorWorkerMetadata):
    histories: tuple[tuple[HistoryDescriptor, int], ...]
    disposed: tuple[HistoryDescriptor, ...] = ()
    gpu_sizes: tuple[tuple[str, int], ...] = ()
    staged: tuple[tuple[StageTicket, bool, int], ...] = ()
    gpu_disposed: tuple[RetireTicket, ...] = ()
    copied_checkpoints: tuple[CopyTicket, ...] = ()

    def aggregate(self, other: KVConnectorWorkerMetadata) -> KVConnectorWorkerMetadata:
        raise ValueError("Agentic KV readiness requires exactly one worker")


@dataclass
class _Admission:
    lease: HistoryLease
    allocated: bool = False
    submitted: bool = False
    use_external: bool = True


class AgenticKVConnector(KVConnectorBase_V1, SupportsHMA):
    @classmethod
    def get_kv_cache_memory_reservation(cls, vllm_config: "VllmConfig") -> int:
        from vllm.agentic_kv.memory import bank_memory_plan

        plan = bank_memory_plan(vllm_config)
        return plan.reserved_bytes if plan is not None else 0

    @classmethod
    def prepare_model_load(cls, vllm_config: "VllmConfig") -> None:
        transfer = vllm_config.kv_transfer_config
        assert transfer is not None
        if transfer.kv_connector_extra_config.get("experimental_startup") is True:
            from vllm.agentic_kv.startup import prepare_backend

            prepare_backend(vllm_config)

    @classmethod
    def configure_kv_cache_groups(
        cls, vllm_config: "VllmConfig", kv_cache_config: "KVCacheConfig"
    ) -> "KVCacheConfig":
        transfer = vllm_config.kv_transfer_config
        assert transfer is not None
        extra = transfer.kv_connector_extra_config
        if extra.get("experimental_startup") is not True:
            return kv_cache_config
        configured = configure_external_prefix_groups(
            kv_cache_config, enable_gdn=bool(extra.get("resident_gdn_max_checkpoints"))
        )
        boundary = lcm(
            *(g.kv_cache_spec.block_size for g in configured.kv_cache_groups)
        )
        limit = extra.get("resident_save_max_tokens", 0)
        model = vllm_config.model_config
        if (
            type(limit) is not int
            or limit < boundary
            or (model is not None and model.max_model_len <= boundary)
        ):
            raise ValueError(
                f"Agentic KV startup must allow saving one {boundary}-token boundary"
            )
        return configured

    def __init__(
        self,
        vllm_config: "VllmConfig",
        role: KVConnectorRole,
        kv_cache_config: "KVCacheConfig",
    ) -> None:
        super().__init__(vllm_config, role, kv_cache_config)
        self._resident_decode: ResidentDecode | None = None
        self._research_observations: QueryObservations | None = None
        self._ready_histories: list[tuple[HistoryDescriptor, int]] = []
        self._disposed_histories: list[HistoryDescriptor] = []
        self._cpu_storage: CPUHistoryStorage | None = None
        self._cpu_placement: CPUPlacement | None = None
        self._cpu_copies: CPUCheckpointCopies | None = None
        self._cpu_copy_results: list[CopyTicket] = []
        self._cpu_preempted_sources: set[str] = set()
        self._cpu_gpu_sizes: dict[str, int] = {}
        self._cpu_stage_results: list[tuple[StageTicket, bool, int]] = []
        self._cpu_gpu_disposed: list[RetireTicket] = []
        self._cpu_stage_commands: list[StageTicket] = []
        if not vllm_config.use_v2_model_runner or vllm_config.speculative_config:
            raise ValueError("Agentic KV requires v2 runner without speculation")
        parallel = vllm_config.parallel_config
        if any(
            getattr(parallel, name) != 1
            for name in (
                "tensor_parallel_size",
                "pipeline_parallel_size",
                "decode_context_parallel_size",
                "prefill_context_parallel_size",
                "data_parallel_size",
            )
        ):
            raise ValueError("Agentic KV currently requires single-worker execution")
        extra = self._kv_transfer_config.kv_connector_extra_config
        self._startup = extra.get("experimental_startup") is True
        self._resident_decode_enabled = (
            extra.get("experimental_resident_decode") is True
        )
        self._resident_prefill_max_queries = extra.get(
            "resident_prefill_max_queries", 1
        )
        if (
            type(self._resident_prefill_max_queries) is not int
            or self._resident_prefill_max_queries < 1
        ):
            raise ValueError("resident_prefill_max_queries must be a positive integer")
        if role == KVConnectorRole.WORKER and not self._resident_decode_enabled:
            raise NotImplementedError("Agentic KV worker reader is not installed")
        self.namespace = extra["history_namespace"]
        if not isinstance(self.namespace, str) or not self.namespace:
            raise ValueError(
                "history_namespace must identify this engine/configuration"
            )
        from vllm.agentic_kv.memory import bank_memory_plan

        plan = bank_memory_plan(vllm_config)
        self._retain_gdn = extra.get("resident_retain_gdn_checkpoints", False)
        if type(self._retain_gdn) is not bool:
            raise ValueError("resident_retain_gdn_checkpoints must be a boolean")
        self._cpu_bytes = extra.get("cpu_bank_bytes", 0)
        self._cpu_mode = bool(self._cpu_bytes)
        self._cpu_gpu_entries = extra.get("cpu_gpu_max_entries", 2)
        if (
            type(self._cpu_bytes) is not int
            or self._cpu_bytes < 0
            or type(self._cpu_gpu_entries) is not int
            or self._cpu_gpu_entries <= 0
        ):
            raise ValueError("CPU bank requires bounded host and GPU capacities")
        if self._cpu_mode and (
            not self._retain_gdn
            or extra.get("resident_save_codec") != "research"
            or extra.get("resident_compressed_pages") is not True
            or plan is None
        ):
            raise ValueError("CPU bank requires paged research encoding and paired GDN")
        self._cpu_gpu_capacity = (
            plan.history_bytes - extra.get("resident_save_candidate_bytes", 0)
            if self._cpu_mode and plan is not None
            else 0
        )
        if self._cpu_mode and self._cpu_gpu_capacity <= 0:
            raise ValueError(
                "GPU bank budget must cover encoder output and staged histories"
            )
        cpu_directory_bytes = self._cpu_bytes
        if self._cpu_mode:
            from vllm.agentic_kv.cpu_storage import CPU_STORAGE_WORKSPACE_BYTES

            cpu_directory_bytes -= CPU_STORAGE_WORKSPACE_BYTES
            if cpu_directory_bytes <= 0:
                raise ValueError(
                    "CPU bank budget must include fixed transfer workspace"
                )
        self.history_store = HistoryStore(
            max(
                cpu_directory_bytes,
                extra.get("resident_save_candidate_bytes", 0)
                * (extra["history_max_entries"] + 1),
            )
            if self._cpu_mode
            else plan.history_bytes
            if plan is not None
            else extra["history_capacity_bytes"],
            extra["history_max_entries"],
            replacement_slots=int(self._retain_gdn and not self._cpu_mode),
        )
        self._admissions: dict[str, _Admission] = {}
        self._awaiting_completion: set[str] = set()
        self._save_tokens = extra.get("resident_save_max_tokens", 0)
        self._save_bytes = extra.get("resident_save_candidate_bytes", 0)
        self._gdn_capacity = extra.get("resident_gdn_max_checkpoints", 0)
        groups = kv_cache_config.kv_cache_groups
        self._gdn_groups = tuple(
            i
            for i, group in enumerate(groups)
            if group.role == KVCacheGroupRole.EXTERNAL_PREFIX_GDN
        )
        attention_groups = [i for i in range(len(groups)) if i not in self._gdn_groups]
        self._save_group = attention_groups[0] if len(attention_groups) == 1 else None
        self._gdn: ResidentGDN | None = None
        if (
            type(self._save_tokens) is not int
            or type(self._save_bytes) is not int
            or min(self._save_tokens, self._save_bytes) < 0
            or bool(self._save_tokens) != bool(self._save_bytes)
            or self._save_tokens
            and (
                not self._resident_decode_enabled
                or self._save_group is None
                or self._save_bytes > self.history_store.capacity_bytes
            )
        ):
            raise ValueError(
                "async save requires one resident attention group and bounded capacity"
            )
        if (
            type(self._gdn_capacity) is not int
            or self._gdn_capacity < 0
            or bool(self._gdn_capacity) != bool(self._gdn_groups)
            or self._gdn_capacity
            and not self._save_tokens
        ):
            raise ValueError("hybrid async save requires a bounded GDN checkpoint pool")
        if self._retain_gdn and not self._gdn_groups:
            raise ValueError("retained GDN checkpoints require hybrid cache groups")
        if self._startup and not self._save_tokens:
            raise ValueError("Agentic KV startup requires bounded asynchronous saves")
        self._pending_save: SaveJob | None = None
        self._pending_save_started: float | None = None
        self.save_admission_counts: Counter[str] = Counter()
        self._send_save = False
        self._save_caches: dict[str, torch.Tensor] | None = None
        self._cpu_gdn_caches: dict[int, dict[str, tuple[torch.Tensor, ...]]] = {}
        self._saver: AsyncSave | None = None

    @property
    def requires_kv_delivery(self) -> bool:
        return False

    def has_pending_push_work(self) -> bool:
        return (
            (self._cpu_copies is not None and self._cpu_copies.pending_work)
            or (self._cpu_placement is not None and self._cpu_placement.pending_work)
            or self._pending_save is not None
            or (self._retain_gdn and bool(self.history_store.disposable()))
        )

    def has_pending_block_frees(self) -> bool:
        return self.has_pending_push_work()

    def bind_kv_cache_manager(self, kv_cache_manager: "KVCacheManager") -> None:
        groups = kv_cache_manager.coordinator.single_type_managers
        if (
            not groups
            or any(
                not isinstance(
                    g, (ExternalPrefixFullAttentionManager, ExternalPrefixGDNManager)
                )
                for g in groups
            )
            or kv_cache_manager.use_eagle
            or kv_cache_manager.coordinator.num_reprefillable_tokens
            or any(g.dcp_world_size != 1 or g.pcp_world_size != 1 for g in groups)
        ):
            raise ValueError("Agentic KV requires configured external prefix groups")
        if self._gdn_groups:
            if not kv_cache_manager.enable_caching:
                raise ValueError("GDN checkpoints require native prefix caching")
            pool = kv_cache_manager.block_pool
            headroom = 0
            if self._retain_gdn and self._startup:
                # Leave full-context native capacity for the admitted sequences
                # plus the one delayed-free source save. Native allocation and
                # preemption still make every request-level decision.
                per_request = sum(
                    4
                    if i in self._gdn_groups
                    else (kv_cache_manager.max_model_len + g.block_size - 1)
                    // g.block_size
                    for i, g in enumerate(groups)
                )
                headroom = (
                    self._vllm_config.scheduler_config.max_num_seqs + 1
                ) * per_request
            self._gdn = ResidentGDN(
                pool,
                self._gdn_groups,
                self._gdn_capacity,
                lcm(pool.hash_block_size, *(g.block_size for g in groups)),
                min(self._save_tokens, kv_cache_manager.max_model_len - 1),
                published_capacity=(
                    self._cpu_gpu_entries
                    if self._cpu_mode
                    else self.history_store.storage_max_entries
                    if self._retain_gdn
                    else 0
                ),
                native_headroom=headroom,
            )
            if self._retain_gdn:
                logger.info(
                    "Agentic KV retained GDN: at most %d pinned native blocks "
                    "including candidates/replacement overlap; %d native "
                    "serving/source blocks reserved as startup headroom",
                    self._gdn.max_pinned_blocks,
                    headroom,
                )
        if self._cpu_mode:
            assert self._gdn is not None
            self._cpu_placement = CPUPlacement(
                self._gdn,
                self._cpu_gpu_capacity,
                self._cpu_gpu_entries,
                native_headroom=headroom,
            )
            self._cpu_copies = CPUCheckpointCopies(
                self._gdn, 2, native_headroom=headroom
            )
        super().bind_kv_cache_manager(kv_cache_manager)

    def get_num_new_matched_tokens(
        self, request: "Request", num_computed_tokens: int
    ) -> tuple[int | None, bool]:
        manager = self._kv_cache_manager
        assert manager is not None
        req_id = request.request_id
        if req_id in self._awaiting_completion:
            raise ValueError("finished request is awaiting reader completion")
        # Resume conservatively through native recomputation. A previously
        # submitted lease stays held until finish, including in-flight readers.
        if (
            num_computed_tokens
            or request.num_preemptions
            or request.sampling_params is None
            or request.sampling_params.prompt_logprobs is not None
            or request.mm_features
            or request.prompt_embeds is not None
            or request.lora_request is not None
        ):
            withdraw_external_prefix_coverage(manager, req_id)
            state = self._admissions.get(req_id)
            if state is not None:
                state.use_external = False
                if not state.submitted:
                    self.history_store.release(state.lease)
                    del self._admissions[req_id]
            return 0, False
        lease = self.history_store.acquire_matching(
            req_id,
            self.namespace,
            request.block_hashes,
            manager.block_pool.hash_block_size,
            request.num_prompt_tokens,
        )
        if lease is None:
            return 0, False
        if self._cpu_mode:
            descriptor = HistoryDescriptor.from_history(lease.history)
            estimate = self._cpu_gpu_sizes.get(descriptor.entry_id)
            if (
                estimate is None
                or request.resumable
                or request.num_prompt_tokens - lease.history.prefix_tokens
                > self._resident_prefill_max_queries
            ):
                self.history_store.release(lease)
                self._admissions.pop(req_id, None)
                return 0, False
            assert self._cpu_placement is not None
            self._admissions.setdefault(req_id, _Admission(lease))
            status = self._cpu_placement.ensure(
                descriptor, estimate, self.history_store.is_leased
            )
            if status != "ready":
                if status == "pending":
                    return None, False
                self.history_store.release(lease)
                del self._admissions[req_id]
                return 0, False
        gdn_blocks = None
        if self._gdn is not None:
            key = lease.history.key
            assert key is not None  # acquire_matching requires a keyed history.
            checkpoint = self._gdn.lookup(
                key.prefix_tokens,
                key.prefix_hash,
                entry_id=lease.history.entry_id if self._retain_gdn else None,
            )
            if checkpoint is None:
                # An unavailable checkpoint invalidates the pending admission.
                withdraw_external_prefix_coverage(manager, req_id)
                self._admissions.pop(req_id, None)
                self.history_store.release(lease)
                return 0, False
            gdn_blocks = checkpoint.blocks
        if self._resident_decode_enabled and (
            request.resumable
            or request.num_prompt_tokens - lease.history.prefix_tokens
            > self._resident_prefill_max_queries
        ):
            if req_id in self._admissions:
                raise ValueError("retry changed resident prefill eligibility")
            self.history_store.release(lease)
            return 0, False
        try:
            register_external_prefix_coverage(
                manager, request, lease.history.prefix_tokens, gdn_blocks=gdn_blocks
            )
        except Exception:
            if req_id not in self._admissions:
                self.history_store.release(lease)
            raise
        self._admissions.setdefault(req_id, _Admission(lease))
        return lease.history.prefix_tokens, False

    def update_state_after_alloc(
        self, request: "Request", blocks: "KVCacheBlocks", num_external_tokens: int
    ) -> None:
        state = self._admissions.get(request.request_id)
        if num_external_tokens:
            if (
                state is None
                or not state.use_external
                or (num_external_tokens != state.lease.history.prefix_tokens)
            ):
                raise ValueError("allocation does not match the leased history")
            state.allocated = True

    def build_connector_meta(
        self, scheduler_output: "SchedulerOutput"
    ) -> AgenticKVMetadata:
        if self._gdn is not None:
            preempted = scheduler_output.preempted_req_ids or set()
            if self._cpu_mode:
                self._cpu_preempted_sources.update(preempted)
            for req_id in preempted:
                self._gdn.discard(req_id)
            blocks = scheduler_output.kv_connector_block_state
            if blocks is not None:
                for req_id, offers in blocks.boundary_state_offloads.items():
                    if (
                        req_id in blocks.req_ids
                        and (
                            req_id not in self._admissions
                            or self._retain_gdn
                            and self._admissions[req_id].use_external
                        )
                        and req_id not in preempted
                        and req_id not in self._cpu_preempted_sources
                        and req_id not in scheduler_output.finished_req_ids
                    ):
                        prior = self._gdn.captured.get(req_id)
                        self._gdn.capture(
                            req_id,
                            offers,
                            approximate=req_id in self._admissions,
                        )
                        checkpoint = self._gdn.captured.get(req_id)
                        if (
                            self._cpu_copies is not None
                            and checkpoint is not None
                            and checkpoint is not prior
                        ):
                            self._cpu_copies.capture(req_id, checkpoint)
        histories = {}
        for req in scheduler_output.scheduled_new_reqs:
            state = self._admissions.get(req.req_id)
            if state is not None and state.use_external:
                if not state.allocated:
                    raise ValueError("external history scheduled before allocation")
                histories[req.req_id] = HistoryDescriptor.from_history(
                    state.lease.history
                )
                state.submitted = True
        continuing = {}
        for req_id in scheduler_output.num_scheduled_tokens.keys() - histories.keys():
            state = self._admissions.get(req_id)
            if state is not None and state.submitted and state.use_external:
                continuing[req_id] = HistoryDescriptor.from_history(state.lease.history)
        save_job = self._pending_save if self._send_save else None
        self._send_save = False
        retired = []
        for history in self.history_store.disposable() if self._retain_gdn else ():
            descriptor = HistoryDescriptor.from_history(history)
            if self._cpu_placement is not None and self._cpu_placement.contains(
                descriptor
            ):
                self._cpu_placement.retire(descriptor, self.history_store.is_leased)
            else:
                retired.append(descriptor)
        stages, retired_gpu = (
            self._cpu_placement.take_operations() if self._cpu_placement else ((), ())
        )
        return AgenticKVMetadata(
            histories,
            continuing,
            save_job,
            tuple(retired),
            stages,
            retired_gpu,
            self._cpu_copies.take_operations() if self._cpu_copies else (),
            tuple(scheduler_output.preempted_req_ids or ()) if self._cpu_mode else (),
        )

    def request_finished(
        self, request: "Request", block_ids: list[int]
    ) -> tuple[bool, dict[str, Any] | None]:
        self._cpu_preempted_sources.discard(request.request_id)
        state = self._admissions.get(request.request_id)
        if state is None:
            queued = self._queue_save(request, block_ids)
            if not queued and self._gdn is not None:
                self._gdn.discard(request.request_id)
            return queued, None
        if not state.submitted:
            self.history_store.release(state.lease)
            del self._admissions[request.request_id]
            return False, None
        if self._retain_gdn and state.use_external:
            if self._queue_save(request, block_ids):
                return True, None
            assert self._gdn is not None
            self._gdn.discard(request.request_id)
        self._awaiting_completion.add(request.request_id)
        return True, None

    def request_finished_all_groups(
        self, request: "Request", block_ids: tuple[list[int], ...]
    ) -> tuple[bool, dict[str, Any] | None]:
        return self.request_finished(
            request, block_ids[self._save_group] if self._save_group is not None else []
        )

    def _record_save_admission(self, request: "Request", reason: str, **fields) -> None:
        self.save_admission_counts[reason] += 1
        if self._save_tokens:
            logger.info(
                "AGENTIC_SAVE_ADMISSION %s",
                json.dumps(
                    dict(request_id=request.request_id, reason=reason, **fields)
                ),
            )

    def _save_source_fields(self, job: SaveJob) -> dict[str, int]:
        assert self._save_group is not None and self._kv_cache_manager is not None
        group = self._kv_cache_config.kv_cache_groups[self._save_group]
        spec = group.kv_cache_spec
        specs = getattr(spec, "kv_cache_specs", None)
        page_bytes = (
            sum(s.page_size_bytes for s in specs.values())
            if specs is not None
            else spec.page_size_bytes * len(group.layer_names)
        )
        blocks = set(job.source_block_ids or job.block_ids)
        blocks.discard(self._kv_cache_manager.block_pool.null_block.block_id)
        return dict(
            attention_source_blocks=len(blocks),
            attention_source_bytes=len(blocks) * page_bytes,
            checkpoint_source_blocks=len({b for _, b in job.gdn_blocks}),
        )

    def _queue_save(self, request: "Request", block_ids: list[int]) -> bool:
        def decline(reason: str) -> bool:
            self._record_save_admission(request, reason)
            return False

        if not self._save_tokens:
            return decline("disabled")
        if self._cpu_mode and request.num_preemptions:
            return decline("preempted_source")
        if self._pending_save is not None:
            return decline("busy")
        if not block_ids:
            return decline("no_source_blocks")
        if (
            request.status
            not in (
                RequestStatus.FINISHED_STOPPED,
                RequestStatus.FINISHED_LENGTH_CAPPED,
            )
            or request.resumable
            or request.sampling_params is None
            or request.mm_features
            or request.prompt_embeds is not None
            or request.lora_request is not None
        ):
            return decline("unsupported_request")
        manager = self._kv_cache_manager
        assert manager is not None
        assert self._save_group is not None
        page = self._kv_cache_config.kv_cache_groups[
            self._save_group
        ].kv_cache_spec.block_size
        hash_size = manager.block_pool.hash_block_size
        alignment = lcm(page, hash_size)
        computed = request.num_computed_tokens - request.num_in_flight_tokens
        state = self._admissions.get(request.request_id)
        base = state.lease.history if state is not None and state.use_external else None
        base_tokens = base.prefix_tokens if base is not None else 0
        prefix = (
            min(
                self._save_tokens,
                computed,
                request.num_tokens,
                manager.max_model_len - 1,
                base_tokens + len(block_ids) * page,
                len(request.block_hashes) * hash_size,
            )
            // alignment
            * alignment
        )
        if prefix <= base_tokens:
            return decline("no_new_whole_pages")
        if self._gdn is not None:
            checkpoint = self._gdn.captured.get(request.request_id)
            if checkpoint is None or checkpoint.tokens > prefix:
                return decline("no_compatible_checkpoint")
            prefix = checkpoint.tokens
            if not checkpoint.matches(request.block_hashes[prefix // hash_size - 1]):
                return decline("checkpoint_hash_mismatch")
        if prefix <= base_tokens:
            return decline("no_new_checkpoint_pages")
        source = tuple(block_ids[: (prefix - base_tokens) // page])
        if manager.block_pool.null_block.block_id in source:
            return decline("invalid_source_blocks")
        entry_id = uuid4().hex
        descriptor = HistoryDescriptor(
            entry_id,
            entry_id,
            page,
            HistoryKey(
                self.namespace,
                hash_size,
                prefix,
                request.block_hashes[prefix // hash_size - 1],
            ),
        )
        replacement = base
        research = (
            self._kv_transfer_config.kv_connector_extra_config.get(
                "resident_save_codec"
            )
            == "research"
        )
        if (self._retain_gdn or research) and replacement is None:
            lease = self.history_store.acquire_matching(
                request.request_id,
                self.namespace,
                request.block_hashes,
                hash_size,
                prefix + 1,
            )
            if lease is not None:
                replacement = lease.history
                self.history_store.release(lease)
                if research:
                    # Native-first returns have no compressed reader lease.
                    # Keep the old packet rather than rerank its positions.
                    logger.info(
                        "RESEARCH_SAVE_SKIPPED request=%s reason=native_return_keeps_"
                        "published_rows history=%s",
                        request.request_id,
                        replacement.entry_id,
                    )
                    return decline("preserve_published_rows")
        if not self.history_store.reserve(
            entry_id,
            self._save_bytes,
            replaces=replacement.entry_id
            if self._retain_gdn and replacement and not self._cpu_mode
            else None,
        ):
            if (
                self._cpu_mode
                and (victim := self.history_store.eviction_candidate()) is not None
            ):
                self.history_store.evict(victim.entry_id)
            return decline("history_capacity")
        saved_gdn_blocks: tuple[tuple[int, int], ...] = ()
        if self._cpu_mode:
            assert self._gdn is not None
            saved_gdn_blocks = tuple(
                (g, b.block_id)
                for g, b in self._gdn.captured[request.request_id].blocks.items()
            )
        self._pending_save = SaveJob(
            request.request_id,
            descriptor,
            source,
            self._save_bytes,
            HistoryDescriptor.from_history(base) if base is not None else None,
            tuple(block_ids),
            computed,
            saved_gdn_blocks,
            tuple(
                HistoryKey(
                    self.namespace,
                    hash_size,
                    tokens,
                    request.block_hashes[tokens // hash_size - 1],
                )
                for tokens in range(base_tokens + page, prefix + 1, page)
            )
            if self._cpu_mode
            else (),
        )
        self._pending_save_started = monotonic()
        self._record_save_admission(
            request,
            "accepted",
            prefix_tokens=prefix,
            **self._save_source_fields(self._pending_save),
        )
        self._send_save = True
        return True

    def update_connector_output(self, connector_output: "KVConnectorOutput") -> None:
        save = self._pending_save
        finished_sending = connector_output.finished_sending or ()
        worker_meta = connector_output.kv_connector_worker_meta
        if worker_meta is not None:
            if not isinstance(worker_meta, AgenticKVReady):
                raise TypeError("unexpected Agentic KV readiness metadata")
            self._cpu_gpu_sizes.update(worker_meta.gpu_sizes)
            if self._cpu_copies is not None:
                for copy_ticket in worker_meta.copied_checkpoints:
                    self._cpu_copies.acknowledge(copy_ticket)
            if self._cpu_placement is not None:
                for ticket, success, num_bytes in worker_meta.staged:
                    accepted = self._cpu_placement.acknowledge_stage(
                        ticket, success, num_bytes
                    )
                    if accepted and not success:
                        self._cpu_gpu_sizes.pop(ticket.descriptor.entry_id, None)
                        for req_id, state in tuple(self._admissions.items()):
                            if (
                                state.lease.history.entry_id
                                == ticket.descriptor.entry_id
                                and not state.submitted
                            ):
                                self.history_store.release(state.lease)
                                del self._admissions[req_id]
                        self.history_store.evict(ticket.descriptor.entry_id)
                for retire_ticket in worker_meta.gpu_disposed:
                    self._cpu_placement.acknowledge_disposed(retire_ticket)
            for descriptor in worker_meta.disposed:
                for history in self.history_store.disposable():
                    if HistoryDescriptor.from_history(history) == descriptor:
                        if self._gdn is not None and not self._cpu_mode:
                            self._gdn.discard_history(history.entry_id)
                        self._cpu_gpu_sizes.pop(history.entry_id, None)
                        self.history_store.confirm_disposed(history)
                        break
            for descriptor, num_bytes in worker_meta.histories:
                if descriptor.key.namespace != self.namespace:
                    raise ValueError("ready history namespace does not match scheduler")
                history = SavedHistory(
                    entry_id=descriptor.entry_id,
                    prefix_tokens=descriptor.key.prefix_tokens,
                    block_size=descriptor.block_size,
                    bank_version=descriptor.bank_version,
                    resident_bytes=num_bytes,
                    payload=None,
                    key=descriptor.key,
                )
                job_id = history.entry_id
                if save is not None and job_id == save.descriptor.entry_id:
                    if (
                        descriptor != save.descriptor
                        or save.request_id not in finished_sending
                    ):
                        raise ValueError("ready save does not match its native hold")
                    if self._retain_gdn and not self._cpu_mode:
                        assert self._gdn is not None and history.key is not None
                        self._gdn.validate_publication(
                            save.request_id, job_id, history.key
                        )
                    self.history_store.publish(job_id, history)
                    if self._retain_gdn:
                        assert self._gdn is not None and history.key is not None
                        if self._cpu_mode:
                            self._gdn.discard(save.request_id)
                        else:
                            self._gdn.publish(save.request_id, job_id, history.key)
                    logger.debug(
                        "Agentic KV published request=%s history=%s prefix=%d bytes=%d",
                        save.request_id,
                        job_id,
                        history.prefix_tokens,
                        num_bytes,
                    )
                    continue
                if self._gdn is not None and not self._cpu_mode:
                    raise ValueError("hybrid readiness requires a native checkpoint")
                if not self.history_store.reserve(job_id, num_bytes):
                    if self._cpu_mode:
                        self._cpu_gpu_sizes.pop(job_id, None)
                        if (
                            victim := self.history_store.eviction_candidate()
                        ) is not None:
                            self.history_store.evict(victim.entry_id)
                        continue
                    raise ValueError("ready history exceeds scheduler capacity")
                try:
                    self.history_store.publish(job_id, history)
                except Exception:
                    self.history_store.abort(job_id)
                    raise
        for req_id in finished_sending:
            if save is not None and req_id == save.request_id:
                assert self._pending_save_started is not None
                logger.info(
                    "AGENTIC_SAVE_COMPLETION %s",
                    json.dumps(
                        dict(
                            request_id=req_id,
                            pending_seconds=monotonic() - self._pending_save_started,
                            worker_reported_ready=worker_meta is not None
                            and any(
                                d == save.descriptor for d, _ in worker_meta.histories
                            ),
                            **self._save_source_fields(save),
                        )
                    ),
                )
                self.history_store.abort(save.descriptor.entry_id)
                if self._gdn is not None:
                    self._gdn.discard(req_id)
                if (released_state := self._admissions.pop(req_id, None)) is not None:
                    self.history_store.release(released_state.lease)
                self._pending_save = None
                self._pending_save_started = None
                continue
            if req_id not in self._awaiting_completion:
                raise ValueError("unexpected history reader completion")
            self.history_store.release(self._admissions.pop(req_id).lease)
            self._awaiting_completion.remove(req_id)

    def install_resident_decode(self, worker: "ResidentDecode") -> None:
        """Install a bounded worker catalog before admission."""
        if self.role != KVConnectorRole.WORKER or self._resident_decode is not None:
            raise ValueError("resident decode requires an unbound worker connector")
        if worker.namespace != self.namespace:
            raise ValueError("resident history namespace does not match this worker")
        if (
            worker.capacity_bytes > self.history_store.capacity_bytes
            or worker.max_entries > self.history_store.storage_max_entries
        ):
            raise ValueError("resident worker capacity exceeds scheduler budget")
        model_config = self._vllm_config.model_config
        scheduler_config = self._vllm_config.scheduler_config
        max_queries = min(
            scheduler_config.max_num_seqs * self._resident_prefill_max_queries,
            scheduler_config.max_num_batched_tokens,
        )
        if (
            model_config is None
            or worker.planner.max_batch < max_queries
            or worker.planner.max_seq_len < model_config.max_model_len
            or worker.planner.copy_slots < self._vllm_config.max_concurrent_batches
        ):
            raise ValueError(
                "resident planner capacity does not cover native execution"
            )
        self._resident_decode = worker

    def register_kv_caches(self, kv_caches: dict[str, "torch.Tensor"]) -> None:
        if self._cpu_mode:
            for group_id in self._gdn_groups:
                names = self._kv_cache_config.kv_cache_groups[group_id].layer_names
                spec = self._kv_cache_config.kv_cache_groups[group_id].kv_cache_spec
                if not isinstance(spec, MambaSpec):
                    raise ValueError(
                        "CPU checkpoints require native Mamba cache geometry"
                    )
                states = {}
                for name in names:
                    # Native layer binding interprets the raw connector allocation.
                    layer = self._vllm_config.compilation_config.static_forward_context[
                        name
                    ]
                    views = tuple(layer.kv_cache)
                    if len(views) != len(spec.shapes) or any(
                        tensor.shape[1:] != shape or tensor.dtype != dtype
                        for tensor, shape, dtype in zip(views, spec.shapes, spec.dtypes)
                    ):
                        raise ValueError(
                            "CPU GDN cache views do not match native shapes"
                        )
                    states[name] = views
                self._cpu_gdn_caches[group_id] = states
        if self._save_tokens:
            assert self._save_group is not None
            group = self._kv_cache_config.kv_cache_groups[self._save_group]
            self._save_caches = {name: kv_caches[name] for name in group.layer_names}
            if self._startup:
                from vllm.agentic_kv.startup import install_worker

                install_worker(self, self._save_caches)

    def install_async_save(self, codec: "SaveCodec") -> None:
        if (
            self.role != KVConnectorRole.WORKER
            or not self._save_tokens
            or self._saver is not None
            or self._resident_decode is None
            or self._save_caches is None
            or self._ready_histories
        ):
            raise ValueError(
                "async save requires configured native caches and a reader"
            )
        assert self._save_group is not None
        page = self._kv_cache_config.kv_cache_groups[
            self._save_group
        ].kv_cache_spec.block_size
        self._saver = AsyncSave(
            self._resident_decode,
            codec,
            self._save_caches,
            page,
            publisher=self._cpu_storage,
        )

    def register_resident_history(
        self,
        descriptor: HistoryDescriptor,
        layers: Mapping[str, "HistoryLayer"],
        ready: "torch.cuda.Event",
    ) -> bool:
        worker = self._resident_decode
        if worker is None:
            raise RuntimeError("resident decode catalog is not installed")
        if self._saver is not None or self._gdn_capacity:
            return False
        if any(
            group.kv_cache_spec.block_size != descriptor.block_size
            for group in self._kv_cache_config.kv_cache_groups
        ):
            raise ValueError("resident history uses an incompatible page size")
        num_bytes = worker.register(descriptor, layers, ready)
        if num_bytes is None:
            return False
        self._ready_histories.append((descriptor, num_bytes))
        return True

    def build_connector_worker_meta(self) -> AgenticKVReady | None:
        if not (
            self._ready_histories
            or self._disposed_histories
            or self._cpu_stage_results
            or self._cpu_gpu_disposed
            or self._cpu_copy_results
        ):
            return None
        ready = AgenticKVReady(
            tuple(self._ready_histories),
            tuple(self._disposed_histories),
            tuple(
                (desc.entry_id, size)
                for desc, _ in self._ready_histories
                if self._cpu_storage is not None
                and (size := self._cpu_storage.lookup(desc)) is not None
            ),
            tuple(self._cpu_stage_results),
            tuple(self._cpu_gpu_disposed),
            tuple(self._cpu_copy_results),
        )
        self._ready_histories.clear()
        self._disposed_histories.clear()
        self._cpu_stage_results.clear()
        self._cpu_gpu_disposed.clear()
        self._cpu_copy_results.clear()
        return ready

    def bind_connector_metadata(self, connector_metadata: KVConnectorMetadata) -> None:
        if not isinstance(connector_metadata, AgenticKVMetadata):
            raise TypeError("Agentic KV requires its own connector metadata")
        worker = self._resident_decode
        if connector_metadata.histories or connector_metadata.continuing_histories:
            if worker is None:
                raise RuntimeError("resident decode catalog is not installed")
            worker.track_admissions(connector_metadata.histories)
            if self._cpu_storage is not None:
                for descriptor in connector_metadata.histories.values():
                    self._cpu_storage.mark_used(descriptor)
        super().bind_connector_metadata(connector_metadata)

    def prepare_model_forward(self, request_ids: list[str]) -> None:
        metadata = self._get_connector_metadata()
        assert isinstance(metadata, AgenticKVMetadata)
        if self._resident_decode is not None:
            self._resident_decode.prepare(
                request_ids, metadata.histories | metadata.continuing_histories
            )
        if self._research_observations is not None:
            from vllm.agentic_kv.research.observations import OBSERVATIONS
            from vllm.forward_context import get_forward_context

            context = get_forward_context()
            layer = context.attn_metadata[self._research_observations.layers[0]]
            geometry = getattr(layer, "observation_geometry", None)
            if geometry is None:
                raise ValueError("research codec requires observation metadata")
            self._research_observations.prepare(request_ids, geometry)
            context.additional_kwargs[OBSERVATIONS] = self._research_observations

    def finish_forward(self) -> None:
        if self._resident_decode is not None:
            self._resident_decode.finish_forward()

    def get_finished(
        self, finished_req_ids: set[str]
    ) -> tuple[set[str] | None, set[str] | None]:
        finished = (
            self._resident_decode.get_finished(finished_req_ids)
            if self._resident_decode is not None
            else set()
        )
        # The native worker invokes this after the model forward (or on an idle
        # step). Keep save submission out of the before-forward load hooks.
        if self._save_tokens and self.has_connector_metadata():
            metadata = self._get_connector_metadata()
            assert isinstance(metadata, AgenticKVMetadata)
            for descriptor in metadata.retired_histories:
                if self._resident_decode is None:
                    raise RuntimeError("history retirement requires a worker catalog")
                if self._cpu_storage is not None:
                    if not self._cpu_storage.retire_cpu(descriptor):
                        continue
                else:
                    self._resident_decode.retire(descriptor)
                self._disposed_histories.append(descriptor)
            if (job := metadata.save_job) is not None:
                if job.request_id not in finished_req_ids:
                    raise ValueError("save ticket lacks a native finished request")
                if (
                    self._saver is None or not self._saver.submit(job)
                ) and job.base_history is None:
                    finished.add(job.request_id)
        # A returning reader and its extension save share native delayed free.
        # Do not acknowledge the read before the encoder drains.
        if (
            self._saver is not None
            and (saving_request := self._saver.pending_request_id) is not None
        ):
            finished.discard(saving_request)
        if self._saver is not None and (result := self._saver.poll()) is not None:
            job, num_bytes = result
            if num_bytes is not None:
                self._ready_histories.append((job.descriptor, num_bytes))
            finished.add(job.request_id)
        if self._cpu_storage is not None:
            for descriptor, cpu_bytes, _ in self._cpu_storage.take_publications():
                self._ready_histories.append((descriptor, cpu_bytes))
            if (checkpoint_store := self._cpu_storage.checkpoint_store) is not None:
                self._cpu_copy_results.extend(checkpoint_store.poll())
                saving = (
                    self._saver.pending_request_id if self._saver is not None else None
                )
                for req_id in (finished_req_ids | finished) - (
                    {saving} if saving is not None else set()
                ):
                    checkpoint_store.discard_request(req_id)
            if (staged := self._cpu_storage.poll()) is not None:
                self._cpu_stage_results.append(staged)
            while self._cpu_stage_commands and not self._cpu_storage.busy:
                ticket = self._cpu_stage_commands.pop(0)
                assert self._resident_decode is not None
                if not self._cpu_storage.stage(ticket, self._resident_decode):
                    self._cpu_stage_results.append((ticket, False, 0))
        if self._research_observations is not None:
            self._research_observations.discard(finished_req_ids)
        return finished or None, None

    def start_load_kv(self, forward_context, **kwargs: Any) -> None:
        if self._cpu_storage is not None and self.has_connector_metadata():
            metadata = self._get_connector_metadata()
            assert isinstance(metadata, AgenticKVMetadata)
            for ticket in metadata.retired_gpu:
                if not self._cpu_storage.retire(ticket.descriptor):
                    raise ValueError("GPU stage retirement raced an active reader")
                self._cpu_gpu_disposed.append(ticket)
            self._cpu_stage_commands.extend(metadata.stages)
            if self._cpu_storage.checkpoint_store is not None:
                for req_id in metadata.discarded_checkpoint_sources:
                    self._cpu_storage.checkpoint_store.discard_request(req_id)
                for copy_ticket in metadata.checkpoint_copies:
                    if not self._cpu_storage.checkpoint_store.submit(copy_ticket):
                        self._cpu_copy_results.append(copy_ticket)

    def shutdown(self) -> None:
        if self._saver is not None:
            self._saver.close()
        if self._cpu_storage is not None:
            self._cpu_storage.close()
            if self._cpu_storage.checkpoint_store is not None:
                self._cpu_storage.checkpoint_store.close()
        if self._gdn is not None:
            self._gdn.close()

    def wait_for_layer_load(self, layer_name: str) -> None:
        pass

    def save_kv_layer(self, layer_name, kv_layer, attn_metadata, **kwargs: Any) -> None:
        pass

    def wait_for_save(self) -> None:
        # Native delayed free protects source pages through finished_sending.
        pass
