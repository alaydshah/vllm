# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

"""Connector for ready compressed histories and their GPU read leases."""

from collections.abc import Mapping
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any

from vllm.agentic_kv.history import HistoryDescriptor, HistoryLease, SavedHistory
from vllm.agentic_kv.store import HistoryStore
from vllm.distributed.kv_transfer.kv_connector.v1.base import (
    KVConnectorBase_V1,
    KVConnectorMetadata,
    KVConnectorRole,
    KVConnectorWorkerMetadata,
    SupportsHMA,
)
from vllm.v1.core.external_prefix_manager import (
    ExternalPrefixFullAttentionManager,
    register_external_prefix_coverage,
    withdraw_external_prefix_coverage,
)

if TYPE_CHECKING:
    import torch

    from vllm.agentic_kv.attention.plans import ForgeHistoryLayer
    from vllm.agentic_kv.worker import ResidentDecode
    from vllm.config import VllmConfig
    from vllm.v1.core.kv_cache_manager import KVCacheBlocks, KVCacheManager
    from vllm.v1.core.sched.output import SchedulerOutput
    from vllm.v1.kv_cache_interface import KVCacheConfig
    from vllm.v1.outputs import KVConnectorOutput
    from vllm.v1.request import Request


@dataclass
class AgenticKVMetadata(KVConnectorMetadata):
    histories: dict[str, HistoryDescriptor]
    continuing_histories: dict[str, HistoryDescriptor] = field(default_factory=dict)

    def get_external_prefix_lengths(self) -> dict[str, int]:
        return {
            req_id: history.key.prefix_tokens
            for req_id, history in self.histories.items()
        }


@dataclass
class AgenticKVReady(KVConnectorWorkerMetadata):
    histories: tuple[tuple[HistoryDescriptor, int], ...]

    def aggregate(self, other: KVConnectorWorkerMetadata) -> KVConnectorWorkerMetadata:
        raise ValueError("Agentic KV readiness requires exactly one worker")


@dataclass
class _Admission:
    lease: HistoryLease
    allocated: bool = False
    submitted: bool = False
    use_external: bool = True


class AgenticKVConnector(KVConnectorBase_V1, SupportsHMA):
    def __init__(
        self,
        vllm_config: "VllmConfig",
        role: KVConnectorRole,
        kv_cache_config: "KVCacheConfig",
    ) -> None:
        super().__init__(vllm_config, role, kv_cache_config)
        self._resident_decode: ResidentDecode | None = None
        self._ready_histories: list[tuple[HistoryDescriptor, int]] = []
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
        self.history_store = HistoryStore(
            extra["history_capacity_bytes"], extra["history_max_entries"]
        )
        self._admissions: dict[str, _Admission] = {}
        self._awaiting_completion: set[str] = set()

    @property
    def requires_kv_delivery(self) -> bool:
        return False

    def bind_kv_cache_manager(self, kv_cache_manager: "KVCacheManager") -> None:
        groups = kv_cache_manager.coordinator.single_type_managers
        if (
            not groups
            or any(
                not isinstance(g, ExternalPrefixFullAttentionManager) for g in groups
            )
            or kv_cache_manager.use_eagle
            or kv_cache_manager.coordinator.num_reprefillable_tokens
            or any(g.dcp_world_size != 1 or g.pcp_world_size != 1 for g in groups)
        ):
            raise ValueError("Agentic KV requires configured full-attention groups")
        super().bind_kv_cache_manager(kv_cache_manager)

    def get_num_new_matched_tokens(
        self, request: "Request", num_computed_tokens: int
    ) -> tuple[int, bool]:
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
                manager, request, lease.history.prefix_tokens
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
        return AgenticKVMetadata(histories, continuing)

    def request_finished(
        self, request: "Request", block_ids: list[int]
    ) -> tuple[bool, dict[str, Any] | None]:
        state = self._admissions.get(request.request_id)
        if state is None:
            return False, None
        if not state.submitted:
            self.history_store.release(state.lease)
            del self._admissions[request.request_id]
            return False, None
        self._awaiting_completion.add(request.request_id)
        return True, None

    def request_finished_all_groups(
        self, request: "Request", block_ids: tuple[list[int], ...]
    ) -> tuple[bool, dict[str, Any] | None]:
        return self.request_finished(request, [])

    def update_connector_output(self, connector_output: "KVConnectorOutput") -> None:
        worker_meta = connector_output.kv_connector_worker_meta
        if worker_meta is not None:
            if not isinstance(worker_meta, AgenticKVReady):
                raise TypeError("unexpected Agentic KV readiness metadata")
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
                if not self.history_store.reserve(job_id, num_bytes):
                    raise ValueError("ready history exceeds scheduler capacity")
                try:
                    self.history_store.publish(job_id, history)
                except Exception:
                    self.history_store.abort(job_id)
                    raise
        for req_id in connector_output.finished_sending or ():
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
            or worker.max_entries > self.history_store.max_entries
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

    def register_resident_history(
        self,
        descriptor: HistoryDescriptor,
        layers: Mapping[str, "ForgeHistoryLayer"],
        ready: "torch.cuda.Event",
    ) -> bool:
        worker = self._resident_decode
        if worker is None:
            raise RuntimeError("resident decode catalog is not installed")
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
        if not self._ready_histories:
            return None
        ready = AgenticKVReady(tuple(self._ready_histories))
        self._ready_histories.clear()
        return ready

    def bind_connector_metadata(self, connector_metadata: KVConnectorMetadata) -> None:
        if not isinstance(connector_metadata, AgenticKVMetadata):
            raise TypeError("Agentic KV requires its own connector metadata")
        worker = self._resident_decode
        if connector_metadata.histories or connector_metadata.continuing_histories:
            if worker is None:
                raise RuntimeError("resident decode catalog is not installed")
            worker.track_admissions(connector_metadata.histories)
        super().bind_connector_metadata(connector_metadata)

    def prepare_model_forward(self, request_ids: list[str]) -> None:
        metadata = self._get_connector_metadata()
        assert isinstance(metadata, AgenticKVMetadata)
        if self._resident_decode is not None:
            self._resident_decode.prepare(
                request_ids, metadata.histories | metadata.continuing_histories
            )

    def finish_forward(self) -> None:
        if self._resident_decode is not None:
            self._resident_decode.finish_forward()

    def get_finished(
        self, finished_req_ids: set[str]
    ) -> tuple[set[str] | None, set[str] | None]:
        if self._resident_decode is None:
            return None, None
        return self._resident_decode.get_finished(finished_req_ids) or None, None

    def start_load_kv(self, forward_context, **kwargs: Any) -> None:
        pass

    def wait_for_layer_load(self, layer_name: str) -> None:
        pass

    def save_kv_layer(self, layer_name, kv_layer, attn_metadata, **kwargs: Any) -> None:
        pass

    def wait_for_save(self) -> None:
        pass
