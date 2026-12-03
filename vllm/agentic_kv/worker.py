# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

"""Ready worker histories and the eager Forge attention handoff."""

from collections.abc import Mapping
from dataclasses import dataclass

import torch

from vllm.agentic_kv.attention.backend import FORGE_DECODE_BINDINGS, ForgeMetadata
from vllm.agentic_kv.attention.plans import ForgeBatchPlanner, ForgeHistoryLayer
from vllm.agentic_kv.history import HistoryDescriptor
from vllm.config import CUDAGraphMode
from vllm.forward_context import get_forward_context, is_forward_context_available


@dataclass
class _Reader:
    descriptor: HistoryDescriptor
    last_event: torch.cuda.Event | None = None


class ResidentDecode:
    """Bounded resident catalog read by one native worker/model stream.

    The scheduler publishes after registration and retires only after read
    completion. Disposal acknowledges the return of resident byte credit.
    """

    def __init__(
        self,
        namespace: str,
        planner: ForgeBatchPlanner,
        *,
        capacity_bytes: int,
        max_entries: int,
    ) -> None:
        if not namespace or min(capacity_bytes, max_entries) <= 0:
            raise ValueError("invalid resident history capacity")
        self.namespace = namespace
        self.planner = planner
        self.capacity_bytes = capacity_bytes
        self.max_entries = max_entries
        self.resident_bytes = 0
        self._catalog: dict[
            str, tuple[HistoryDescriptor, dict[str, ForgeHistoryLayer]]
        ] = {}
        self._readers: dict[str, _Reader] = {}
        self._finished: set[str] = set()
        self._active: tuple[str, ...] = ()

    def register(
        self,
        descriptor: HistoryDescriptor,
        layers: Mapping[str, ForgeHistoryLayer],
        ready: torch.cuda.Event,
        reserved_bytes: int | None = None,
    ) -> int | None:
        """Make immutable packed payloads readable after their producer event."""
        if descriptor.key.namespace != self.namespace:
            raise ValueError("resident history namespace does not match this worker")
        if descriptor.entry_id in self._catalog:
            raise ValueError("resident history identity is already registered")
        prefix = descriptor.key.prefix_tokens
        if (
            layers.keys() != set(self.planner.layers)
            or not 0 < prefix < self.planner.max_seq_len
            or prefix > len(self.planner.rotary)
            or descriptor.block_size <= 0
            or prefix % descriptor.block_size
        ):
            raise ValueError("resident history does not match the reader configuration")
        if ready.device != self.planner.device or not ready.query():
            return None
        # Charge full backing allocations, once within an entry. Cross-entry
        # bank sharing is conservatively charged to each entry for now.
        storages = {}
        for layer in layers.values():
            layer.validate(prefix, self.planner.device)
            for tensor in layer.tensors:
                storage = tensor.untyped_storage()
                storages[storage.data_ptr()] = storage.nbytes()
        num_bytes = sum(storages.values())
        if not self.can_register(num_bytes) or (
            reserved_bytes is not None and num_bytes > reserved_bytes
        ):
            return None
        self._catalog[descriptor.entry_id] = (descriptor, dict(layers))
        self.resident_bytes += num_bytes
        return num_bytes

    def can_register(self, num_bytes: int) -> bool:
        return (
            len(self._catalog) < self.max_entries
            and 0 < num_bytes <= self.capacity_bytes - self.resident_bytes
        )

    def _resolve(self, descriptor: HistoryDescriptor) -> dict[str, ForgeHistoryLayer]:
        entry = self._catalog.get(descriptor.entry_id)
        if entry is None or entry[0] != descriptor:
            raise ValueError("advertised history is not resident on this worker")
        return entry[1]

    def resolve(self, descriptor: HistoryDescriptor) -> Mapping[str, ForgeHistoryLayer]:
        """Resolve a save's leased source while the connector retains its reader."""
        return self._resolve(descriptor)

    def retire(self, descriptor: HistoryDescriptor) -> None:
        """Dispose only generations whose model-stream readers have drained."""
        if any(r.descriptor == descriptor for r in self._readers.values()):
            raise ValueError("cannot retire a history with active GPU readers")
        if descriptor.entry_id not in self._catalog:
            return
        layers = self._resolve(descriptor)
        storages = {
            t.untyped_storage().data_ptr(): t.untyped_storage().nbytes()
            for layer in layers.values()
            for t in layer.tensors
        }
        del self._catalog[descriptor.entry_id]
        self.resident_bytes -= sum(storages.values())

    def track_admissions(self, admissions: Mapping[str, HistoryDescriptor]) -> None:
        for req_id, descriptor in admissions.items():
            self._resolve(descriptor)
            if req_id in self._readers:
                raise ValueError("resident reader is already admitted")
        self._readers.update({r: _Reader(d) for r, d in admissions.items()})

    def prepare(
        self, request_ids: list[str], histories: Mapping[str, HistoryDescriptor]
    ) -> None:
        if self._active:
            raise RuntimeError("resident attention forward is already active")
        if not histories:
            return
        if len(set(request_ids)) != len(request_ids) or histories.keys() - set(
            request_ids
        ):
            raise ValueError("resident histories do not match native batch order")
        if not is_forward_context_available():
            raise RuntimeError("resident attention requires an eager forward context")
        context = get_forward_context()
        metadata = context.attn_metadata
        if (
            context.cudagraph_runtime_mode != CUDAGraphMode.NONE
            or context.ubatch_slices is not None
            or not isinstance(metadata, dict)
            or not metadata.keys() >= set(self.planner.layers)
        ):
            raise ValueError("resident decode requires eager Forge layers")
        prefixes = tuple(
            histories[req_id].key.prefix_tokens if req_id in histories else 0
            for req_id in request_ids
        )
        lengths: list[int] | None = None
        forge_requests = 0
        query_lengths: tuple[int, ...] | None = None
        for layer_name in self.planner.layers:
            layer = metadata[layer_name]
            if (
                not isinstance(layer, ForgeMetadata)
                or not 0 < layer.num_forge_requests <= len(request_ids)
                or layer.block_table.shape[0] != layer.num_forge_tokens
                or (
                    layer.forge_query_lengths is not None
                    and sum(layer.forge_query_lengths) != layer.num_forge_tokens
                )
                or layer.seq_lens_cpu is None
                or layer.seq_lens_cpu.device.type != "cpu"
                or layer.seq_lens_cpu.shape != (len(request_ids),)
            ):
                raise ValueError("invalid native metadata for resident decode")
            if layer.external_prefix_lengths != prefixes or any(
                prefixes[layer.num_forge_requests :]
            ):
                raise ValueError(
                    "resident histories do not match native prefix lengths"
                )
            this_layer = layer.seq_lens_cpu.tolist()
            if lengths is not None and (
                lengths != this_layer
                or forge_requests != layer.num_forge_requests
                or query_lengths != layer.forge_query_lengths
            ):
                raise ValueError("native attention layers disagree on batch geometry")
            lengths = this_layer
            forge_requests = layer.num_forge_requests
            query_lengths = layer.forge_query_lengths
        assert lengths is not None
        ordered: list[Mapping[str, ForgeHistoryLayer] | None] = []
        for req_id in request_ids[:forge_requests]:
            descriptor = histories.get(req_id)
            if descriptor is None:
                ordered.append(None)
                continue
            reader = self._readers.get(req_id)
            if (
                reader is None
                or reader.descriptor != descriptor
                or req_id in self._finished
            ):
                raise ValueError("native request does not hold the resident history")
            ordered.append(self._resolve(descriptor))
        context.additional_kwargs[FORGE_DECODE_BINDINGS] = self.planner.build(
            lengths[:forge_requests], ordered, query_lengths=query_lengths
        )
        self._active = tuple(histories)

    def finish_forward(self) -> None:
        if self._active:
            event = torch.cuda.Event()
            event.record(self.planner.stream)
            for req_id in self._active:
                self._readers[req_id].last_event = event
            self._active = ()

    def get_finished(self, request_ids: set[str]) -> set[str]:
        self._finished.update(request_ids & self._readers.keys())
        ready = {
            req_id
            for req_id in self._finished
            if req_id not in self._active
            and ((event := self._readers[req_id].last_event) is None or event.query())
        }
        self._finished.difference_update(ready)
        for req_id in ready:
            del self._readers[req_id]
        return ready
