# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

"""Ready worker histories and the eager Forge decode handoff."""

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

    Entries remain resident for the worker lifetime in this milestone. The
    scheduler can publish an entry only after the worker reports registration.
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
        if (
            len(self._catalog) >= self.max_entries
            or self.resident_bytes + num_bytes > self.capacity_bytes
        ):
            return None
        self._catalog[descriptor.entry_id] = (descriptor, dict(layers))
        self.resident_bytes += num_bytes
        return num_bytes

    def _resolve(self, descriptor: HistoryDescriptor) -> dict[str, ForgeHistoryLayer]:
        entry = self._catalog.get(descriptor.entry_id)
        if entry is None or entry[0] != descriptor:
            raise ValueError("advertised history is not resident on this worker")
        return entry[1]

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
            or metadata.keys() != set(self.planner.layers)
        ):
            raise ValueError("resident decode requires eager Forge layers")
        prefixes = tuple(
            histories[req_id].key.prefix_tokens if req_id in histories else 0
            for req_id in request_ids
        )
        lengths: list[int] | None = None
        decode_tokens = 0
        for layer in metadata.values():
            if (
                not isinstance(layer, ForgeMetadata)
                or not 0 < layer.num_decode_tokens <= len(request_ids)
                or layer.block_table.shape[0] != layer.num_decode_tokens
                or layer.seq_lens_cpu is None
                or layer.seq_lens_cpu.device.type != "cpu"
                or layer.seq_lens_cpu.shape != (len(request_ids),)
            ):
                raise ValueError("invalid native metadata for resident decode")
            if layer.external_prefix_lengths != prefixes or any(
                prefixes[layer.num_decode_tokens :]
            ):
                raise ValueError(
                    "resident histories do not match native prefix lengths"
                )
            this_layer = layer.seq_lens_cpu.tolist()
            if lengths is not None and (
                lengths != this_layer or decode_tokens != layer.num_decode_tokens
            ):
                raise ValueError("native attention layers disagree on batch geometry")
            lengths = this_layer
            decode_tokens = layer.num_decode_tokens
        assert lengths is not None
        ordered: list[Mapping[str, ForgeHistoryLayer] | None] = []
        for req_id in request_ids[:decode_tokens]:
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
            lengths[:decode_tokens], ordered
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
