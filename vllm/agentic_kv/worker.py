# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

"""Worker handoff for one prebuilt, resident decode shape."""

from collections.abc import Mapping

import torch

from vllm.agentic_kv.attention.backend import (
    FORGE_DECODE_BINDINGS,
    DecodeBinding,
    ForgeMetadata,
)
from vllm.agentic_kv.history import HistoryDescriptor
from vllm.config import CUDAGraphMode
from vllm.forward_context import get_forward_context, is_forward_context_available


class ResidentDecode:
    """Retain the trusted fixture and acknowledge reads on the model stream."""

    def __init__(
        self,
        descriptor: HistoryDescriptor,
        sequence_length: int,
        layers: Mapping[str, DecodeBinding],
        ready: torch.cuda.Event,
    ) -> None:
        if sequence_length <= descriptor.key.prefix_tokens or not layers:
            raise ValueError("resident fixture needs layer plans and an exact suffix")
        device = next(iter(layers.values())).workspace.plan.meta.device
        if ready.device != device or not ready.query():
            raise ValueError("resident history is not ready")
        for binding in layers.values():
            plan = binding.workspace.plan
            if (
                plan.batch != 1
                or plan.max_seq_len != sequence_length
                or device.type != "cuda"
                or plan.meta.device != device
                or binding.routes.device != device
            ):
                raise ValueError("resident fixture needs matching single-row GPU plans")
        self.descriptor = descriptor
        self.sequence_length = sequence_length
        self.layers = dict(layers)
        self.model_stream = torch.cuda.current_stream(device)
        self._last_read: dict[str, torch.cuda.Event | None] = {}
        self._finished: set[str] = set()
        self._active: str | None = None

    def prepare(
        self, request_ids: list[str], histories: Mapping[str, HistoryDescriptor]
    ) -> None:
        if self._active is not None:
            raise RuntimeError("resident attention forward is already active")
        if not histories:
            return
        if (
            len(request_ids) != 1
            or len(histories) != 1
            or histories.get(request_ids[0]) != self.descriptor
            or request_ids[0] not in self._last_read
            or request_ids[0] in self._finished
        ):
            raise ValueError("batch does not match the resident history fixture")
        if not is_forward_context_available():
            raise RuntimeError("resident attention requires an eager forward context")
        context = get_forward_context()
        metadata = context.attn_metadata
        if (
            context.cudagraph_runtime_mode != CUDAGraphMode.NONE
            or context.ubatch_slices is not None
            or not isinstance(metadata, dict)
            or metadata.keys() != self.layers.keys()
            or torch.cuda.current_stream(self.model_stream.device) != self.model_stream
        ):
            raise ValueError(
                "resident fixture requires eager single-stream Forge layers"
            )
        for layer in metadata.values():
            if (
                not isinstance(layer, ForgeMetadata)
                or layer.num_actual_tokens != 1
                or layer.seq_lens_cpu is None
                or layer.seq_lens_cpu.device.type != "cpu"
                or layer.seq_lens_cpu.shape != (1,)
                or int(layer.seq_lens_cpu[0]) != self.sequence_length
            ):
                raise ValueError(
                    "native attention shape does not match resident fixture"
                )
        context.additional_kwargs[FORGE_DECODE_BINDINGS] = self.layers
        self._active = request_ids[0]

    def track_admissions(self, admissions: Mapping[str, HistoryDescriptor]) -> None:
        for request_id in admissions:
            self._last_read.setdefault(request_id, None)

    def finish_forward(self) -> None:
        if self._active is not None:
            event = torch.cuda.Event()
            event.record(self.model_stream)
            self._last_read[self._active] = event
            self._active = None

    def get_finished(self, request_ids: set[str]) -> set[str]:
        self._finished.update(request_ids & self._last_read.keys())
        ready = {
            request_id
            for request_id in self._finished
            if request_id != self._active
            and ((event := self._last_read[request_id]) is None or event.query())
        }
        self._finished.difference_update(ready)
        for request_id in ready:
            del self._last_read[request_id]
        return ready
