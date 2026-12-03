# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

"""Bounded tiled reconstruction for returning prefill on native suffix pages."""

from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from typing import Any

import torch

from vllm.agentic_kv.memory import prefill_partial_rows


@lru_cache(maxsize=1)
def load_tiled_prefill() -> Any:
    """Compile during startup, never in attention execution."""
    from torch.utils.cpp_extension import load

    if not torch.version.hip or not torch.cuda.get_device_properties(
        torch.accelerator.current_device_index()
    ).gcnArchName.startswith("gfx950"):
        raise RuntimeError("tiled Forge prefill requires ROCm gfx950")
    return load(
        name="agentic_kv_tiled_prefill",
        sources=[str(Path(__file__).with_name("forge_prefill.cu"))],
        extra_cflags=["-O3"],
        extra_cuda_cflags=["-O3", "--offload-arch=gfx950"],
        with_cuda=True,
        verbose=False,
    )


@dataclass(frozen=True)
class TiledPrefillPlan:
    """Per-request/head resources; no per-query split-job list.

    meta uses Forge's row layout, with column 3 carrying this head's bank offset.
    Native request/history leases retain payloads until model-stream completion.
    """

    meta: torch.Tensor
    owner_ptrs: torch.Tensor
    rotary: torch.Tensor
    lookup: torch.Tensor
    payloads: tuple[torch.Tensor, ...]
    requests: int
    max_seq_len: int
    compressed_pages: bool = False
    owners: tuple[object, ...] = ()

    def __post_init__(self):
        if (
            self.requests <= 0
            or self.max_seq_len <= 0
            or self.meta.shape != (self.requests * 4, 10)
            or self.owner_ptrs.shape != (self.requests * 4, 8)
            or self.meta.dtype != torch.int64
            or self.owner_ptrs.dtype != torch.int64
            or not self.payloads
        ):
            raise ValueError("invalid tiled prefill resource plan")


@dataclass(frozen=True)
class PrefillScratch:
    output: torch.Tensor
    partial: torch.Tensor
    ml: torch.Tensor
    max_parts: int

    @classmethod
    def allocate(cls, queries: int, parts: int, device: torch.device):
        if queries <= 0 or not 1 <= parts <= 128:
            raise ValueError("invalid tiled prefill capacity")
        return cls(
            torch.empty((queries, 24, 256), dtype=torch.float32, device=device),
            torch.empty(
                (prefill_partial_rows(queries, parts), 24, 256),
                dtype=torch.float32,
                device=device,
            ),
            torch.empty(
                (prefill_partial_rows(queries, parts), 24, 2),
                dtype=torch.float32,
                device=device,
            ),
            parts,
        )

    @property
    def tensor_bytes(self) -> int:
        return sum(
            t.numel() * t.element_size() for t in (self.output, self.partial, self.ml)
        )


def tiled_prefill(
    kernel: Any,
    plan: TiledPrefillPlan,
    scratch: PrefillScratch,
    query: torch.Tensor,
    output: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    blocks: torch.Tensor,
    *,
    start: int,
    parts: int = 1,
    precise: bool = False,
    partitions: tuple[int, int] | None = None,
) -> None:
    """Consume trusted codec descriptors; keep only current KV tiles on chip."""
    count = len(query)
    if (
        query.shape != (count, 24, 256)
        or query.dtype != torch.bfloat16
        or output.shape != query.shape
        or output.dtype not in (torch.bfloat16, torch.float32)
        or count <= 0
        or count > len(scratch.output)
        or not 1 <= parts <= scratch.max_parts
        or start < 0
        or start + count > plan.max_seq_len
        or key.shape != value.shape
        or key.ndim != 4
        or key.shape[2:] != (4, 256)
        or key.dtype != torch.bfloat16
        or value.dtype != key.dtype
        or key.stride() != value.stride()
        or key.stride(-1) != 1
        or blocks.dtype != torch.int32
        or blocks.ndim != 1
        or not blocks.is_contiguous()
        or query.stride(-2) != 256
        or query.stride(-1) != 1
    ):
        raise ValueError("invalid native tiled prefill geometry")
    tensors = (
        query,
        output,
        key,
        value,
        blocks,
        scratch.output,
        scratch.partial,
        scratch.ml,
    )
    if any(t.device != plan.meta.device for t in tensors):
        raise ValueError("tiled prefill buffers must share a device")
    if partitions is None:
        fast, tail = kernel.select_parts(start, count, parts, len(scratch.partial))
        partitions = (int(fast), int(tail))
    if precise:
        partitions = (1, min(parts, max(1, len(scratch.partial) // count)))
    if any(not 1 <= p <= parts for p in partitions):
        raise ValueError("tiled prefill partitions exceed reserved capacity")
    result = scratch.output[:count]
    launch = kernel.prefill_pages if plan.compressed_pages else kernel.prefill
    launch(
        plan.owner_ptrs,
        plan.meta,
        plan.rotary,
        plan.lookup,
        query,
        key,
        value,
        blocks,
        result,
        scratch.partial,
        scratch.ml,
        start,
        partitions[0],
        partitions[1],
        precise,
    )
    output.copy_(result)


@dataclass(frozen=True)
class TiledBinding:
    kernel: Any
    plan: TiledPrefillPlan
    scratch: PrefillScratch
    query_lengths: tuple[int, ...]
    sequence_lengths: tuple[int, ...]
    parts: int
    partitions: tuple[tuple[int, int], ...]

    @property
    def batch(self) -> int:
        return sum(self.query_lengths)

    def forward(self, query, output, key, value, block_table) -> None:
        offset = 0
        for request, (count, end) in enumerate(
            zip(self.query_lengths, self.sequence_lengths)
        ):
            rows = slice(request * 4, request * 4 + 4)
            plan = TiledPrefillPlan(
                self.plan.meta[rows],
                self.plan.owner_ptrs[rows],
                self.plan.rotary,
                self.plan.lookup,
                self.plan.payloads,
                1,
                self.plan.max_seq_len,
                self.plan.compressed_pages,
                self.plan.owners,
            )
            tiled_prefill(
                self.kernel,
                plan,
                self.scratch,
                query[offset : offset + count].view(count, 24, 256),
                output[offset : offset + count].view(count, 24, 256),
                key,
                value,
                block_table[offset],
                start=end - count,
                parts=self.parts,
                partitions=self.partitions[request],
            )
            offset += count
