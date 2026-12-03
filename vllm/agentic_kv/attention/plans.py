# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

"""Build bounded Forge launch metadata from codec-packed resident layers."""

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np
import torch

from vllm.agentic_kv.attention.backend import DecodeBinding
from vllm.agentic_kv.attention.forge import (
    DecodeScratch,
    DecodeWorkspace,
    PagedDecodePlan,
)
from vllm.agentic_kv.attention.pages import PagedHistoryLayer
from vllm.agentic_kv.attention.prefill import (
    PrefillScratch,
    TiledBinding,
    TiledPrefillPlan,
)
from vllm.agentic_kv.memory import ForgeCapacity

_HEADS = 4
_TILE = 72
_MAX_SPLITS = 1024


@dataclass(frozen=True)
class ForgeHistoryLayer:
    """Trusted packed records, with residual row bases indexed by KV head.

    The codec validates record indices against its banks and residual streams.
    Each head needs an in-bounds base row even if its records have no residual.
    """

    records: torch.Tensor  # int32 [4, prefix, 4], one 16-byte record per token
    k_codes: torch.Tensor  # uint8 [rows, 64]
    v_codes: torch.Tensor  # uint8 [rows, 68], including affine headers
    k_scales: torch.Tensor  # fp32 [rows]
    bank_k: torch.Tensor  # fp32 [4, anchors, 256]
    bank_v: torch.Tensor
    k_bases: tuple[int, int, int, int]
    v_bases: tuple[int, int, int, int]

    @property
    def prefix_tokens(self) -> int:
        return self.records.shape[1]

    @property
    def launch_tensors(self) -> tuple[torch.Tensor, ...]:
        return self.tensors

    @property
    def pointers(self) -> tuple[int, ...]:
        return tuple(t.data_ptr() for t in self.tensors) + (0, 0)

    def head_offsets(self, head: int) -> tuple[int, int, int, int]:
        return (
            head * self.prefix_tokens,
            self.k_bases[head] * 64,
            self.v_bases[head] * 68,
            self.k_bases[head],
        )

    def correction_count(self, key: bool, head: int = 0) -> int:
        bases = self.k_bases if key else self.v_bases
        data = self.k_codes if key else self.v_codes
        end = bases[head + 1] if head < 3 else len(data)
        return end - bases[head] - 1

    @property
    def tensors(self) -> tuple[torch.Tensor, ...]:
        return (
            self.records,
            self.k_codes,
            self.v_codes,
            self.k_scales,
            self.bank_k,
            self.bank_v,
        )

    def validate(self, prefix: int, device: torch.device) -> None:
        if (
            self.records.shape != (_HEADS, prefix, 4)
            or self.k_codes.ndim != 2
            or self.k_codes.shape[1] != 64
            or self.k_scales.shape != (self.k_codes.shape[0],)
            or self.v_codes.ndim != 2
            or self.v_codes.shape[1] != 68
            or max(self.k_codes.numel(), self.v_codes.numel()) >= 2**31
            or self.bank_k.ndim != 3
            or self.bank_k.shape[0] != _HEADS
            or self.bank_k.shape[2] != 256
            or not 0 < self.bank_k.shape[1] <= 65536
            or self.bank_v.shape != self.bank_k.shape
            or len(self.k_bases) != _HEADS
            or len(self.v_bases) != _HEADS
            or any(not 0 <= row < len(self.k_codes) for row in self.k_bases)
            or any(not 0 <= row < len(self.v_codes) for row in self.v_bases)
        ):
            raise ValueError("invalid resident Forge layer geometry")
        dtypes = (torch.int32, torch.uint8, torch.uint8, *([torch.float32] * 3))
        if any(
            t.dtype != dtype
            or t.device != device
            or not t.is_contiguous()
            or t.data_ptr() % alignment
            for t, dtype, alignment in zip(self.tensors, dtypes, (16, 1, 4, 4, 16, 16))
        ):
            raise ValueError("invalid resident Forge tensor layout")


HistoryLayer = ForgeHistoryLayer | PagedHistoryLayer


def _uses_compressed_pages(histories, name: str) -> bool:
    formats = {isinstance(h[name], PagedHistoryLayer) for h in histories if h}
    if len(formats) > 1:
        raise ValueError("history format must be consistent within a worker batch")
    return True in formats


class ForgeBatchPlanner:
    """Bounded query rows on one model stream with preallocated scratch."""

    def __init__(
        self,
        kernel: Any,
        layer_names: Sequence[str],
        rotary: torch.Tensor,
        lookup: torch.Tensor,
        *,
        max_batch: int,
        max_seq_len: int,
        copy_slots: int,
        tiled_kernel: Any = None,
        max_decode_batch: int | None = None,
        prefill_parts: int = 128,
    ) -> None:
        if (
            not layer_names
            or len(set(layer_names)) != len(layer_names)
            or min(max_batch, max_seq_len, copy_slots) <= 0
            or max_seq_len > _TILE * _MAX_SPLITS
        ):
            raise ValueError("invalid Forge planning capacity")
        self.device = rotary.device
        if (
            self.device.type != "cuda"
            or rotary.ndim != 2
            or rotary.shape[1] != 68
            or lookup.shape != (512, 4)
            or any(
                t.dtype != torch.float32
                or t.device != self.device
                or not t.is_contiguous()
                for t in (rotary, lookup)
            )
        ):
            raise ValueError("invalid Forge rotary or lookup tables")
        self.kernel = kernel
        self.layers = tuple(layer_names)
        self.rotary = rotary
        self.lookup = lookup
        self.max_batch = max_batch
        self.max_seq_len = max_seq_len
        self.tiled_kernel = tiled_kernel
        self.decode_batch = max_decode_batch or max_batch
        self.prefill_parts = prefill_parts
        if not 0 < self.decode_batch <= max_batch:
            raise ValueError("invalid Forge decode capacity")
        self._prefill_scratch = (
            PrefillScratch.allocate(max_batch, prefill_parts, self.device)
            if tiled_kernel is not None
            else None
        )
        self.copy_slots = copy_slots
        self.stream = torch.cuda.current_stream(self.device)
        splits = (max_seq_len + _TILE - 1) // _TILE
        capacity = ForgeCapacity(self.decode_batch, max_seq_len, len(self.layers))
        max_jobs = capacity.jobs
        words = capacity.metadata_words
        self._gpu = torch.empty(words, dtype=torch.int64, device=self.device)
        self._copies = [
            torch.empty(words, dtype=torch.int64, pin_memory=True)
            for _ in range(copy_slots)
        ]
        self._events = [torch.cuda.Event() for _ in self._copies]
        self._available = list(range(copy_slots))
        self._pending: list[int] = []
        self._scratch = DecodeScratch.allocate(
            self.decode_batch, max_jobs, 1, self.device
        )
        self._routes = torch.full(
            (self.decode_batch, 2), -1, dtype=torch.int64, device=self.device
        )
        self._split_ids = np.arange(splits, dtype=np.int32)

    def _acquire_staging(self) -> int:
        pending = []
        for index in self._pending:
            if self._events[index].query():
                self._available.append(index)
            else:
                pending.append(index)
        self._pending = pending
        if not self._available:
            raise RuntimeError("Forge metadata copies exceed configured capacity")
        return self._available[-1]

    def build(
        self,
        lengths: Sequence[int],
        histories: Sequence[Mapping[str, HistoryLayer] | None],
        *,
        query_lengths: tuple[int, ...] | None = None,
    ) -> dict[str, DecodeBinding | TiledBinding]:
        if query_lengths is not None:
            if (
                len(query_lengths) != len(lengths)
                or len(histories) != len(lengths)
                or any(count <= 0 for count in query_lengths)
                or sum(query_lengths) > self.max_batch
            ):
                raise ValueError("resident prefill exceeds Forge query capacity")
            if self.tiled_kernel is not None and max(query_lengths) > 1:
                return self._build_tiled(lengths, histories, query_lengths)
            # Each query ends at its own absolute position, even though native
            # KV update has already stored the entire chunk in the same pages.
            lengths = [
                visible
                for end, count in zip(lengths, query_lengths)
                for visible in range(end - count + 1, end + 1)
            ]
            histories = [
                history
                for history, count in zip(histories, query_lengths)
                for _ in range(count)
            ]
        batch = len(lengths)
        if (
            not 0 < batch <= self.decode_batch
            or len(histories) != batch
            or not any(history is not None for history in histories)
            or any(not 0 < n <= self.max_seq_len for n in lengths)
        ):
            raise ValueError("native batch exceeds Forge planning capacity")
        if torch.cuda.current_stream(self.device) != self.stream:
            raise RuntimeError("Forge batch must use the planner's model stream")
        prefixes = [
            next(iter(h.values())).prefix_tokens if h is not None else 0
            for h in histories
        ]
        if any(n <= p or p > len(self.rotary) for n, p in zip(lengths, prefixes)):
            raise ValueError("Forge decode needs a suffix and valid rotary coverage")
        counts = [(length + _TILE - 1) // _TILE for length in lengths]
        rows = batch * _HEADS
        job_count = sum(counts) * _HEADS
        words = rows * 18 + job_count * 8
        index = self._acquire_staging()
        host = self._copies[index][: words * len(self.layers)]
        result: dict[str, DecodeBinding | TiledBinding] = {}
        for i, name in enumerate(self.layers):
            first = i * words
            cpu = host[first : first + words]
            gpu = self._gpu[first : first + words]
            meta = cpu[: rows * 10].numpy().reshape(rows, 10)
            pointers = cpu[rows * 10 : rows * 18].numpy().reshape(rows, 8)
            jobs = cpu[rows * 18 :].view(torch.int32).numpy().reshape(job_count, 16)
            self._fill_layer(
                name, histories, lengths, prefixes, counts, meta, pointers, jobs
            )
            payloads = tuple(
                t for h in histories if h is not None for t in h[name].launch_tensors
            )
            plan = PagedDecodePlan(
                meta=gpu[: rows * 10].view(rows, 10),
                jobs=gpu[rows * 18 :].view(torch.int32).view(job_count, 16),
                owner_ptrs=gpu[rows * 10 : rows * 18].view(rows, 8),
                rotary=self.rotary,
                lookup=self.lookup,
                payloads=payloads,
                batch=batch,
                max_seq_len=max(lengths),
                tile=_TILE,
                owners=tuple(h[name] for h in histories if h),
                compressed_pages=_uses_compressed_pages(histories, name),
            )
            workspace = DecodeWorkspace(
                plan, collect_statistics=False, scratch=self._scratch
            )
            result[name] = DecodeBinding(self.kernel, workspace, self._routes[:batch])
        # The model stream orders writes to the device metadata after prior reads.
        # Keep the host slot until the copy event, including on asynchronous errors.
        self._available.pop()
        self._gpu[: len(host)].copy_(host, non_blocking=True)
        self._events[index].record(self.stream)
        self._pending.append(index)
        return result

    def _build_tiled(self, lengths, histories, query_lengths):
        assert self._prefill_scratch is not None
        batch = len(lengths)
        if (
            not 0 < batch <= self.decode_batch
            or not any(h is not None for h in histories)
            or torch.cuda.current_stream(self.device) != self.stream
        ):
            raise ValueError("invalid tiled Forge batch")
        prefixes = [next(iter(h.values())).prefix_tokens if h else 0 for h in histories]
        if any(
            not 0 < n <= self.max_seq_len or n - count < prefix
            for n, count, prefix in zip(lengths, query_lengths, prefixes)
        ):
            raise ValueError("invalid tiled Forge visible prefix")
        partitions = tuple(
            tuple(
                self.tiled_kernel.select_parts(
                    end - count,
                    count,
                    self.prefill_parts,
                    len(self._prefill_scratch.partial),
                )
            )
            for end, count in zip(lengths, query_lengths)
        )
        rows = batch * _HEADS
        words = rows * 18
        index = self._acquire_staging()
        host = self._copies[index][: words * len(self.layers)]
        result: dict[str, DecodeBinding | TiledBinding] = {}
        dummy = next(h for h in histories if h is not None)
        for i, name in enumerate(self.layers):
            cpu = host[i * words : (i + 1) * words]
            gpu = self._gpu[i * words : (i + 1) * words]
            meta = cpu[: rows * 10].numpy().reshape(rows, 10)
            ptrs = cpu[rows * 10 :].numpy().reshape(rows, 8)
            meta.fill(0)
            ptrs.fill(0)
            for request, (history, prefix, end) in enumerate(
                zip(histories, prefixes, lengths)
            ):
                layer = (history if history is not None else dummy)[name]
                bases = layer.pointers
                for head in range(_HEADS):
                    record, kbytes, vbytes, kbase = layer.head_offsets(head)
                    row = request * _HEADS + head
                    ptrs[row] = bases
                    meta[row] = (
                        record,
                        prefix,
                        end - prefix,
                        head * layer.bank_k.shape[1] * 256,
                        kbytes,
                        vbytes,
                        0,
                        0,
                        0,
                        kbase,
                    )
            payloads = tuple(t for h in histories if h for t in h[name].launch_tensors)
            plan = TiledPrefillPlan(
                gpu[: rows * 10].view(rows, 10),
                gpu[rows * 10 :].view(rows, 8),
                self.rotary,
                self.lookup,
                payloads,
                batch,
                max(lengths),
                owners=tuple(h[name] for h in histories if h),
                compressed_pages=_uses_compressed_pages(histories, name),
            )
            result[name] = TiledBinding(
                self.tiled_kernel,
                plan,
                self._prefill_scratch,
                query_lengths,
                tuple(lengths),
                self.prefill_parts,
                partitions,
            )
        self._available.pop()
        self._gpu[: len(host)].copy_(host, non_blocking=True)
        self._events[index].record(self.stream)
        self._pending.append(index)
        return result

    def _fill_layer(
        self, name, histories, lengths, prefixes, counts, meta, pointers, jobs
    ):
        # Dense rows in a mixed batch need valid resource bases but read no history.
        dummy = next(h[name] for h in histories if h is not None)
        first_job = 0
        meta.fill(0)
        jobs.fill(0)
        pointers.fill(0)
        for row, (history, length, prefix, count) in enumerate(
            zip(histories, lengths, prefixes, counts)
        ):
            layer = history[name] if history is not None else dummy
            base_ptrs = layer.pointers
            split = self._split_ids[:count]
            for head in range(_HEADS):
                record, kbytes, vbytes, kbase = layer.head_offsets(head)
                bh = row * _HEADS + head
                pointers[bh] = base_ptrs
                meta[bh] = (
                    record,
                    prefix,
                    length - prefix,
                    0,
                    kbytes,
                    vbytes,
                    0,
                    first_job,
                    count,
                    kbase,
                )
                part = jobs[first_job : first_job + count]
                part[:, 0] = bh
                part[:, 1] = split
                part[:, 2] = split * _TILE
                part[:, 3] = np.minimum(part[:, 2] + _TILE, length)
                part[:, 4] = prefix
                part[:, 5] = length
                part[:, 6:10] = (
                    record,
                    kbytes,
                    vbytes,
                    kbase,
                )
                part[:, 10] = head * layer.bank_k.shape[1] * 256
                part[:, 12] = first_job + split
                first_job += count
