# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Immutable compressed pages and append-only GPU pointer tables.

Page payloads contain records and page-local correction indices. Anchors remain
bank-owned. Extending a history retains old page objects, never their parent
history/table, and only uploads new pointer metadata. Construction runs on the
background save stream; consumers retain tensors through their reader event.
"""

from dataclasses import dataclass
from typing import TYPE_CHECKING

import torch

if TYPE_CHECKING:
    from vllm.agentic_kv.attention.plans import ForgeHistoryLayer


@dataclass(frozen=True)
class PagedHistoryLayer:
    pages: tuple["ForgeHistoryLayer", ...]
    table: torch.Tensor  # int64 [4, pages, 4]: records, K codes, V codes, K scales
    page_size: int
    host_table: torch.Tensor
    payloads: tuple[torch.Tensor, ...]

    @classmethod
    def append(
        cls,
        pages: tuple["ForgeHistoryLayer", ...],
        previous: "PagedHistoryLayer | None" = None,
    ) -> "PagedHistoryLayer":
        if not pages:
            raise ValueError("compressed append needs new whole pages")
        size = pages[0].prefix_tokens
        if size < 2 or size % 2:
            raise ValueError("compressed page size must be positive and even")
        if previous is not None and previous.page_size != size:
            raise ValueError("compressed page size changed during append")
        all_pages = (() if previous is None else previous.pages) + pages
        bank = pages[0]
        if any(
            p.prefix_tokens != size
            or p.bank_k.data_ptr() != bank.bank_k.data_ptr()
            or p.bank_v.data_ptr() != bank.bank_v.data_ptr()
            for p in pages
        ):
            raise ValueError("compressed pages must share a size and anchor bank")
        if previous is not None and (
            previous.bank_k.data_ptr() != bank.bank_k.data_ptr()
            or previous.bank_v.data_ptr() != bank.bank_v.data_ptr()
        ):
            raise ValueError("cannot append across different anchor banks")
        # Only pointer metadata is copied for old pages. Each row points straight
        # to one head's streams; correction refs require no global relocation.
        addresses = [
            [
                (
                    p.records[head].data_ptr(),
                    p.k_codes.data_ptr() + p.k_bases[head] * 64,
                    p.v_codes.data_ptr() + p.v_bases[head] * 68,
                    p.k_scales.data_ptr() + p.k_bases[head] * 4,
                )
                for p in pages
            ]
            for head in range(4)
        ]
        host = torch.empty((4, len(all_pages), 4), dtype=torch.int64, pin_memory=True)
        prior = len(all_pages) - len(pages)
        if previous is not None:
            host[:, :prior].copy_(previous.host_table)
        host[:, prior:].copy_(torch.tensor(addresses, dtype=torch.int64))
        table = host.to(bank.records.device, non_blocking=True)
        payloads = (table, bank.bank_k, bank.bank_v) + tuple(
            t for page in all_pages for t in page.tensors[:4]
        )
        return cls(all_pages, table, size, host, payloads)

    @property
    def prefix_tokens(self) -> int:
        return len(self.pages) * self.page_size

    @property
    def bank_k(self) -> torch.Tensor:
        return self.pages[0].bank_k

    @property
    def bank_v(self) -> torch.Tensor:
        return self.pages[0].bank_v

    @property
    def launch_tensors(self) -> tuple[torch.Tensor, ...]:
        return (self.table, self.bank_k, self.bank_v)

    @property
    def pointers(self) -> tuple[int, ...]:
        return self.pages[0].pointers[:6] + (self.table.data_ptr(), self.page_size)

    @property
    def tensors(self) -> tuple[torch.Tensor, ...]:
        return self.payloads

    def head_offsets(self, head: int) -> tuple[int, int, int, int]:
        return (0, 0, 0, 0)

    def correction_count(self, key: bool, head: int = 0) -> int:
        return sum(p.correction_count(key, head) for p in self.pages)

    def validate(self, prefix: int, device: torch.device) -> None:
        if (
            not self.pages
            or self.prefix_tokens != prefix
            or self.page_size < 2
            or self.page_size % 2
            or self.table.shape != (4, len(self.pages), 4)
            or self.table.dtype != torch.int64
            or self.table.device != device
            or not self.table.is_contiguous()
        ):
            raise ValueError("invalid compressed page table")
        for page in self.pages:
            page.validate(self.page_size, device)
            if (
                page.bank_k.data_ptr() != self.bank_k.data_ptr()
                or page.bank_v.data_ptr() != self.bank_v.data_ptr()
            ):
                raise ValueError("compressed page bank mismatch")


def split_new_pages(
    layer: "ForgeHistoryLayer", page_size: int
) -> tuple["ForgeHistoryLayer", ...]:
    """Repack only newly encoded rows; never accept or copy a prior prefix.

    Group sparse correction rows by page once, then copy into independent page
    allocations. Every head gets an in-bounds dummy row for absent corrections.
    Only the small per-page counts cross to the background host encoder.
    """
    from vllm.agentic_kv.attention.plans import ForgeHistoryLayer

    if page_size <= 0 or layer.prefix_tokens % page_size:
        raise ValueError("new compressed span must contain whole pages")
    count = layer.prefix_tokens // page_size
    streams = {}
    for key, col in ((True, 2), (False, 3)):
        source_bases = layer.k_bases if key else layer.v_bases
        data = layer.k_codes if key else layer.v_codes
        for head in range(4):
            refs = layer.records[head, :, col].long()
            positions = torch.nonzero(refs >= 0).flatten()
            rows = refs[positions] + source_bases[head]
            counts = (
                torch.bincount(positions // page_size, minlength=count).cpu().tolist()
            )
            streams[key, head] = (
                positions,
                data[rows],
                layer.k_scales[rows] if key else None,
                counts,
            )
    offsets = {(key, head): 0 for key in (True, False) for head in range(4)}
    result = []
    for page in range(count):
        begin = page * page_size
        records = layer.records[:, begin : begin + page_size].contiguous()
        keys: list[torch.Tensor] = []
        values: list[torch.Tensor] = []
        scales: list[torch.Tensor] = []
        kbases: list[int] = []
        vbases: list[int] = []
        for key, col, output, bases, width in (
            (True, 2, keys, kbases, 64),
            (False, 3, values, vbases, 68),
        ):
            for head in range(4):
                pos, codes, norm, counts = streams[key, head]
                n = counts[page]
                start = offsets[key, head]
                stop = start + n
                bases.append(sum(len(t) for t in output))
                output.extend((codes[start:stop], codes.new_zeros((1, width))))
                records[head, :, col] = -1
                records[head, pos[start:stop] - begin, col] = torch.arange(
                    n, device=records.device, dtype=torch.int32
                )
                if key:
                    assert norm is not None
                    scales.extend((norm[start:stop], norm.new_zeros(1)))
                offsets[key, head] = stop
        result.append(
            ForgeHistoryLayer(
                records,
                torch.cat(keys),
                torch.cat(values),
                torch.cat(scales),
                layer.bank_k,
                layer.bank_v,
                (kbases[0], kbases[1], kbases[2], kbases[3]),
                (vbases[0], vbases[1], vbases[2], vbases[3]),
            )
        )
    return tuple(result)
