# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Original selected-packet reuse helper, unused by append-only reranking."""

import torch

from .batched_selected_residual import batched_pack_selected as pack_selected


@torch.no_grad()
def pack_selected_cached(*, prior_selected, old_end, **kwargs):
    """Reuse immutable same-bank payloads; caller proves source/coeff continuity.

    This preserves previously published quantized bytes, which may differ from
    re-quantizing the original residual. Qualification must compare the two;
    this optional path is not enabled by default in encode_owner.

    (Note: ``live_delta_frames.encode_live_delta`` does enable it by passing
    ``reuse_selected=True`` to ``encode_owner``.)

    Args:
        prior_selected: previous carrier ``{'positions', 'raw'}`` of this plane;
            positions strictly increasing and all ``< old_end``.
        old_end: number of tokens encoded in the prior stream.
        **kwargs: arguments of :func:`pack_selected` (``positions`` = the new
            strictly increasing selection, ``plane``, ``parents``, ...).

    Returns:
        New carrier plus ``reuse_metrics`` (reused rows, freshly packed rows in
        the new span, freshly packed rows that were in the old span).

    Raises:
        ValueError: malformed prior carrier or new positions.
    """
    positions = kwargs["positions"]
    previous = prior_selected["positions"].to(positions.device)
    payload = prior_selected["raw"].to(positions.device)
    # Packed 2-bit row width: K 64 code bytes + 2 B norm; V 64 + 4 B scale/min.
    width = 66 if kwargs["plane"] == "key" else 68
    if (
        previous.dtype != torch.long
        or previous.ndim != 1
        or payload.dtype != torch.uint8
        or payload.shape != (previous.numel(), width)
        or (previous < 0).any()
        or (previous >= old_end).any()
        or (previous[1:] <= previous[:-1]).any()
    ):
        raise ValueError("invalid prior selected carrier")
    if (
        positions.ndim != 1
        or positions.dtype != torch.long
        or (positions[1:] <= positions[:-1]).any()
    ):
        raise ValueError("invalid new selected positions")
    # For each new position, find it in the previous selection (if present).
    rank = torch.searchsorted(previous, positions)
    reused = torch.zeros_like(positions, dtype=torch.bool)
    if previous.numel():
        reused = (rank < previous.numel()) & (
            previous[rank.clamp_max(previous.numel() - 1)] == positions
        )
    fresh = ~reused
    packed = pack_selected(**dict(kwargs, positions=positions[fresh]))
    raw = torch.empty(
        (positions.numel(), width), dtype=torch.uint8, device=positions.device
    )
    raw[fresh] = packed["raw"]
    if previous.numel():
        raw[reused] = payload[rank[reused]]
    return dict(
        positions=positions.clone(),
        raw=raw,
        reuse_metrics=dict(
            reused_rows=int(reused.sum()),
            new_span_rows=int((positions[fresh] >= old_end).sum()),
            old_reselected_rows=int((positions[fresh] < old_end).sum()),
        ),
    )
