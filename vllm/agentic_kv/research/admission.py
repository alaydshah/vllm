# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Original research projection; no legacy bank refresh or admission engine."""

import torch


def projection(x, bank, *, norm=None, chunk_size=1024):
    """Project each row of ``x`` onto its best single bank anchor.

    Args:
        x: fp32 [N, D] rows (D = 256).
        bank: fp32 [A, D] decoded anchors.
        norm: Optional precomputed squared anchor norms, clamped to 1e-20.
        chunk_size: Maximum GEMM rows, preserving the caller's reference tile.

    Returns:
        ``(rec, scores, parents, coeff)``: ``rec`` fp32 [N, D] = gamma *
        bank[parent]; ``scores`` fp32 [N] = best (x.b)^2/||b||^2; ``parents``
        int64 [N]; ``coeff`` fp16 [N] = gamma. Rows are processed in chunks
        of 1024 to bound the [chunk, A] score matrix.
    """
    if norm is None:
        norm = bank.square().sum(-1).clamp_min(1e-20)
    rec = torch.empty_like(x)
    scores = torch.empty(len(x), device=x.device)
    parents = torch.empty(len(x), device=x.device, dtype=torch.long)
    coeff = torch.empty(len(x), device=x.device, dtype=torch.float16)
    for begin in range(0, len(x), chunk_size):
        a = x[begin : begin + chunk_size]
        dots = a @ bank.T  # [chunk, A]
        s = dots.square() / norm[None]
        best, parent = s.max(-1)
        # Optimal scale for the chosen anchor, rounded through fp16 so the
        # reconstruction matches what is stored.
        gamma = (dots.gather(1, parent[:, None])[:, 0] / norm[parent]).half().float()
        rec[begin : begin + len(a)] = gamma[:, None] * bank[parent]
        scores[begin : begin + len(a)] = best
        parents[begin : begin + len(a)] = parent
        coeff[begin : begin + len(a)] = gamma.half()
    return rec, scores, parents, coeff
