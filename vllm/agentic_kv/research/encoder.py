# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Bounded encoder primitives behind SaveCodec; reference math stays available."""

import torch

from . import admission

BACKENDS = ("reference", "batched", "fused")
ENCODER_TILE = 1024
GEMM_TILE = 256


def gather(native, pages, positions, head, base, page, cos, sin):
    from .encoder_kernels import gather_unrotate

    if (
        native.shape[-1] != 512
        or native.stride(-1) != 1
        or cos.stride() != sin.stride()
    ):
        raise ValueError("unsupported fused native/rotary layout")
    key = torch.empty((len(positions), 256), device=native.device, dtype=torch.float32)
    # Preserve the reference V leading dimension for the unchanged GEMMs.
    value = torch.empty(
        (len(positions), 512), device=native.device, dtype=torch.float32
    )[:, 256:]
    if not len(positions):
        return key, value
    gather_unrotate[((len(positions) + 3) // 4,)](
        native,
        pages,
        positions,
        cos,
        sin,
        key,
        value,
        len(positions),
        head,
        base,
        page,
        *native.stride()[:3],
        *cos.stride(),
        value.stride(0),
        num_warps=4,
        enable_fp_fusion=False,
    )
    return key, value


def projection(x, bank, *, norm=None):
    """Keep reference GEMM shapes; fuse its score/scale/reconstruction epilogue."""
    if bank.shape[0] > 1024:
        return admission.projection(x, bank, norm=norm, chunk_size=GEMM_TILE)
    from .encoder_kernels import choose_reconstruct

    if norm is None:
        norm = bank.square().sum(-1).clamp_min(1e-20)
    rec = torch.empty_like(x, memory_format=torch.contiguous_format)
    scores = torch.empty(len(x), device=x.device)
    parents = torch.empty(len(x), device=x.device, dtype=torch.long)
    coeff = torch.empty(len(x), device=x.device, dtype=torch.float16)
    width = max(256, 1 << (bank.shape[0] - 1).bit_length())
    for begin in range(0, len(x), GEMM_TILE):
        end = min(begin + GEMM_TILE, len(x))
        dots = x[begin:end] @ bank.T
        choose_reconstruct[(end - begin,)](
            dots,
            bank,
            norm,
            rec[begin:end],
            scores[begin:end],
            parents[begin:end],
            coeff[begin:end],
            bank.shape[0],
            width,
            num_warps=4,
            enable_fp_fusion=False,
        )
    return rec, scores, parents, coeff
