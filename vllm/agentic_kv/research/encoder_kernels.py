# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Save-stream kernels; no allocation, publication or request lifecycle."""

from vllm.triton_utils import tl
from vllm.triton_utils import triton as tr


@tr.jit
def gather_unrotate(
    Native,
    Pages,
    Positions,
    Cos,
    Sin,
    Key,
    Value,
    N,
    Head,
    Base,
    Page: tl.constexpr,
    S0: tl.constexpr,
    S1: tl.constexpr,
    S2: tl.constexpr,
    C0: tl.constexpr,
    C1: tl.constexpr,
    V0: tl.constexpr,
):
    row = tl.program_id(0) * 4 + tl.arange(0, 4)
    col = tl.arange(0, 256)
    position = tl.load(Positions + row, row < N, 0)
    physical = tl.load(Pages + position // Page, row < N, 0)
    offset = physical * S0 + Head * S1 + (position % Page) * S2
    key = tl.load(Native + offset[:, None] + col[None, :], row[:, None] < N, 0).to(
        tl.float32
    )
    pair = tl.load(
        Native + offset[:, None] + ((col + 32) % 64)[None, :],
        (row[:, None] < N) & (col[None, :] < 64),
        0,
    ).to(tl.float32)
    rotary = (position + Base)[:, None] * C0 + (col % 32)[None, :] * C1
    cosine = tl.load(Cos + rotary, (row[:, None] < N) & (col[None, :] < 64), 0)
    sine = tl.load(Sin + rotary, (row[:, None] < N) & (col[None, :] < 64), 0)
    left, right = key * cosine, pair * sine
    result = tl.where(
        col[None, :] < 64, tl.where(col[None, :] < 32, left + right, left - right), key
    )
    value = tl.load(
        Native + offset[:, None] + 256 + col[None, :], row[:, None] < N, 0
    ).to(tl.float32)
    tl.store(Key + row[:, None] * 256 + col[None, :], result, row[:, None] < N)
    tl.store(Value + row[:, None] * V0 + col[None, :], value, row[:, None] < N)


@tr.jit
def choose_reconstruct(
    Dots,
    Bank,
    Norm,
    Rec,
    Scores,
    Parents,
    Coeff,
    A: tl.constexpr,
    Width: tl.constexpr,
):
    row = tl.program_id(0)
    index = tl.arange(0, Width)
    dots = tl.load(Dots + row * A + index, index < A, 0)
    norm = tl.load(Norm + index, index < A, 1)
    score = tl.where(index < A, tl.div_rn(dots * dots, norm), -float("inf"))
    nan = (score != score) & (index < A)
    has_nan = tl.sum(nan.to(tl.int32), 0) > 0
    best = tl.where(has_nan, float("nan"), tl.max(score, 0))
    parent = tl.min(
        tl.where(
            tl.where(has_nan, nan, score == best),
            index,
            2147483647,
        ),
        0,
    )
    selected = tl.load(Dots + row * A + parent)
    denominator = tl.load(Norm + parent)
    gamma = tl.div_rn(selected, denominator).to(tl.float16).to(tl.float32)
    dim = tl.arange(0, 256)
    anchor = tl.load(Bank + parent * 256 + dim)
    tl.store(Rec + row * 256 + dim, anchor * gamma)
    tl.store(Scores + row, best)
    tl.store(Parents + row, parent)
    tl.store(Coeff + row, gamma)
