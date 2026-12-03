# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Selected-only 2-bit residual packer with bulk source prefetch (production).

Same contract and arithmetic as ``selected_residual.pack_selected`` (which this
function replaces: ``selected_residual`` rebinds ``pack_selected`` to
:func:`batched_pack_selected` at import time). The only differences:

* if ``fetch_positions`` has a ``prefetch`` attribute (as the fetchers from
  ``batched_leased_exact.BatchedLeasedExact.head_fetchers`` do), all selected
  positions of the plane are gathered from the originals in one bulk call
  before the chunk loop, and ``fetch_positions.release()`` drops that cache
  afterwards;
* parent ids are cast to int64 before indexing (they may be stored as a
  narrower integer type).

Residual = exact - float(gamma) * bank[parent]; packed by ``pack_residual``
at 2 bits into 66-byte (K) or 68-byte (V) rows.

Pipeline position: encoder (residual stage of owner projection). GPU work;
the prefetch reads host originals and may host-sync.

Status: production path.
"""

import torch


@torch.no_grad()
def batched_pack_selected(
    *,
    positions,
    parents,
    coefficients,
    bank,
    plane,
    fetch_positions,
    pack_residual,
    chunk_rows=256,
):
    """Pack 2-bit residuals for the selected positions of one plane.

    Args:
        positions: int64 ``[M]`` strictly increasing selected token ids.
        parents: int ``[T]`` parent anchor id per token.
        coefficients: FP16 ``[T]`` gamma per token.
        bank: float32 ``[A, 256]`` frozen bank for this plane.
        plane: ``'key'`` or ``'value'``.
        fetch_positions: ``(ids, plane) -> float32 [len(ids), 256]`` exact rows;
            optional ``.prefetch(ids, plane)`` and ``.release()`` attributes.
        pack_residual: ``(residual, plane, bits) -> uint8 [rows, width]``.
        chunk_rows: rows per iteration.

    Returns:
        ``{'positions': positions.clone(), 'raw': uint8 [M, 66 or 68]}``.

    Raises:
        ValueError: invalid shapes/devices/order, parent outside the bank, or
            invalid fetched/packed data.
    """
    if plane not in ("key", "value") or chunk_rows < 1:
        raise ValueError("invalid plane/chunk size")
    if positions.ndim != 1 or positions.dtype != torch.long:
        raise ValueError("positions must be a one-dimensional int64 tensor")
    if parents.ndim != 1 or coefficients.shape != parents.shape:
        raise ValueError("invalid prefix metadata")
    if bank.ndim != 2 or bank.shape[1] != 256 or not bank.shape[0]:
        raise ValueError("invalid frozen bank")
    if (
        positions.device != bank.device
        or parents.device != bank.device
        or coefficients.device != bank.device
    ):
        raise ValueError("carrier devices differ")
    if positions.numel() and (
        (positions < 0).any() or (positions >= parents.numel()).any()
    ):
        raise ValueError("selected position outside prefix")
    if positions.numel() > 1 and (positions[1:] <= positions[:-1]).any():
        raise ValueError("selected positions must be strictly increasing")
    # Packed 2-bit row width: K 64 code bytes + 2 B norm; V 64 + 4 B scale/min.
    width = 66 if plane == "key" else 68
    # Only selected rows are allocated; zero selection owns an empty carrier.
    raw = torch.empty((positions.numel(), width), dtype=torch.uint8, device=bank.device)
    # One bulk gather of all selected rows for this plane, if supported.
    bulk = getattr(fetch_positions, "prefetch", None)
    if bulk is not None and positions.numel():
        bulk(positions, plane)
    for start in range(0, positions.numel(), chunk_rows):
        ids = positions[start : start + chunk_rows]
        parent = parents[ids].long()
        if ((parent < 0) | (parent >= bank.shape[0])).any():
            raise ValueError("unrepaired selected dependency")
        exact = fetch_positions(ids, plane)
        if (
            exact.shape != (ids.numel(), 256)
            or exact.device != bank.device
            or not torch.isfinite(exact).all()
        ):
            raise ValueError("invalid exact selected source")
        residual = (
            exact.float() - bank[parent].float() * coefficients[ids].float()[:, None]
        )
        encoded = pack_residual(residual, plane, 2)
        if (
            encoded.shape != (ids.numel(), width)
            or encoded.dtype != torch.uint8
            or encoded.device != bank.device
        ):
            raise ValueError("invalid packed selected residual")
        raw[start : start + ids.numel()].copy_(encoded)
    release = getattr(fetch_positions, "release", None)
    if release is not None:
        release()
    return {"positions": positions.clone(), "raw": raw}
