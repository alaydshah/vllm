# SPDX-License-Identifier: Apache-2.0
# ruff: noqa: E501
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Frozen-bank single-owner projection draft; no anchor management or publication.

Inputs are already source/phase validated by the engine. This primitive requires
same-bank prior rows; version migration/retired-anchor repair is a separate safe
point operation. It never consumes another owner's moments or changes a bank.
GPU qualification and carrier binding remain required.

Purpose
-------
Core of the per-owner encoder for one (layer, KV head): extend an owner's
compressed token stream from ``old_end`` to ``new_end`` tokens against a
**frozen** anchor bank, then choose which tokens get a 2-bit residual.

Steps (:func:`project_trigger`):

1. Copy the prior stream rows ``[0, old_end)`` unchanged (same bank, so their
   projections are still valid).
2. For new rows ``[old_end, new_end)`` in chunks of 256: fetch the exact
   originals (pre-rotary K and V, float32), project each row onto its best
   anchor with ``projection`` (parent id + FP16 gamma, see
   ``projection_finish``), and record squared residual energies ``ek``/``ev``,
   squared row norms ``knorm``/``vnorm`` and a relative error.
3. Compute per-token residual utilities from the owner's attention moments
   (all tokens, old and new):

       uk = ek * (qw2 * vnorm + qoutw2)     (K residual utility)
       uv = w2 * ev                         (V residual utility)

4. Select the top ``quota_k`` / ``quota_v`` tokens by utility (stable sort,
   over the whole stream, so old tokens can enter or leave the selection) and
   pack their 2-bit residuals with ``selected_residual.pack_selected`` (or the
   cached variant if ``prior_selected`` is given).

Stream tensor fields returned (length ``new_end``, on the bank's device):
``kp``/``vp`` int64 parent ids, ``kc``/``vc`` FP16 gamma, ``ek``/``ev``,
``knorm``/``vnorm``, ``error`` (float32), ``uk``/``uv`` utilities,
``kmask``/``vmask`` bool selection masks.

Pipeline position: encoder. Called by ``trigger_encode.encode_owner`` (owner
turn boundary), ``late_prefill``/``async_late_prefill`` (``old_end=0``) and
``gpu_build_helpers.full_oracle``. GPU work; the source fetchers and some
validation checks (``.any()`` / ``isfinite().all()`` in Python conditions)
host-sync, so it must not run inside CUDA graph capture.

Status: production path (despite the "draft" wording in the title).
"""

import torch

from .selected_residual import pack_selected, pack_selected_cached


@torch.no_grad()
def project_trigger(
    *,
    prior,
    old_end,
    new_end,
    bank_k,
    bank_v,
    bank_version,
    prior_bank_version,
    fetch_exact,
    projection,
    pack_residual,
    fetch_positions,
    moments,
    quota_k,
    quota_v,
    prior_selected=None,
    bank_k_norm=None,
    bank_v_norm=None,
    row_tile=256,
):
    """Extend one owner/head stream against a frozen bank and pick residuals.

    Args:
        prior: prior stream dict (fields as in the module docstring, each
            ``[old_end]``); may be ``{}`` when ``old_end == 0``.
        old_end: tokens already encoded in ``prior``.
        new_end: tokens to cover after this call (excludes the BF16 tail).
        bank_k, bank_v: float32 ``[A, 256]`` decoded anchor banks (pre-rotary K).
        bank_version, prior_bank_version: must be equal (frozen-bank append).
        fetch_exact: ``(begin, end) -> (key, value)`` float32 ``[end-begin, 256]``
            exact originals (pre-rotary K).
        projection: ``(x, bank) -> (rec, scores, parents, coeff)``.
        pack_residual: ``(residual, plane, bits) -> uint8 rows``.
        fetch_positions: ``(ids, plane) -> float32 [len(ids), 256]`` exact rows.
        moments: dict of the four float32 ``[new_end]`` per-token moments
            ``mass, w2, qw2, qoutw2`` (non-negative, finite).
        quota_k, quota_v: number of tokens that get a K / V residual.
        prior_selected: optional prior ``{'k': carrier, 'v': carrier}`` to reuse
            already packed residual bytes.
        row_tile: Bounded projection/fetch rows (256 or 1024).
        bank_k_norm, bank_v_norm: Optional precomputed clamped anchor norms;
            the projection callback must accept ``norm=`` when supplied.

    Returns:
        dict with ``stream`` (tensors above), ``selected_residual``
        (``{'k': carrier, 'v': carrier}``, carrier =
        ``{'positions', 'raw'}``), ``bank_version``, ``projected_rows`` and
        zero counters for anchor additions/removals/repairs.

    Raises:
        ValueError: bank version change (repair needed), bad extents/quotas,
            invalid banks or moments, shape mismatches, parent ids outside the
            bank, or non-finite utilities.
    """
    if row_tile not in (256, 1024):
        raise ValueError("unsupported encoder row tile")
    if bank_version != prior_bank_version:
        raise ValueError("repair/version adoption required before frozen-bank append")
    if not 0 <= old_end <= new_end or min(quota_k, quota_v) < 0:
        raise ValueError("invalid owner extent/quota")
    if (
        bank_k.ndim != 2
        or bank_v.ndim != 2
        or bank_k.shape[1] != 256
        or bank_v.shape[1] != 256
        or not bank_k.shape[0]
        or not bank_v.shape[0]
        or bank_k.device != bank_v.device
    ):
        raise ValueError("invalid frozen banks")
    if set(moments) != {"mass", "w2", "qw2", "qoutw2"}:
        raise ValueError("all four validated moments required")
    for value in moments.values():
        if (
            value.ndim != 1
            or value.numel() != new_end
            or value.device != bank_k.device
            or not torch.isfinite(value).all()
            or (value < 0).any()
        ):
            raise ValueError("invalid current owner moments")
    # Owning candidate, preserving the installed owner's rollback state.
    # name -> (dtype, per-token trailing shape); all fields are per-token scalars.
    fields = {
        "kp": (torch.long, ()),
        "vp": (torch.long, ()),
        "kc": (torch.float16, ()),
        "vc": (torch.float16, ()),
        "ek": (torch.float32, ()),
        "ev": (torch.float32, ()),
        "knorm": (torch.float32, ()),
        "vnorm": (torch.float32, ()),
        "error": (torch.float32, ()),
    }
    stream = {}
    for name, (dtype, shape) in fields.items():
        # Fresh tensors (the prior stream is never modified in place).
        row = torch.zeros((new_end, *shape), dtype=dtype, device=bank_k.device)
        if old_end:
            if prior[name].shape != (old_end, *shape):
                raise ValueError("prior owner shape mismatch")
            row[:old_end].copy_(prior[name])
        stream[name] = row
    # Project only the newly appended rows, 256 at a time.
    for begin in range(old_end, new_end, row_tile):
        end = min(begin + row_tile, new_end)
        key, value = fetch_exact(begin, end)
        if key.shape != (end - begin, 256) or value.shape != key.shape:
            raise ValueError("exact append span mismatch")
        # pk/pv: predictions gamma*anchor; kp/vp: parent ids; kc/vc: FP16 gamma.
        pk, _, kp, kc = (
            projection(key, bank_k)
            if bank_k_norm is None
            else projection(key, bank_k, norm=bank_k_norm)
        )
        pv, _, vp, vc = (
            projection(value, bank_v)
            if bank_v_norm is None
            else projection(value, bank_v, norm=bank_v_norm)
        )
        rk, rv = key - pk, value - pv
        for name, data in [
            ("kp", kp),
            ("vp", vp),
            ("kc", kc),
            ("vc", vc),
            ("ek", rk.square().sum(-1)),
            ("ev", rv.square().sum(-1)),
            ("knorm", key.square().sum(-1)),
            ("vnorm", value.square().sum(-1)),
        ]:
            stream[name][begin:end].copy_(data)
        # Mean relative squared residual of K and V.
        stream["error"][begin:end] = 0.5 * (
            stream["ek"][begin:end] / stream["knorm"][begin:end].clamp_min(1e-12)
            + stream["ev"][begin:end] / stream["vnorm"][begin:end].clamp_min(1e-12)
        )
    for field, bank in [("kp", bank_k), ("vp", bank_v)]:
        if ((stream[field] < 0) | (stream[field] >= bank.shape[0])).any():
            raise ValueError("unrepaired dependency")
    # Residual utilities weighted by the owner's attention moments.
    stream["uk"] = stream["ek"] * (moments["qw2"] * stream["vnorm"] + moments["qoutw2"])
    stream["uv"] = moments["w2"] * stream["ev"]
    if not torch.isfinite(stream["uk"]).all() or not torch.isfinite(stream["uv"]).all():
        raise ValueError("owner selection utility overflow")
    for name, utility, quota in [("kmask", "uk", quota_k), ("vmask", "uv", quota_v)]:
        mask = torch.zeros(new_end, dtype=torch.bool, device=bank_k.device)
        if quota:
            # Top-quota tokens by utility; stable sort makes ties deterministic.
            mask[
                torch.argsort(stream[utility], descending=True, stable=True)[
                    : min(quota, new_end)
                ]
            ] = True
        stream[name] = mask
    selected = {}
    for prefix, bank, plane in [("k", bank_k, "key"), ("v", bank_v, "value")]:
        arguments = dict(
            positions=torch.nonzero(stream[prefix + "mask"], as_tuple=True)[0],
            parents=stream[prefix + "p"],
            coefficients=stream[prefix + "c"],
            bank=bank,
            plane=plane,
            fetch_positions=fetch_positions,
            pack_residual=pack_residual,
        )
        selected[prefix] = (
            pack_selected(**arguments)
            if prior_selected is None
            else pack_selected_cached(
                prior_selected=prior_selected[prefix], old_end=old_end, **arguments
            )
        )
    return dict(
        stream=stream,
        selected_residual=selected,
        bank_version=bank_version,
        projected_rows=new_end - old_end,
        anchor_added=0,
        anchor_removed=0,
        repaired_rows=0,
        scope="Single-owner same-bank candidate; selected-only residual draft; packet adaptation/publication and GPU validation pending",
    )
