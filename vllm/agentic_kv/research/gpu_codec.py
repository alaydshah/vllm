# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
# SPDX-License-Identifier: Apache-2.0
# Codec rules adapted from the pinned vLLM-derived reference in this experiment.
"""GPU-resident same-position codecs and solvers; CPU is only needed for I/O.

Quantizer arithmetic uses FP32, metadata FP16, optimization/error reductions
FP64. No discrete-code search. All batch rows stay on the input tensor's device.

Purpose
-------
The vector quantizers used everywhere in Agentic KV, both for the 4-bit anchor
bank entries and for the 2-bit per-token residual rows:

* **Key plane** ("Lloyd-Max + Hadamard"): store the row's L2 norm as FP16,
  normalize the row to unit length, rotate it with an orthonormal
  Walsh-Hadamard transform (which makes coordinates roughly Gaussian with
  variance 1/dim), and quantize each coordinate to the nearest Lloyd-Max
  centroid for a Gaussian of that variance. Decoding looks up centroids,
  re-normalizes the centroid vector to unit length, multiplies by the stored
  norm and applies the (self-inverse) Hadamard transform.
* **Value plane** ("affine"): per-row min and scale = (max-min)/(2^bits-1),
  both FP16; codes = round((x-min)/scale).

Packed byte layout (:func:`pack_gpu`): ``dim*bits/8`` code bytes (8 codes of
``bits`` bits packed little-endian into ``bits`` bytes) followed by the FP16
metadata (K: 2 bytes norm; V: 4 bytes scale, min). For ``dim = 256``:

* 2-bit residual: K 64+2 = **66 B**, V 64+4 = **68 B** per row per head;
* 4-bit bank entry: K 128+2 = 130 B, V 128+4 = 132 B (262 B for a K/V pair).

Other helpers: partial RoPE rotation/inversion for the first 64 dims
(:func:`partial_rotary_gpu`), precomputed inverse centroid norms for packed
2-bit K rows (:func:`key_inverse_gpu`), and conversion of a packet's residual
index arrays to compact lookup form (:func:`compact_lookup`).

Pipeline position: encoder/bank codec, shared by bank building, encoders,
packet builders and reference kernels. A byte-identical copy lives at
``encoder_task/vendor/reference/gpu_codec.py``.

Invariants: pure tensor functions on the input's device; :func:`tables`
caches centroid tensors per (dim, bits, device). :func:`compact_lookup` hashes
tensors on the CPU (host sync) and hardcodes ``device='cuda'``.

Status: production path.
"""

import math

import torch

# Lloyd-Max centroids (sorted, symmetric) for a Gaussian with std 1/sqrt(256)
# = 0.0625, i.e. the coordinate distribution of a Hadamard-rotated unit vector
# of dim 256; keyed by bits. (E.g. 4-bit outermost 0.1707 ~= 2.73 sigma.)
# Not referenced in this module; GROUP_CENTROIDS[256] holds the same values.
CENTROIDS = {
    3: [
        -0.13439685106277466,
        -0.08394875377416611,
        -0.04722784459590912,
        -0.015311474911868572,
        0.015311474911868572,
        0.04722784459590912,
        0.08394875377416611,
        0.13439685106277466,
    ],
    4: [
        -0.1706826388835907,
        -0.12927794456481934,
        -0.10111761093139648,
        -0.07851609587669373,
        -0.05890301614999771,
        -0.041054993867874146,
        -0.024258611723780632,
        -0.0080267284065485,
        0.0080267284065485,
        0.024258611723780632,
        0.041054993867874146,
        0.05890301614999771,
        0.07851609587669373,
        0.10111761093139648,
        0.12927794456481934,
        0.1706826388835907,
    ],
}
# Lloyd-Max centroids keyed by [dim][bits]; dim 128 uses std 1/sqrt(128).
# 1-bit and 2-bit tables for dim 256 are added below (2-bit is used for the
# per-token residuals, 4-bit for anchor-bank entries).
GROUP_CENTROIDS = {
    128: {
        3: [
            -0.19006584584712982,
            -0.11872146278619766,
            -0.06679026037454605,
            -0.02165369503200054,
            0.02165369503200054,
            0.06679026037454605,
            0.11872146278619766,
            0.19006584584712982,
        ],
        4: [
            -0.2413817048072815,
            -0.18282662332057953,
            -0.14300189912319183,
            -0.11103852838277817,
            -0.08330143988132477,
            -0.058060530573129654,
            -0.034306857734918594,
            -0.011351509019732475,
            0.011351509019732475,
            0.034306857734918594,
            0.058060530573129654,
            0.08330143988132477,
            0.11103852838277817,
            0.14300189912319183,
            0.18282662332057953,
            0.2413817048072815,
        ],
    },
    256: {
        3: [
            -0.13439685106277466,
            -0.08394875377416611,
            -0.04722784459590912,
            -0.015311474911868572,
            0.015311474911868572,
            0.04722784459590912,
            0.08394875377416611,
            0.13439685106277466,
        ],
        4: [
            -0.1706826388835907,
            -0.12927794456481934,
            -0.10111761093139648,
            -0.07851609587669373,
            -0.05890301614999771,
            -0.041054993867874146,
            -0.024258611723780632,
            -0.0080267284065485,
            0.0080267284065485,
            0.024258611723780632,
            0.041054993867874146,
            0.05890301614999771,
            0.07851609587669373,
            0.10111761093139648,
            0.12927794456481934,
            0.1706826388835907,
        ],
    },
}
GROUP_CENTROIDS[256][1] = [-0.049867785, 0.049867785]
GROUP_CENTROIDS[256][2] = [
    -0.09434740990400314,
    -0.028285745531320572,
    0.028285745531320572,
    0.09434740990400314,
]
# Cache: (dim, bits, device string) -> (centroids, decision boundaries).
_TABLES = {}


def tables(bits, device, dim=256):
    """Return cached ``(centroids, boundaries)`` float32 tensors on ``device``.

    ``centroids`` has ``2**bits`` sorted values; ``boundaries`` has
    ``2**bits - 1`` midpoints between neighbours (nearest-centroid thresholds).
    """
    key = (dim, bits, str(device))
    if key not in _TABLES:
        c = torch.tensor(GROUP_CENTROIDS[dim][bits], device=device, dtype=torch.float32)
        _TABLES[key] = (c, (c[:-1] + c[1:]) / 2)
    return _TABLES[key]


def hadamard(x):
    """Orthonormal fast Walsh-Hadamard transform over the last dimension.

    The last dim must be a power of two. Scaled by ``1/sqrt(dim)`` so the
    transform is orthonormal and its own inverse. Returns a tensor with the
    input's shape.
    """
    shape = x.shape
    dim = shape[-1]
    v = x.reshape(-1, dim)
    width = 1
    while width < dim:
        # Butterfly stage: pair each block of `width` with its neighbour block.
        b = v.reshape(-1, dim // (2 * width), 2, width)
        left, right = b[:, :, 0], b[:, :, 1]
        v = torch.stack((left + right, left - right), dim=2).reshape(-1, dim)
        width *= 2
    return (v / math.sqrt(dim)).reshape(shape)


@torch.inference_mode()
def quantize_gpu(x, plane="key", bits=4, *, reconstruct=True):
    """Quantize rows of ``x`` (last dim 128 or 256) with the plane's codec.

    Args:
        x: tensor ``[..., dim]`` (any float dtype; computed in float32).
        plane: ``'key'`` (norm + Hadamard + Lloyd-Max) or anything else
            (treated as ``'value'``: per-row affine min/scale).
        bits: 1..4 bits per coordinate.
        reconstruct: also return the dequantized rows under ``'rec'``.

    Returns:
        dict with ``'codes'`` (uint8 ``[..., dim]``, one code per element),
        ``'params'`` (FP16 ``[..., 1]`` norm for K, ``[..., 2]`` (scale, min)
        for V) and optionally ``'rec'`` (float32 ``[..., dim]``).
    """
    x = x.float()
    assert x.shape[-1] in (128, 256) and bits in (1, 2, 3, 4)
    if plane == "key":
        norm = x.square().sum(-1, keepdim=True).sqrt()
        c, b = tables(bits, x.device, x.shape[-1])
        # Unit-normalize, rotate, then index of nearest centroid via boundaries.
        codes = torch.bucketize(hadamard(x / (norm + 1e-8)), b, right=True).to(
            torch.uint8
        )
        params = norm.half()
    else:
        minimum = x.amin(-1, keepdim=True)
        maximum = x.amax(-1, keepdim=True)
        # (1<<bits)-1 = number of quantization steps (e.g. 3 for 2-bit).
        scale = ((maximum - minimum) / ((1 << bits) - 1)).clamp_min(1e-8)
        codes = (
            torch.floor((x - minimum) / scale + 0.5)
            .clamp(0, (1 << bits) - 1)
            .to(torch.uint8)
        )
        params = torch.cat((scale, minimum), dim=-1).half()
    result = {"codes": codes, "params": params}
    # Packet writers reconstruct from the serialized bytes instead. Keep the
    # public default for callers that explicitly consume the reconstruction.
    if reconstruct:
        result["rec"] = decode_gpu(codes, params, plane, bits)
    return result


def decode_gpu(codes, params, plane, bits):
    """Dequantize ``codes`` (uint8 ``[..., dim]``) with FP16 ``params``.

    V: ``code*scale + min``. K: centroid lookup, renormalize the centroid
    vector to unit length, scale by the stored norm, inverse Hadamard.
    Returns float32 ``[..., dim]``.
    """
    if plane == "value":
        return codes.float() * params[..., :1].float() + params[..., 1:2].float()
    c, _ = tables(bits, codes.device, codes.shape[-1])
    v = c[codes.long()]
    inverse = 1 / torch.sqrt(v.square().sum(-1, keepdim=True) + 1e-16)
    return hadamard((v * inverse) * params[..., :1].float())


def pack_gpu(q, bits):
    """Eight codes fit exactly in `bits` bytes; no per-channel Python loop.

    Args:
        q: output of :func:`quantize_gpu` (``'codes'`` and ``'params'``).
        bits: bits per code.

    Returns:
        uint8 ``[..., dim*bits/8 + metadata_bytes]``: packed codes (code j of
        each group of 8 occupies bits ``[j*bits, (j+1)*bits)`` of a
        little-endian ``bits``-byte word) followed by the raw FP16 params bytes.
    """
    codes = q["codes"]
    shape = codes.shape[:-1]
    blocks = codes.shape[-1] // 8
    groups = codes.long().reshape(*shape, blocks, 8)
    shifts = torch.arange(8, device=codes.device) * bits
    word = (groups << shifts).sum(-1)
    bytes_ = (word[..., None] >> (torch.arange(bits, device=codes.device) * 8)) & 255
    codes_bytes = bytes_.to(torch.uint8).reshape(*shape, blocks * bits)
    metadata = q["params"].contiguous().view(torch.uint8).reshape(*shape, -1)
    return torch.cat((codes_bytes, metadata), dim=-1)


def unpack_gpu(payload, plane, bits):
    """Inverse of :func:`pack_gpu` followed by :func:`decode_gpu`.

    Args:
        payload: uint8 ``[..., n_code_bytes + metadata_bytes]``.
        plane: ``'key'`` (2 metadata bytes) or ``'value'`` (4 bytes).
        bits: bits per code.

    Returns:
        float32 reconstruction ``[..., dim]``.
    """
    # K stores one FP16 norm; V stores FP16 (scale, min).
    metadata_bytes = 2 if plane == "key" else 4
    n = payload.shape[-1] - metadata_bytes
    dim = n * 8 // bits
    shape = payload.shape[:-1]
    assert dim in (128, 256) and n * 8 == dim * bits
    groups = payload[..., :n].long().reshape(*shape, dim // 8, bits)
    word = (groups << (torch.arange(bits, device=payload.device) * 8)).sum(-1)
    codes = (
        (
            (word[..., None] >> (torch.arange(8, device=payload.device) * bits))
            & ((1 << bits) - 1)
        )
        .to(torch.uint8)
        .reshape(*shape, dim)
    )
    params = payload[..., n:].contiguous().view(torch.float16)
    return decode_gpu(codes, params, plane, bits)


def partial_rotary_gpu(x, cos, sin, inverse=False):
    """Apply (or undo) partial RoPE on the first 64 of 256 dims.

    Only dims 0..63 are rotary (pairs ``(i, i+32)``, half-split / NeoX style);
    dims 64.. pass through unchanged. Used to convert archived model-space
    (post-RoPE) K back to the pre-rotary space in which banks and residuals
    are encoded, and forward again in reference kernels.

    Args:
        x: ``[..., 256]`` (at least 64 dims).
        cos, sin: ``[..., >=32]`` per-position tables (first 32 used).
        inverse: if True, solve the 2x2 rotation exactly by dividing by
            ``cos^2 + sin^2`` (does not assume a unit rotation).

    Returns:
        float32 for the 64 rotated dims concatenated with the untouched rest
        (the rest keeps ``x``'s dtype; torch.cat promotes as needed).
    """
    first = x[..., :32].double()
    second = x[..., 32:64].double()
    c = cos[..., :32].double()
    s = sin[..., :32].double()
    if inverse:
        d = c.square() + s.square()
        a = (c * first + s * second) / d
        b = (c * second - s * first) / d
    else:
        a = c * first - s * second
        b = s * first + c * second
    return torch.cat((a.float(), b.float(), x[..., 64:]), -1)


def key_inverse_gpu(payload, bits=2):
    """Per-row ``1/||centroid vector||`` for packed K rows (default 2-bit).

    Kernels multiply the centroid vector by this factor and the stored norm
    instead of recomputing the renormalization at decode time.

    Args:
        payload: uint8 ``[..., n_code_bytes + 2]`` packed K rows.

    Returns:
        float32 ``[...]``.
    """
    # Strip the 2-byte FP16 norm; the rest are code bytes.
    n = payload.shape[-1] - 2
    dim = n * 8 // bits
    shape = payload.shape[:-1]
    groups = payload[..., :n].long().reshape(*shape, dim // 8, bits)
    word = (groups << (torch.arange(bits, device=payload.device) * 8)).sum(-1)
    ids = (
        (
            (word[..., None] >> (torch.arange(8, device=payload.device) * bits))
            & ((1 << bits) - 1)
        )
        .long()
        .reshape(*shape, dim)
    )
    c, _ = tables(bits, payload.device, dim)
    v = c[ids]
    return (1 / torch.sqrt(v.square().sum(-1) + 1e-16)).clone()


def compact_lookup(p):
    """Replace a packet's per-token residual index arrays by compact lookups.

    Input (in the packet dict ``p``, all on CUDA): ``ki``/``vi`` int32
    ``[b workers, h heads, n tokens]`` giving each token's row in the packed
    residual arrays ``kr``/``vr`` (``-1`` = no residual), ``kmask``/``vmask``,
    and ``lengths`` ``[b]``.

    Output written into ``p``:

    * K: the tokens with a K residual must form one contiguous run that ends
      at ``lengths`` (checked by assertion), so they are described by
      ``kstart`` ``[b, h]`` (first token of the run) and ``koffset`` ``[b, h]``
      (row in ``kr`` of that first token).
    * V: ``vbits`` uint32 ``[b, h, ceil(n/32)]`` bitmask of tokens that have a
      V residual, ``vprefix`` int32 ``[b, h, words]`` exclusive prefix count of
      set bits (global across all b, h, words), and ``vr`` permuted into that
      bitmask order (the permutation must be bijective).
    * ``ki``, ``vi``, ``kmask``, ``vmask`` are deleted.

    Returns:
        dict ``field -> sha256 hex`` of the input ``ki, vi, kmask, vmask, vr``
        (computed on CPU; host sync).
    """
    import hashlib

    source = {
        k: hashlib.sha256(
            p[k].cpu().contiguous().view(torch.uint8).numpy().tobytes()
        ).hexdigest()
        for k in ["ki", "vi", "kmask", "vmask", "vr"]
    }
    b, h, n = p["ki"].shape
    active = p["ki"] >= 0
    counts = active.sum(-1).int()
    p["kstart"] = p["lengths"][:, None] - counts
    minimum = torch.where(active, p["ki"], 2147483647).amin(-1)
    p["koffset"] = torch.where(counts > 0, minimum, 0).int()
    tok = torch.arange(n, device="cuda")[None, None, :]
    valid = (tok >= p["kstart"][..., None]) & (tok < p["lengths"][:, None, None])
    expected = p["koffset"][..., None] + tok - p["kstart"][..., None]
    assert torch.equal(active, valid) and torch.equal(
        p["ki"][active].long(), expected[active].long()
    ), "K residual rows must be contiguous after stable K flag sort"
    vi = p["vi"]
    # Residual row ids in row-major (b, h, token) order of the mask.
    indices = vi[vi >= 0].long()
    mask = vi >= 0
    # 32 tokens per uint32 bitmask word.
    words = (n + 31) // 32
    padded = torch.zeros(b, h, words * 32, device="cuda", dtype=torch.bool)
    padded[..., :n] = mask
    lanes = padded.reshape(b, h, words, 32)
    shifts = torch.arange(32, device="cuda")
    p["vbits"] = (lanes.long() << shifts).sum(-1).to(torch.uint32)
    counts = lanes.sum(-1).flatten().int()
    p["vprefix"] = (counts.cumsum(0, dtype=torch.int32) - counts).reshape(b, h, words)
    if indices.numel():
        assert (
            indices.numel() == p["vr"].shape[0]
            and torch.unique(indices).numel() == indices.numel()
        ), "V packet permutation must be bijective"
        p["vr"] = p["vr"][indices].clone()
    for k in ["ki", "vi", "kmask", "vmask"]:
        del p[k]
    return source
