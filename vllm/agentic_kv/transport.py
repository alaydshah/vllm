# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Versioned raw CPU payloads and caller-budgeted GPU staging.

This module owns no requests, cache policy, reservations or transfer queue.
Callers reserve persistent CPU bytes plus serializer temporary space, bounded
pinned workspace and GPU slabs. They retain each PendingTransfer (and do not
reuse its slabs) until its event completes. GPU submission never waits on host.
The pack_* GPU conveniences may wait only on the caller's background thread.
"""

import json
import math
import struct
import sys
from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any

import torch

_MAGIC = b"AKVTENS1"
_ALIGNMENT = 16
_DTYPES = {
    "u8": (torch.uint8, 1),
    "i8": (torch.int8, 1),
    "i16": (torch.int16, 2),
    "i32": (torch.int32, 4),
    "i64": (torch.int64, 8),
    "f16": (torch.float16, 2),
    "bf16": (torch.bfloat16, 2),
    "f32": (torch.float32, 4),
    "f64": (torch.float64, 8),
    "bool": (torch.bool, 1),
}
_NAMES = {dtype: name for name, (dtype, _) in _DTYPES.items()}


def _align(size: int) -> int:
    return (size + _ALIGNMENT - 1) // _ALIGNMENT * _ALIGNMENT


def _layout(tensors: Mapping[str, torch.Tensor], metadata: Mapping[str, Any]):
    if sys.byteorder != "little" or not tensors:
        raise ValueError(
            "raw tensor bundles require little endian and nonempty tensors"
        )
    entries, offset = [], 0
    for name, tensor in tensors.items():
        if not isinstance(name, str) or not name or tensor.dtype not in _NAMES:
            raise ValueError("unsupported raw tensor name or dtype")
        if not tensor.is_contiguous():
            raise ValueError("raw tensor serialization requires contiguous tensors")
        count = tensor.numel() * tensor.element_size()
        entries.append(
            dict(
                name=name,
                dtype=_NAMES[tensor.dtype],
                shape=list(tensor.shape),
                offset=offset,
                nbytes=count,
            )
        )
        offset = _align(offset + count)
    header = dict(
        version=1, metadata=dict(metadata), tensors=entries, payload_bytes=offset
    )
    encoded = json.dumps(header, separators=(",", ":"), allow_nan=False).encode()
    prefix = _MAGIC + struct.pack("<Q", len(encoded)) + encoded
    return header, prefix + bytes(_align(len(prefix)) - len(prefix))


def _parse(blob: bytes):
    if type(blob) is not bytes or len(blob) < 16 or blob[:8] != _MAGIC:
        raise ValueError("invalid raw tensor bundle magic")
    length = struct.unpack_from("<Q", blob, 8)[0]
    if length > len(blob) - 16:
        raise ValueError("truncated raw tensor bundle header")
    try:
        header = json.loads(blob[16 : 16 + length])
        base = _align(16 + length)
        if (
            header["version"] != 1
            or not isinstance(header["metadata"], dict)
            or not isinstance(header["tensors"], list)
            or not header["tensors"]
            or type(header["payload_bytes"]) is not int
        ):
            raise ValueError("unsupported raw tensor bundle schema")
        names, prior = set(), 0
        for entry in header["tensors"]:
            name, shape, dtype = entry["name"], entry["shape"], entry["dtype"]
            offset, count = entry["offset"], entry["nbytes"]
            if (
                not isinstance(name, str)
                or not name
                or name in names
                or not isinstance(shape, list)
                or any(type(d) is not int or d < 0 for d in shape)
                or dtype not in _DTYPES
                or type(offset) is not int
                or type(count) is not int
                or offset < prior
                or offset % _ALIGNMENT
                or count != math.prod(shape) * _DTYPES[dtype][1]
            ):
                raise ValueError("invalid raw tensor bundle descriptor")
            names.add(name)
            prior = offset + count
        if (
            _align(prior) != header["payload_bytes"]
            or len(blob) != base + header["payload_bytes"]
        ):
            raise ValueError("raw tensor payload length mismatch")
        return header, memoryview(blob)[base:]
    except (KeyError, TypeError, UnicodeDecodeError, json.JSONDecodeError) as error:
        raise ValueError("malformed raw tensor bundle header") from error


def payload_bytes(blob: bytes) -> int:
    """Return the exact GPU slab requirement after validating the CPU blob."""
    return _parse(blob)[0]["payload_bytes"]


def _check_slab(slab: torch.Tensor, size: int, *, device: str) -> None:
    if (
        slab.dtype != torch.uint8
        or slab.ndim != 1
        or not slab.is_contiguous()
        or slab.device.type != device
        or slab.numel() < size
        or slab.data_ptr() % _ALIGNMENT
    ):
        raise ValueError("raw tensor slab has invalid geometry or capacity")


def _views(header, slab: torch.Tensor) -> dict[str, torch.Tensor]:
    return {
        e["name"]: slab.narrow(0, e["offset"], e["nbytes"])
        .view(_DTYPES[e["dtype"]][0])
        .view(e["shape"])
        for e in header["tensors"]
    }


@dataclass(frozen=True)
class TensorBundle:
    tensors: dict[str, torch.Tensor]
    metadata: dict[str, Any]
    storage: torch.Tensor


@dataclass(frozen=True)
class PendingTransfer:
    bundle: TensorBundle
    ready: torch.cuda.Event
    owners: tuple[object, ...]

    def query(self) -> bool:
        return self.ready.query()

    def pack(self) -> bytes:
        """Produce immutable bytes only after a D2H copy has completed."""
        if not self.query():
            raise RuntimeError("raw tensor transfer has not completed")
        return pack_tensors(self.bundle.tensors, metadata=self.bundle.metadata)


def pack_tensors(
    tensors: Mapping[str, torch.Tensor], *, metadata: Mapping[str, Any] | None = None
) -> bytes:
    """Serialize CPU bit patterns without dtype conversion or pickle.

    The immutable output and temporary serializer copies belong to the caller's
    CPU budget. GPU inputs require copy_to_host or a background pack convenience.
    """
    header, prefix = _layout(tensors, metadata or {})
    if any(t.device.type != "cpu" for t in tensors.values()):
        raise ValueError("pack_tensors requires completed CPU tensors")
    chunks = [prefix]
    for entry in header["tensors"]:
        data = tensors[entry["name"]].reshape(-1).view(torch.uint8).numpy().tobytes()
        chunks.extend((data, bytes(_align(len(data)) - len(data))))
    return b"".join(chunks)


def unpack_tensors(blob: bytes, *, slab: torch.Tensor | None = None) -> TensorBundle:
    """Copy a CPU bundle into one writable CPU slab and return typed views."""
    header, raw = _parse(blob)
    if slab is None:
        slab = torch.empty(header["payload_bytes"], dtype=torch.uint8)
    _check_slab(slab, header["payload_bytes"], device="cpu")
    memoryview(slab.numpy())[: len(raw)] = raw
    return TensorBundle(_views(header, slab), header["metadata"], slab)


def copy_to_host(
    tensors: Mapping[str, torch.Tensor],
    *,
    host_slab: torch.Tensor,
    stream: torch.cuda.Stream,
    metadata: Mapping[str, Any] | None = None,
) -> PendingTransfer:
    """Submit D2H into bounded pinned storage; caller orders producer readiness."""
    header, _ = _layout(tensors, metadata or {})
    _check_slab(host_slab, header["payload_bytes"], device="cpu")
    if not host_slab.is_pinned() or any(
        t.device != stream.device for t in tensors.values()
    ):
        raise ValueError("D2H requires pinned storage and tensors on the copy device")
    views = _views(header, host_slab)
    with torch.cuda.stream(stream):
        for name, source in tensors.items():
            views[name].copy_(source, non_blocking=True)
            source.record_stream(stream)
        ready = torch.cuda.Event()
        ready.record(stream)
    return PendingTransfer(
        TensorBundle(views, dict(metadata or {}), host_slab),
        ready,
        (host_slab, *tensors.values()),
    )


def copy_to_device(
    blob: bytes,
    *,
    host_slab: torch.Tensor,
    device_slab: torch.Tensor,
    stream: torch.cuda.Stream,
) -> PendingTransfer:
    """Submit one H2D copy using reserved slabs; never allocate or wait on host."""
    header, raw = _parse(blob)
    _check_slab(host_slab, len(raw), device="cpu")
    _check_slab(device_slab, len(raw), device="cuda")
    if not host_slab.is_pinned() or device_slab.device != stream.device:
        raise ValueError("H2D requires pinned storage and a matching copy stream")
    memoryview(host_slab.numpy())[: len(raw)] = raw
    with torch.cuda.stream(stream):
        device_slab[: len(raw)].copy_(host_slab[: len(raw)], non_blocking=True)
        device_slab.record_stream(stream)
        ready = torch.cuda.Event()
        ready.record(stream)
    return PendingTransfer(
        TensorBundle(_views(header, device_slab), header["metadata"], device_slab),
        ready,
        (blob, host_slab, device_slab),
    )


def _pack(tensors, metadata, stream, host_slab):
    if all(t.device.type == "cpu" for t in tensors.values()):
        return pack_tensors(tensors, metadata=metadata)
    if stream is None or host_slab is None:
        raise ValueError(
            "GPU packing requires caller-reserved pinned storage and stream"
        )
    pending = copy_to_host(
        tensors, host_slab=host_slab, stream=stream, metadata=metadata
    )
    pending.ready.synchronize()  # Background packing convenience, never model dispatch.
    return pending.pack()


def pack_page(layers: Mapping[str, Any], *, stream=None, host_slab=None) -> bytes:
    """Export one newly encoded full-model page, excluding shared anchors."""
    tensors, geometry = {}, []
    size = None
    for index, (name, layer) in enumerate(layers.items()):
        if size is None:
            size = layer.prefix_tokens
        if layer.prefix_tokens != size:
            raise ValueError("full-model page layers have different lengths")
        layer.validate(size, layer.records.device)
        geometry.append(
            dict(name=name, k_bases=list(layer.k_bases), v_bases=list(layer.v_bases))
        )
        for field in ("records", "k_codes", "v_codes", "k_scales"):
            tensors[f"{index}/{field}"] = getattr(layer, field)
    return _pack(
        tensors, dict(kind="page", page_tokens=size, layers=geometry), stream, host_slab
    )


def _bundle(value: bytes | TensorBundle | PendingTransfer) -> TensorBundle:
    if isinstance(value, bytes):
        return unpack_tensors(value)
    if isinstance(value, PendingTransfer):
        if not value.query():
            raise RuntimeError("raw tensor transfer has not completed")
        return value.bundle
    return value


def unpack_page(value, bank_layers: Mapping[str, tuple[torch.Tensor, torch.Tensor]]):
    """Bind decoded page views to an already-staged compatible anchor bundle."""
    from vllm.agentic_kv.attention.plans import ForgeHistoryLayer

    bundle = _bundle(value)
    if bundle.metadata.get("kind") != "page":
        raise ValueError("raw bundle is not a compressed page")
    layers = {}
    for index, geometry in enumerate(bundle.metadata["layers"]):
        name = geometry["name"]
        key, value = bank_layers[name]
        tensors = [
            bundle.tensors[f"{index}/{field}"]
            for field in ("records", "k_codes", "v_codes", "k_scales")
        ]
        kb, vb = geometry["k_bases"], geometry["v_bases"]
        if len(kb) != 4 or len(vb) != 4 or any(type(x) is not int for x in (*kb, *vb)):
            raise ValueError("invalid page correction bases")
        layer = ForgeHistoryLayer(
            tensors[0],
            tensors[1],
            tensors[2],
            tensors[3],
            key,
            value,
            (kb[0], kb[1], kb[2], kb[3]),
            (vb[0], vb[1], vb[2], vb[3]),
        )
        layer.validate(bundle.metadata["page_tokens"], bundle.storage.device)
        layers[name] = layer
    return layers


def pack_anchors(
    bank_layers: Mapping[str, tuple[torch.Tensor, torch.Tensor]],
    *,
    stream=None,
    host_slab=None,
) -> bytes:
    tensors = {}
    names = list(bank_layers)
    for index, (key, value) in enumerate(bank_layers.values()):
        if (
            key.dtype != torch.float32
            or value.dtype != torch.float32
            or key.shape != value.shape
            or key.ndim != 3
            or key.shape[0] != 4
            or key.shape[2] != 256
            or not 0 < key.shape[1] <= 65536
        ):
            raise ValueError("invalid raw anchor bundle geometry")
        tensors[f"{index}/key"], tensors[f"{index}/value"] = key, value
    return _pack(tensors, dict(kind="anchors", layers=names), stream, host_slab)


def unpack_anchors(value):
    bundle = _bundle(value)
    if bundle.metadata.get("kind") != "anchors":
        raise ValueError("raw bundle is not an anchor bank")
    result = {
        name: (bundle.tensors[f"{i}/key"], bundle.tensors[f"{i}/value"])
        for i, name in enumerate(bundle.metadata["layers"])
    }
    for key, value in result.values():
        if (
            key.dtype != torch.float32
            or value.dtype != torch.float32
            or key.shape != value.shape
            or key.ndim != 3
            or key.shape[0] != 4
            or key.shape[2] != 256
            or not 0 < key.shape[1] <= 65536
        ):
            raise ValueError("invalid restored anchor bundle geometry")
    return result
