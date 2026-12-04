# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Raw transport must preserve exact packed bits and enforce caller capacity."""

import json
import struct

import pytest
import torch

from vllm.agentic_kv.transport import (
    PendingTransfer,
    copy_to_device,
    copy_to_host,
    pack_anchors,
    pack_page,
    pack_tensors,
    payload_bytes,
    unpack_anchors,
    unpack_page,
    unpack_tensors,
)


def _bits(tensor):
    return tensor.reshape(-1).view(torch.uint8)


def _layers(device):
    from vllm.agentic_kv.attention.plans import ForgeHistoryLayer

    result = {}
    for name in ("layer.1", "layer.3"):
        records = torch.zeros((4, 16, 4), dtype=torch.int32, device=device)
        records[..., 1] = 0x3C003C00
        records[..., 2:] = -1
        records[:, 0, 2] = 0
        result[name] = ForgeHistoryLayer(
            records,
            torch.arange(256, dtype=torch.int32, device=device)
            .to(torch.uint8)
            .view(4, 64),
            torch.arange(272, dtype=torch.int32, device=device)
            .to(torch.uint8)
            .view(4, 68),
            torch.arange(4, dtype=torch.float32, device=device),
            torch.randn((4, 3, 256), device=device),
            torch.randn((4, 3, 256), device=device),
            (0, 1, 2, 3),
            (0, 1, 2, 3),
        )
    return result


def test_raw_gdn_and_scalar_bits_roundtrip_in_one_bounded_cpu_slab():
    conv = torch.tensor([0, 1, -1, 32767, -32768], dtype=torch.int16).view(
        torch.bfloat16
    )
    tensors = {
        "conv": conv,
        "recurrent": torch.arange(24).float().reshape(2, 3, 4),
        "flag": torch.tensor(19),
        "empty": torch.empty(0, dtype=torch.uint8),
    }
    blob = pack_tensors(tensors, metadata={"kind": "gdn", "tokens": 832})
    slab = torch.full((payload_bytes(blob) + 16,), 255, dtype=torch.uint8)
    restored = unpack_tensors(blob, slab=slab)
    assert restored.metadata == {"kind": "gdn", "tokens": 832}
    for name, value in tensors.items():
        torch.testing.assert_close(
            _bits(value), _bits(restored.tensors[name]), rtol=0, atol=0
        )
        if value.numel():
            assert restored.tensors[name].data_ptr() % 16 == 0
            assert (
                restored.tensors[name].untyped_storage().data_ptr() == slab.data_ptr()
            )
    restored.tensors["conv"].zero_()
    torch.testing.assert_close(
        _bits(unpack_tensors(blob).tensors["conv"]), _bits(conv), rtol=0, atol=0
    )
    assert torch.all(slab[-16:] == 255)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="native Forge layer imports")
def test_full_model_page_excludes_anchors_and_preserves_local_correction_refs():
    layers = _layers("cpu")
    banks = {name: (layer.bank_k, layer.bank_v) for name, layer in layers.items()}
    page_blob, bank_blob = pack_page(layers), pack_anchors(banks)
    bank = unpack_anchors(bank_blob)
    page = unpack_page(page_blob, bank)
    assert len(unpack_tensors(page_blob).tensors) == 4 * len(layers)
    for name, original in layers.items():
        for a, b in zip(original.tensors, page[name].tensors):
            torch.testing.assert_close(_bits(a), _bits(b), rtol=0, atol=0)
        assert page[name].k_bases == original.k_bases
        assert page[name].v_bases == original.v_bases
        assert page[name].bank_k is bank[name][0]
    with pytest.raises(ValueError, match="anchor bank"):
        unpack_anchors(page_blob)


def test_transport_rejects_corruption_and_undersized_slabs_without_reinterpretation():
    blob = pack_tensors({"x": torch.arange(8), "y": torch.ones(3)})
    for bad in (b"pickle-not-supported", blob[:-1], blob + b"extra"):
        with pytest.raises(ValueError):
            unpack_tensors(bad)
    with pytest.raises(ValueError, match="slab"):
        unpack_tensors(
            blob, slab=torch.empty(payload_bytes(blob) - 1, dtype=torch.uint8)
        )
    length = struct.unpack_from("<Q", blob, 8)[0]
    header = json.loads(blob[16 : 16 + length])
    header["tensors"][1]["offset"] = 0
    encoded = json.dumps(header).encode()
    prefix = blob[:8] + struct.pack("<Q", len(encoded)) + encoded
    prefix += bytes((-len(prefix)) % 16)
    payload = blob[(16 + length + 15) // 16 * 16 :]
    with pytest.raises(ValueError, match="descriptor"):
        unpack_tensors(prefix + payload)


def test_unfinished_transfer_never_waits_to_make_bytes():
    class Event:
        def query(self):
            return False

    bundle = unpack_tensors(pack_tensors({"x": torch.ones(4)}))
    pending = PendingTransfer(bundle, Event(), ())
    with pytest.raises(RuntimeError, match="not completed"):
        pending.pack()


@pytest.mark.skipif(
    not torch.cuda.is_available(), reason="GPU pinned transfer roundtrip"
)
def test_gpu_raw_page_and_anchor_staging_uses_caller_slabs_and_completion_events():
    device = torch.device("cuda", 0)
    layers = _layers(device)
    banks = {name: (layer.bank_k, layer.bank_v) for name, layer in layers.items()}
    stream = torch.cuda.Stream(device=device)
    produced = torch.cuda.Event()
    produced.record()
    stream.wait_event(produced)
    host = torch.empty(1 << 20, dtype=torch.uint8, pin_memory=True)
    page_blob = pack_page(layers, stream=stream, host_slab=host)
    bank_blob = pack_anchors(banks, stream=stream, host_slab=host)
    staged = []
    for blob in (page_blob, bank_blob):
        slab = torch.empty(payload_bytes(blob), dtype=torch.uint8, device=device)
        transfer = copy_to_device(blob, host_slab=host, device_slab=slab, stream=stream)
        transfer.ready.synchronize()  # Test completion boundary, not submission.
        assert transfer.query()
        assert transfer.bundle.storage is slab
        staged.append(transfer)
    bank = unpack_anchors(staged[1])
    page = unpack_page(staged[0], bank)
    for name, original in layers.items():
        for a, b in zip(original.tensors, page[name].tensors):
            torch.testing.assert_close(_bits(a), _bits(b), rtol=0, atol=0)
    # The primitive itself exposes asynchronous D2H and prevents hidden host waits.
    pending = copy_to_host(
        {"conv": layers["layer.1"].records},
        host_slab=host,
        stream=stream,
        metadata={"kind": "test"},
    )
    pending.ready.synchronize()
    got = unpack_tensors(pending.pack()).tensors["conv"]
    torch.testing.assert_close(got, layers["layer.1"].records.cpu(), rtol=0, atol=0)
