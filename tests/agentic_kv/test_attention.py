# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

from types import SimpleNamespace

import numpy as np
import pytest
import torch

from vllm.agentic_kv.attention.forge import DecodeWorkspace, PagedDecodePlan


@pytest.mark.parametrize("device", ["cpu", "cuda"])
def test_precomputed_projection_norms_preserve_ties_and_half_scales(device):
    """Reusing invariants must not change anchor choices or encoded FP16 scales."""
    if device == "cuda" and not torch.cuda.is_available():
        pytest.skip("requires GPU")
    from vllm.agentic_kv.research.admission import projection

    torch.manual_seed(71)
    x = torch.randn(1137, 256, device=device)
    bank = torch.randn(7, 256, device=device)
    bank[0].zero_()
    bank[2].copy_(bank[1])
    x[0].zero_()
    norm = bank.square().sum(-1).clamp_min(1e-20)
    for actual, expected in zip(projection(x, bank, norm=norm), projection(x, bank)):
        assert torch.equal(actual, expected)


@pytest.mark.parametrize("anchors", [7, 224, 1100])
def test_fused_encoder_projection_preserves_reference_gemm_choices(anchors):
    if not torch.cuda.is_available():
        pytest.skip("requires GPU")
    from vllm.agentic_kv.research import admission, encoder

    torch.manual_seed(71)
    # Strided V rows and duplicate/zero anchors cover ties and panel tails.
    x = torch.randn((1137, 512), device="cuda")[:, 256:]
    bank = torch.randn((anchors, 256), device="cuda")
    bank[0].zero_()
    bank[2].copy_(bank[1])
    x[0].zero_()
    norm = bank.square().sum(-1).clamp_min(1e-20)
    expected = admission.projection(x, bank, norm=norm, chunk_size=256)
    actual = encoder.projection(x, bank, norm=norm)
    for a, b in zip(actual, expected):
        assert torch.equal(a, b)
    if anchors == 7:
        # Nonfinite model data must remain detectable, without invalid reads.
        x[0].fill_(float("nan"))
        expected = admission.projection(x, bank, norm=norm, chunk_size=256)
        actual = encoder.projection(x, bank, norm=norm)
        for a, b in zip(actual, expected):
            torch.testing.assert_close(a, b, rtol=0, atol=0, equal_nan=True)
        x[0].zero_()
        bank[0, 0] = float("nan")
        expected = admission.projection(x, bank, norm=norm, chunk_size=256)
        actual = encoder.projection(x, bank, norm=norm)
        for a, b in zip(actual, expected):
            torch.testing.assert_close(a, b, rtol=0, atol=0, equal_nan=True)


@pytest.mark.parametrize("page", [32, 832])
def test_fused_source_gather_preserves_rotary_and_native_page_indirection(page):
    if not torch.cuda.is_available():
        pytest.skip("requires GPU")
    from vllm.agentic_kv.research.encoder import gather

    torch.manual_seed(19)
    native = torch.randn((5, 4, page, 512), device="cuda", dtype=torch.bfloat16)
    pages = torch.tensor([3, 1, 4], device="cuda")
    positions = torch.randperm(page * 3, device="cuda")[: page + 17]
    base = page * 2
    angle = torch.randn((page * 5, 32), device="cuda")
    cos, sin = angle.cos(), angle.sin()
    raw = native[pages[positions // page], 2, positions % page].float()
    k, v = raw.split(256, -1)
    a, b = k[:, :64].split(32, -1)
    c, d = cos[positions + base], sin[positions + base]
    expected = torch.cat((a * c + b * d, b * c - a * d, k[:, 64:]), -1)
    key, value = gather(native, pages, positions, 2, base, page, cos, sin)
    assert torch.equal(key, expected)
    assert torch.equal(value, v)
    assert key.stride() == expected.stride()
    assert value.stride() == v.stride()


@pytest.mark.parametrize("queries,sequence,layers", [(1, 72, 1), (3, 145, 2)])
def test_capacity_budget_matches_the_allocated_buffers(queries, sequence, layers):
    """Startup accounting must follow the actual scratch and metadata layout."""
    from vllm.agentic_kv.attention.forge import DecodeScratch
    from vllm.agentic_kv.memory import ForgeCapacity

    capacity = ForgeCapacity(queries, sequence, layers)
    scratch = DecodeScratch.allocate(queries, capacity.jobs, 1, torch.device("cpu"))
    buffers = [
        scratch.partial,
        scratch.ml,
        scratch.summary,
        scratch.scores,
        torch.empty(capacity.metadata_words, dtype=torch.int64),
        torch.empty((queries, 2), dtype=torch.int64),
    ]
    assert capacity.gpu_bytes == sum(t.numel() * t.element_size() for t in buffers)


def test_workspace_reserves_scores_only_when_collection_is_enabled():
    """Unsampled operation must not reserve a full context-sized score export."""
    plan = PagedDecodePlan(
        meta=torch.empty(8, 10, dtype=torch.int64),
        jobs=torch.empty(16, 16, dtype=torch.int32),
        owner_ptrs=torch.empty(8, 8, dtype=torch.int64),
        rotary=torch.empty(32, 68),
        lookup=torch.empty(512, 4),
        payloads=(torch.empty(1),),
        batch=2,
        max_seq_len=4097,
    )
    plain = DecodeWorkspace(plan, collect_statistics=False)
    sampled = DecodeWorkspace(plan, collect_statistics=True)
    assert plain.scores.shape == (8, 1, 8)
    assert sampled.scores.shape == (8, 4352, 8)
    assert sampled.tensor_bytes - plain.tensor_bytes == 8 * (4352 - 1) * 8 * 4
    with pytest.raises(ValueError, match="launch geometry"):
        PagedDecodePlan(
            plan.meta,
            plan.jobs,
            plan.owner_ptrs,
            plan.rotary,
            plan.lookup,
            plan.payloads,
            2,
            4097,
            tile=17,
        )


@pytest.mark.skipif(not torch.cuda.is_available(), reason="native backend imports")
def test_external_metadata_repeats_page_rows_for_compressed_prefill():
    from vllm.agentic_kv.attention.backend import ForgeMetadataBuilder

    builder = ForgeMetadataBuilder.__new__(ForgeMetadataBuilder)
    common = SimpleNamespace(
        causal=True,
        max_query_len=1,
        num_reqs=2,
        num_actual_tokens=2,
        block_table_tensor=torch.tensor([[4, 1, 2], [7, 6, 3]], dtype=torch.int32),
        slot_mapping=torch.zeros(2, dtype=torch.int64),
        seq_lens_cpu_upper_bound=torch.ones(2, dtype=torch.int32),
        external_prefix_lengths=np.array([16, 0]),
    )
    metadata = builder.build(0, common)
    assert metadata.block_table is common.block_table_tensor
    assert metadata.slot_mapping is common.slot_mapping
    assert metadata.external_prefix_lengths == (16, 0)
    common.max_query_len = 2
    common.num_actual_tokens = 3
    common.query_start_loc_cpu = torch.tensor([0, 2, 3])
    with pytest.raises(ValueError, match="query-length ordering"):
        builder.build(0, common)
    common.query_start_loc_cpu = torch.tensor([0, 1, 3])
    device = torch.device("cuda")
    common.query_start_loc = common.query_start_loc_cpu.to(device)
    common.block_table_tensor = common.block_table_tensor.to(device)
    common.external_prefix_lengths = np.array([0, 16])
    common.mm_req_doc_ranges = common.rswa_prefix_lens = None
    metadata = builder.build(0, common)
    assert metadata.num_forge_requests == 2
    assert metadata.num_forge_tokens == 3
    assert metadata.forge_query_lengths == (1, 2)
    assert metadata.block_table.tolist() == [[4, 1, 2], [7, 6, 3], [7, 6, 3]]
    with pytest.raises(NotImplementedError, match="cascade attention"):
        builder.build(16, common)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="GPU attention kernels")
@pytest.mark.parametrize(
    "dense_backend, block_size", [("TRITON_ATTN", 16), ("ROCM_AITER_UNIFIED_ATTN", 64)]
)
def test_forge_dense_prefill_and_decode_use_native_backend(
    dense_backend, block_size, monkeypatch
):
    from vllm.agentic_kv.attention.backend import ForgeMetadata, register_forge_backend
    from vllm.config import CacheConfig, CUDAGraphMode, set_current_vllm_config
    from vllm.forward_context import ForwardContext, override_forward_context
    from vllm.model_executor.layers.attention.attention import Attention
    from vllm.platforms import current_platform
    from vllm.utils.torch_utils import set_default_torch_dtype
    from vllm.v1.attention.backend import CommonAttentionMetadata
    from vllm.v1.attention.backends import registry

    if dense_backend == "ROCM_AITER_UNIFIED_ATTN":
        if not current_platform.is_rocm():
            pytest.skip("AITER Unified requires ROCm")
        pytest.importorskip("aiter.ops.triton.unified_attention")

    monkeypatch.setattr(registry, "_ATTN_OVERRIDES", {})
    native = registry.AttentionBackendEnum[dense_backend].get_class()
    register_forge_backend(registry.AttentionBackendEnum[dense_backend])
    backend = registry.AttentionBackendEnum.CUSTOM.get_class()
    assert backend.get_preferred_block_size(16) == native.get_preferred_block_size(16)

    device = torch.device("cuda")
    dtype = torch.bfloat16
    config = SimpleNamespace(
        cache_config=CacheConfig(block_size=block_size, cache_dtype="bfloat16"),
        compilation_config=SimpleNamespace(
            cudagraph_mode=CUDAGraphMode.NONE, static_forward_context={}
        ),
        model_config=SimpleNamespace(
            get_num_attention_heads=lambda _: 24,
            get_num_kv_heads=lambda _: 4,
            get_head_size=lambda: 256,
            rswa_window=None,
            is_mm_prefix_lm=False,
        ),
        parallel_config=None,
    )
    with set_current_vllm_config(config), set_default_torch_dtype(dtype):
        layer = Attention(
            24,
            256,
            0.0625,
            num_kv_heads=4,
            prefix="layer",
            cache_config=config.cache_config,
            attn_backend=backend,
        ).to(device)
    spec = layer.get_kv_cache_spec(config)
    builder = backend.get_builder_cls()(spec, ["layer"], config, device)
    stock_builder = native.get_builder_cls()(spec, ["layer"], config, device)
    assert isinstance(layer.impl, native.get_impl_cls())
    layer.kv_cache = torch.zeros((2, 4, block_size, 512), device=device, dtype=dtype)
    table = torch.tensor([[1]], device=device, dtype=torch.int32)

    def forward(position, values, prefix_lengths):
        n = len(values)
        start = torch.tensor([0, n], dtype=torch.int32)
        slots = torch.arange(
            block_size + position, block_size + position + n, device=device
        )
        common = CommonAttentionMetadata(
            query_start_loc=start.to(device),
            query_start_loc_cpu=start,
            seq_lens=torch.tensor([position + n], device=device, dtype=torch.int32),
            num_reqs=1,
            num_actual_tokens=n,
            max_query_len=n,
            max_seq_len=position + n,
            block_table_tensor=table,
            slot_mapping=slots,
            external_prefix_lengths=prefix_lengths,
        )
        metadata = builder.build(0, common)
        assert not isinstance(metadata, ForgeMetadata)
        stock_metadata = stock_builder.build(0, common)
        assert type(metadata) is type(stock_metadata)
        query = torch.zeros((n, 24, 256), device=device, dtype=dtype)
        key = torch.zeros((n, 4, 256), device=device, dtype=dtype)
        value = torch.tensor(values, device=device, dtype=dtype).view(n, 1, 1)
        value = value.expand_as(key).contiguous()
        with override_forward_context(
            ForwardContext({"layer": layer}, {"layer": metadata}, {"layer": slots})
        ):
            output = layer(query, key, value).view_as(query)
        stock = torch.empty_like(query)
        native.get_impl_cls().forward(
            layer.impl, layer, query, key, value, layer.kv_cache, stock_metadata, stock
        )
        torch.testing.assert_close(output, stock, rtol=0, atol=0)
        return output

    # Zero Q/K gives uniform causal attention over the values written so far.
    prefill = forward(0, [2, 4], None)
    decode = forward(2, [6], np.zeros(1, dtype=np.int64))
    expected = torch.tensor([2, 3], device=device, dtype=dtype).view(2, 1, 1)
    torch.testing.assert_close(prefill, expected.expand_as(prefill), rtol=0, atol=0)
    torch.testing.assert_close(decode, torch.full_like(decode, 4), rtol=0, atol=0)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="native backend imports")
def test_custom_backend_registration_and_unbound_reader_fail_closed(monkeypatch):
    from vllm.agentic_kv.attention.backend import (
        ForgeAttentionBackend,
        ForgeAttentionImpl,
        ForgeMetadata,
        register_forge_backend,
    )
    from vllm.v1.attention.backends import registry

    monkeypatch.setattr(registry, "_ATTN_OVERRIDES", {})
    register_forge_backend()
    assert registry.AttentionBackendEnum.CUSTOM.get_class() is ForgeAttentionBackend
    with pytest.raises(ValueError, match="ROCM_ATTN KV layout"):
        register_forge_backend(registry.AttentionBackendEnum.ROCM_ATTN)
    assert not ForgeAttentionBackend.supports_dtype(torch.float16)
    assert not ForgeAttentionBackend.supports_kv_cache_dtype("fp8")
    assert not ForgeAttentionBackend.supports_head_size(128)
    impl = ForgeAttentionImpl.__new__(ForgeAttentionImpl)
    with pytest.raises(RuntimeError, match="bind a validated"):
        impl.forward(
            None,
            None,
            None,
            None,
            None,
            ForgeMetadata(1, None, None, external_prefix_lengths=(16,)),
            None,
        )


@pytest.mark.parametrize("queries,parts", [(1, 1), (17, 8), (832, 128)])
def test_tiled_prefill_budget_matches_all_scratch_tensors(queries, parts):
    from vllm.agentic_kv.attention.prefill import PrefillScratch
    from vllm.agentic_kv.memory import prefill_gpu_bytes

    scratch = PrefillScratch.allocate(queries, parts, torch.device("cpu"))
    assert scratch.tensor_bytes == prefill_gpu_bytes(queries, parts)
