# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

"""Explicit worker startup for native paged Forge serving on ROCm."""

from typing import TYPE_CHECKING

import torch

from vllm.logger import init_logger

if TYPE_CHECKING:
    from vllm.agentic_kv.connector import AgenticKVConnector
    from vllm.config import VllmConfig

logger = init_logger(__name__)


def prepare_backend(config: "VllmConfig") -> None:
    from vllm.agentic_kv.attention.backend import register_forge_backend
    from vllm.agentic_kv.memory import bank_memory_plan
    from vllm.platforms import current_platform
    from vllm.v1.attention.backends.registry import AttentionBackendEnum

    model = config.model_config
    assert model is not None
    if (
        not current_platform.is_rocm()
        or not config.use_v2_model_runner
        or config.attention_config.backend != AttentionBackendEnum.CUSTOM
        or model.dtype != torch.bfloat16
        or not model.enforce_eager
        or not config.cache_config.enable_prefix_caching
        or model.get_head_size() != 256
        or model.get_num_attention_heads(config.parallel_config) != 24
        or model.get_num_kv_heads(config.parallel_config) != 4
        or model.multimodal_config is not None
        and not model.multimodal_config.language_model_only
    ):
        raise ValueError(
            "Agentic KV startup requires ROCm, v2 eager, CUSTOM attention, native "
            "prefix caching and text-only BF16 attention with 24 Q / 4 KV heads of 256"
        )
    bank_memory_plan(config)
    register_forge_backend(AttentionBackendEnum.ROCM_AITER_UNIFIED_ATTN)


def install_worker(
    connector: "AgenticKVConnector", caches: dict[str, torch.Tensor]
) -> None:
    from vllm.agentic_kv.append_only_bank import MAX_ANCHORS, AppendOnlyBank
    from vllm.agentic_kv.attention.forge import load_paged_forge
    from vllm.agentic_kv.attention.plans import ForgeBatchPlanner
    from vllm.agentic_kv.residual_codec import (
        ResidualCodec,
        build_decode_lookup,
        residual_candidate_bytes,
    )
    from vllm.agentic_kv.worker import ResidentDecode
    from vllm.model_executor.layers.rotary_embedding import get_rope

    config = connector._vllm_config
    model = config.model_config
    assert model is not None
    scheduler = config.scheduler_config
    extra = connector._kv_transfer_config.kv_connector_extra_config
    layer_names = tuple(caches)
    page = caches[layer_names[0]].shape[-2]
    from vllm.agentic_kv.memory import bank_memory_plan

    memory = bank_memory_plan(config)
    assert memory is not None
    memory.validate_layout(len(layer_names), page)
    logger.info(
        "Agentic KV reservation: total=%d workspace=%d history=%d bytes",
        memory.reserved_bytes,
        memory.workspace_bytes,
        memory.history_bytes,
    )
    device = caches[layer_names[0]].device
    codec_name = extra.get("resident_save_codec", "residual_only")
    paged_history = extra.get("resident_compressed_pages", False)
    if type(paged_history) is not bool or (paged_history and codec_name != "research"):
        raise ValueError("resident_compressed_pages requires the research codec")
    if codec_name in ("append_only", "research"):
        bank_capacity = extra.get("resident_bank_max_anchors", 8)
        if type(bank_capacity) is not int or not 1 <= bank_capacity <= MAX_ANCHORS:
            raise ValueError("resident_bank_max_anchors must be in [1, 65536]")
    elif codec_name == "residual_only":
        bank_capacity = 1
    else:
        raise ValueError(
            "resident_save_codec must be residual_only, append_only or research"
        )
    if (
        residual_candidate_bytes(len(layer_names), page, bank_capacity)
        > extra["resident_save_candidate_bytes"]
    ):
        raise ValueError(
            "Agentic KV save reservation must fit at least one page and bank"
        )
    max_seq_len = model.max_model_len
    text = model.hf_text_config
    rope = get_rope(
        model.get_head_size(),
        text.max_position_embeddings,
        rope_parameters=text.rope_parameters,
        dtype=model.dtype,
    )
    if (
        not rope.is_neox_style
        or rope.rotary_dim != 64
        or len(rope.cos_sin_cache) < max_seq_len
    ):
        raise ValueError("Agentic KV startup requires 64-dim NeoX text RoPE")
    cos, sin = (
        rope.cos_sin_cache[:max_seq_len]
        .to(device=device, dtype=torch.float32)
        .chunk(2, -1)
    )
    ranks = [(rank >> 3) | ((rank & 7) << 2) for rank in range(16)]
    rotary = torch.zeros((max_seq_len, 68), device=device, dtype=torch.float32)
    rotary[:, 0:64:4] = cos[:, ranks]
    rotary[:, 1:64:4] = cos[:, [rank + 2 for rank in ranks]]
    rotary[:, 2:64:4] = sin[:, ranks]
    rotary[:, 3:64:4] = sin[:, [rank + 2 for rank in ranks]]
    rotary[:, 64:66] = 1
    rotary *= 0.0625 * 1.4426950408889634

    max_queries = min(
        scheduler.max_num_seqs * extra.get("resident_prefill_max_queries", 1),
        scheduler.max_num_batched_tokens,
    )
    from vllm.agentic_kv.attention.prefill import load_tiled_prefill

    planner = ForgeBatchPlanner(
        load_paged_forge(),
        layer_names,
        rotary,
        build_decode_lookup(device),
        max_batch=max_queries,
        max_seq_len=max_seq_len,
        copy_slots=config.max_concurrent_batches,
        tiled_kernel=load_tiled_prefill() if memory.prefill_queries else None,
        max_decode_batch=memory.capacity.queries,
        prefill_parts=memory.prefill_parts,
    )
    connector.install_resident_decode(
        ResidentDecode(
            connector.namespace,
            planner,
            capacity_bytes=connector._cpu_gpu_capacity
            if connector._cpu_mode
            else connector.history_store.capacity_bytes,
            max_entries=connector._cpu_gpu_entries
            if connector._cpu_mode
            else connector.history_store.storage_max_entries,
        )
    )
    bank: AppendOnlyBank | None
    if connector._cpu_mode:
        from vllm.agentic_kv.cpu_checkpoint_storage import (
            CHECKPOINT_STORAGE_WORKSPACE_BYTES,
            CPUCheckpointStorage,
        )
        from vllm.agentic_kv.cpu_codec_bank import CPUCodecBank
        from vllm.agentic_kv.cpu_storage import CPUHistoryStorage

        storage = CPUHistoryStorage(
            layer_names,
            page,
            connector._cpu_bytes - CHECKPOINT_STORAGE_WORKSPACE_BYTES,
            connector.history_store.max_entries,
            bank_capacity,
            device,
            connector._cpu_gdn_caches,
        )
        storage.checkpoint_store = CPUCheckpointStorage(
            storage.cache, storage._gdn_sources, device
        )
        storage.gpu_output_budget = connector._save_bytes
        bank = CPUCodecBank(
            layer_names,
            bank_capacity,
            device,
            storage.anchor_bank,
            restore_anchors=storage.restore_anchors,
            serialize_anchors=storage.serialize_anchors,
        )
        storage.bind_bank(bank)
        connector._cpu_storage = storage
    else:
        bank = (
            AppendOnlyBank(layer_names, bank_capacity, device)
            if codec_name in ("append_only", "research")
            else None
        )
    codec: ResidualCodec
    if codec_name == "research":
        from vllm.agentic_kv.research.codec import ResearchCodec
        from vllm.agentic_kv.research.observations import QueryObservations

        observations = QueryObservations(
            layer_names,
            extra.get("research_observation_slots", scheduler.max_num_seqs + 2),
            extra.get("research_decode_samples", 512),
            device,
        )
        connector._research_observations = observations
        logger.info(
            "Research statistics active: captured_query_replay, "
            "slots=%d decode_samples=%d; no originals archive",
            observations.q.shape[0],
            observations.decode_samples,
        )
        codec = ResearchCodec(
            layer_names,
            cos,
            sin,
            page,
            bank=bank,
            observations=observations,
            target=extra.get("research_target_ratio", 10),
            encoder_backend=extra.get("research_encoder_backend", "reference"),
            paged_history=paged_history,
        )
    else:
        codec = ResidualCodec(layer_names, cos, sin, page, bank=bank)
    connector.install_async_save(codec)
    logger.info(
        "Agentic KV startup installed Forge for %d layers "
        "(page=%d, queries=%d, codec=%s)",
        len(layer_names),
        page,
        max_queries,
        codec_name,
    )
