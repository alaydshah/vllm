# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

"""Startup-only GPU accounting for Forge and its bounded history store."""

from dataclasses import dataclass
from math import prod
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from vllm.config import VllmConfig

FORGE_HEADS = 4
FORGE_TILE = 72
CODEC_WORKSPACE_BYTES = 256 << 20
PREFILL_PARTIAL_BYTES = 120 << 20


def scratch_shapes(batch: int, jobs: int, score_stride: int):
    return (
        (jobs, 6, 256),
        (jobs, 6, 2),
        (batch * 24, 18),
        (batch * 4, score_stride, 8),
    )


def prefill_partial_rows(queries: int, parts: int) -> int:
    return min(queries * parts, PREFILL_PARTIAL_BYTES // (24 * (256 + 2) * 4))


def prefill_gpu_bytes(queries: int, parts: int) -> int:
    return (
        queries * 24 * 256 * 4
        + prefill_partial_rows(queries, parts) * 24 * (256 + 2) * 4
    )


@dataclass(frozen=True)
class ForgeCapacity:
    queries: int
    sequence: int
    layers: int

    @property
    def jobs(self) -> int:
        return (
            self.queries
            * FORGE_HEADS
            * ((self.sequence + FORGE_TILE - 1) // FORGE_TILE)
        )

    @property
    def metadata_words(self) -> int:
        return self.layers * (self.queries * FORGE_HEADS * 18 + self.jobs * 8)

    @property
    def gpu_bytes(self) -> int:
        scratch = sum(
            prod(shape) * itemsize
            for shape, itemsize in zip(
                scratch_shapes(self.queries, self.jobs, 1), (2, 4, 4, 4)
            )
        )
        return self.metadata_words * 8 + scratch + self.queries * 2 * 8


@dataclass(frozen=True)
class BankMemoryPlan:
    reserved_bytes: int
    capacity: ForgeCapacity
    tables_bytes: int
    history_bytes: int
    anchors: int
    prefill_queries: int = 0
    prefill_parts: int = 128
    observation_bytes: int = 0

    @property
    def workspace_bytes(self) -> int:
        return (
            self.capacity.gpu_bytes
            + self.tables_bytes
            + CODEC_WORKSPACE_BYTES
            + prefill_gpu_bytes(self.prefill_queries, self.prefill_parts)
            + self.observation_bytes
        )

    def validate_layout(self, layers: int, page: int) -> None:
        if (
            layers != self.capacity.layers
            or page * (4 * 256 * 128 + 4 * self.anchors * 16) + self.anchors * 8192
            > CODEC_WORKSPACE_BYTES
        ):
            raise ValueError("native layer/page geometry exceeds the bank memory plan")


def bank_memory_plan(config: "VllmConfig") -> BankMemoryPlan | None:
    transfer = config.kv_transfer_config
    if transfer is None:
        return None
    extra = transfer.kv_connector_extra_config
    reserved = extra.get("bank_memory_bytes")
    if extra.get("experimental_startup") is not True:
        if reserved is not None:
            raise ValueError("bank_memory_bytes requires experimental_startup")
        return None
    if type(reserved) is not int or reserved <= 0:
        raise ValueError("Agentic KV startup requires positive bank_memory_bytes")
    model = config.model_config
    assert model is not None
    scheduler = config.scheduler_config
    queries = extra.get("resident_prefill_max_queries", 1)
    anchors = extra.get("resident_bank_max_anchors", 8)
    if type(queries) is not int or queries <= 0:
        raise ValueError("resident_prefill_max_queries must be a positive integer")
    if type(anchors) is not int or not 1 <= anchors <= 65536:
        raise ValueError("resident_bank_max_anchors must be in [1, 65536]")
    if (
        config.cache_config.kv_cache_memory_bytes is not None
        and reserved >= config.cache_config.kv_cache_memory_bytes
    ):
        raise ValueError("bank_memory_bytes must leave a positive native KV budget")
    max_queries = min(
        scheduler.max_num_seqs * queries, scheduler.max_num_batched_tokens
    )
    tiled = extra.get("resident_tiled_prefill", True)
    parts = extra.get("resident_prefill_parts", 128)
    if type(tiled) is not bool or type(parts) is not int or not 1 <= parts <= 128:
        raise ValueError("invalid tiled prefill configuration")
    capacity = ForgeCapacity(
        min(scheduler.max_num_seqs, max_queries) if tiled else max_queries,
        model.max_model_len,
        model.get_num_layers_by_block_type(config.parallel_config, "attention"),
    )
    if min(capacity.queries, capacity.sequence, capacity.layers) <= 0:
        raise ValueError("invalid bank attention capacity")
    # Rotary/inverse tables, decode lookup and the independently allocated bank.
    tables = model.max_model_len * 1024 + (1 << 20) + capacity.layers * 8192 * anchors
    prefill_queries = max_queries if tiled else 0
    observation_bytes = 0
    if extra.get("resident_save_codec") == "research":
        from vllm.agentic_kv.research.encoder import BACKENDS

        if extra.get("research_encoder_backend", "reference") not in BACKENDS:
            raise ValueError("unsupported research encoder backend")
        if (
            extra.get("research_statistics_producer", "captured_query_replay")
            != "captured_query_replay"
        ):
            raise ValueError("unsupported research statistics producer")
        slots = extra.get("research_observation_slots", scheduler.max_num_seqs + 2)
        samples = extra.get("research_decode_samples", 512)
        if (
            type(slots) is not int
            or slots < scheduler.max_num_seqs + 1
            or type(samples) is not int
            or samples <= 0
        ):
            raise ValueError("invalid bounded research observation capacity")
        target = extra.get("research_target_ratio", 10)
        if type(target) is not int or target <= 1:
            raise ValueError("research_target_ratio must be an integer > 1")
        observation_bytes = (
            slots * capacity.layers * (32 + samples) * 24 * (256 * 2 + 4)
        )
    available = (
        reserved
        - capacity.gpu_bytes
        - tables
        - CODEC_WORKSPACE_BYTES
        - prefill_gpu_bytes(prefill_queries, parts)
        - observation_bytes
    )
    history = extra.get("history_capacity_bytes", available)
    if type(history) is not int or not 0 < history <= available:
        raise ValueError(
            f"bank_memory_bytes={reserved} leaves {available} history bytes after "
            "attention workspace, tables and encoder reserve"
        )
    return BankMemoryPlan(
        reserved,
        capacity,
        tables,
        history,
        anchors,
        prefill_queries,
        parts,
        observation_bytes,
    )
