# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

"""Retain native GDN checkpoints while their paired attention saves are pending."""

from dataclasses import dataclass
from typing import TYPE_CHECKING

from vllm.v1.core.kv_cache_utils import BlockHash, make_block_hash_with_group_id

if TYPE_CHECKING:
    from vllm.v1.core.block_pool import BlockPool
    from vllm.v1.core.kv_cache_utils import KVCacheBlock


@dataclass(frozen=True)
class GDNCheckpoint:
    tokens: int
    blocks: dict[int, "KVCacheBlock"]

    def matches(self, prefix_hash: bytes) -> bool:
        return all(
            block.block_hash_num_tokens == self.tokens
            and block.block_hash
            == make_block_hash_with_group_id(BlockHash(prefix_hash), group)
            for group, block in self.blocks.items()
        )


class ResidentGDN:
    """Capture native boundary offers and resolve published ones by cache identity."""

    def __init__(
        self,
        pool: "BlockPool",
        groups: tuple[int, ...],
        capacity: int,
        alignment: int,
        max_tokens: int,
    ) -> None:
        if capacity * len(groups) >= pool.num_gpu_blocks - 1:
            raise ValueError("GDN checkpoint capacity exhausts the native KV pool")
        self.pool = pool
        self.group_ids = list(groups)
        self.groups = frozenset(groups)
        self.capacity = capacity
        self.alignment = alignment
        self.max_tokens = max_tokens
        self.captured: dict[str, GDNCheckpoint] = {}

    def capture(self, request_id: str, offers: list[tuple[int, int, int]]) -> None:
        previous = self.captured.get(request_id)
        if previous is None and len(self.captured) >= self.capacity:
            return
        candidates: dict[int, dict[int, KVCacheBlock]] = {}
        for group, block_id, tokens in offers:
            if (
                group in self.groups
                and 0 < tokens <= self.max_tokens
                and tokens % self.alignment == 0
                and (previous is None or tokens > previous.tokens)
            ):
                block = self.pool.blocks[block_id]
                if (
                    not block.is_null
                    and block.ref_cnt > 0
                    and block.block_hash_num_tokens == tokens
                ):
                    candidates.setdefault(tokens, {})[group] = block
        for tokens in sorted(candidates, reverse=True):
            blocks = candidates[tokens]
            if blocks.keys() == self.groups:
                self.pool.touch(list(blocks.values()))
                self.discard(request_id)
                self.captured[request_id] = GDNCheckpoint(tokens, blocks)
                return

    def discard(self, request_id: str) -> None:
        if (checkpoint := self.captured.pop(request_id, None)) is not None:
            self.pool.free_blocks(checkpoint.blocks.values())

    def lookup(self, tokens: int, prefix_hash: bytes) -> GDNCheckpoint | None:
        blocks = self.pool.get_cached_block(BlockHash(prefix_hash), self.group_ids)
        if blocks is None:
            return None
        checkpoint = GDNCheckpoint(tokens, dict(zip(self.group_ids, blocks)))
        return checkpoint if checkpoint.matches(prefix_hash) else None

    def close(self) -> None:
        for request_id in tuple(self.captured):
            self.discard(request_id)
