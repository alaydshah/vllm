# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

"""Native block references paired with immutable saved-history generations."""

from collections.abc import Mapping
from dataclasses import dataclass
from typing import TYPE_CHECKING

from vllm.agentic_kv.history import HistoryKey
from vllm.v1.core.kv_cache_utils import BlockHash, make_block_hash_with_group_id

if TYPE_CHECKING:
    from vllm.v1.core.block_pool import BlockPool
    from vllm.v1.core.kv_cache_utils import KVCacheBlock


@dataclass(frozen=True)
class GDNCheckpoint:
    tokens: int
    blocks: dict[int, "KVCacheBlock"]
    approximate: bool = False

    def matches(self, prefix_hash: bytes) -> bool:
        if self.approximate:
            return all(
                block.ref_cnt > 0 and block.block_hash is None
                for block in self.blocks.values()
            )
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
        *,
        published_capacity: int | None = None,
        native_headroom: int = 0,
    ) -> None:
        published_capacity = (
            capacity if published_capacity is None else published_capacity
        )
        self.max_pinned_blocks = (capacity + published_capacity) * len(groups)
        if self.max_pinned_blocks + native_headroom > pool.num_gpu_blocks - 1:
            raise ValueError(
                "GDN retention and replacement overlap leave insufficient native "
                f"headroom: {self.max_pinned_blocks} pinned + {native_headroom} "
                f"serving blocks > {pool.num_gpu_blocks - 1} usable"
            )
        self.pool = pool
        self.group_ids = list(groups)
        self.groups = frozenset(groups)
        self.capacity = capacity
        self.published_capacity = published_capacity
        self.alignment = alignment
        self.max_tokens = max_tokens
        self.captured: dict[str, GDNCheckpoint] = {}
        self.published: dict[str, tuple[HistoryKey, GDNCheckpoint]] = {}

    def capture(
        self,
        request_id: str,
        offers: list[tuple[int, int, int]],
        *,
        approximate: bool = False,
    ) -> None:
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
                    and (
                        block.block_hash is None
                        if approximate
                        else block.block_hash_num_tokens == tokens
                    )
                ):
                    candidates.setdefault(tokens, {})[group] = block
        for tokens in sorted(candidates, reverse=True):
            blocks = candidates[tokens]
            if blocks.keys() == self.groups:
                self.pool.touch(list(blocks.values()))
                self.discard(request_id)
                self.captured[request_id] = GDNCheckpoint(tokens, blocks, approximate)
                return

    def validate_publication(
        self, request_id: str, entry_id: str, key: HistoryKey
    ) -> None:
        checkpoint = self.captured[request_id]
        if (
            entry_id in self.published
            or len(self.published) >= self.published_capacity
            or checkpoint.tokens != key.prefix_tokens
            or not checkpoint.matches(key.prefix_hash)
        ):
            raise ValueError("GDN checkpoint does not match saved history")

    def publish(self, request_id: str, entry_id: str, key: HistoryKey) -> None:
        self.validate_publication(request_id, entry_id, key)
        self.published[entry_id] = (key, self.captured.pop(request_id))

    def adopt_restored(
        self,
        entry_id: str,
        key: HistoryKey,
        blocks: Mapping[int, "KVCacheBlock"],
    ) -> None:
        """Take the caller's private block holds after GPU restore completion.

        The connector establishes payload/checkpoint coherence and GPU readiness
        before calling. Success transfers one existing hold per group, without
        touching the pool. Rejection leaves every hold with the caller. Restored
        state is never advertised through the exact native prefix cache.
        """
        if (
            not entry_id
            or entry_id in self.published
            or len(self.published) >= self.published_capacity
            or not self.groups
            or blocks.keys() != self.groups
            or key.hash_block_size != self.pool.hash_block_size
            or not 0 < key.prefix_tokens <= self.max_tokens
            or key.prefix_tokens % self.alignment
            or len({block.block_id for block in blocks.values()}) != len(blocks)
            or any(
                not 0 <= block.block_id < len(self.pool.blocks)
                or self.pool.blocks[block.block_id] is not block
                or not self.pool.is_block_writable(block)
                for block in blocks.values()
            )
        ):
            raise ValueError("restored GDN requires coherent private block ownership")
        self.published[entry_id] = (
            key,
            GDNCheckpoint(key.prefix_tokens, dict(blocks), approximate=True),
        )

    def discard_history(self, entry_id: str) -> None:
        if (entry := self.published.pop(entry_id, None)) is not None:
            self.pool.free_blocks(entry[1].blocks.values())

    def discard(self, request_id: str) -> None:
        if (checkpoint := self.captured.pop(request_id, None)) is not None:
            self.pool.free_blocks(checkpoint.blocks.values())

    def lookup(
        self, tokens: int, prefix_hash: bytes, *, entry_id: str | None = None
    ) -> GDNCheckpoint | None:
        if entry_id is not None:
            entry = self.published.get(entry_id)
            if entry is None:
                return None
            key, checkpoint = entry
            return (
                checkpoint
                if key.prefix_tokens == tokens
                and key.prefix_hash == prefix_hash
                and checkpoint.matches(prefix_hash)
                else None
            )
        for key, checkpoint in reversed(self.published.values()):
            if key.prefix_tokens == tokens and key.prefix_hash == prefix_hash:
                return checkpoint if checkpoint.matches(prefix_hash) else None
        blocks = self.pool.get_cached_block(BlockHash(prefix_hash), self.group_ids)
        if blocks is None:
            return None
        checkpoint = GDNCheckpoint(tokens, dict(zip(self.group_ids, blocks)))
        return checkpoint if checkpoint.matches(prefix_hash) else None

    def close(self) -> None:
        for request_id in tuple(self.captured):
            self.discard(request_id)
        for entry_id in tuple(self.published):
            self.discard_history(entry_id)
