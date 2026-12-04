# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Bounded source holds for copying materialized native GDN checkpoints.

Scheduler-thread resource bookkeeping only. A ticket pins its source until the
worker acknowledges D2H completion; it neither queues nor schedules requests.
Hash/provenance binding to compressed pages belongs to save publication.
"""

from dataclasses import dataclass
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from vllm.agentic_kv.gdn import GDNCheckpoint, ResidentGDN
    from vllm.v1.core.kv_cache_utils import KVCacheBlock


@dataclass(frozen=True)
class CopyTicket:
    request_id: str
    tokens: int
    operation_id: int
    gdn_blocks: tuple[tuple[int, int], ...]
    approximate: bool = False


@dataclass
class _Copy:
    ticket: CopyTicket
    blocks: tuple["KVCacheBlock", ...]


class CPUCheckpointCopies:
    def __init__(
        self, gdn: "ResidentGDN", max_pending: int, *, native_headroom: int = 0
    ) -> None:
        if (
            max_pending <= 0
            or native_headroom < 0
            or not gdn.groups
            or gdn.max_pinned_blocks + max_pending * len(gdn.groups) + native_headroom
            > gdn.pool.num_gpu_blocks - 1
        ):
            raise ValueError("CPU checkpoint copies exceed native checkpoint headroom")
        self.gdn = gdn
        self.max_pending = max_pending
        self._pending: dict[tuple[str, int], _Copy] = {}
        self._operations: list[CopyTicket] = []
        self._sequence = 0

    @property
    def pending_work(self) -> bool:
        return bool(self._pending)

    @property
    def pending_count(self) -> int:
        return len(self._pending)

    def capture(self, request_id: str, checkpoint: "GDNCheckpoint") -> bool:
        """Pin one native boundary, or skip a duplicate/full copy pool immediately."""
        blocks = dict(checkpoint.blocks)
        if (
            not request_id
            or blocks.keys() != self.gdn.groups
            or not 0 < checkpoint.tokens <= self.gdn.max_tokens
            or checkpoint.tokens % self.gdn.alignment
            or len({b.block_id for b in blocks.values()}) != len(blocks)
            or any(
                not 0 <= b.block_id < len(self.gdn.pool.blocks)
                or self.gdn.pool.blocks[b.block_id] is not b
                or b.is_null
                or b.ref_cnt <= 0
                or (
                    b.block_hash is not None
                    if checkpoint.approximate
                    else b.block_hash is None
                    or b.block_hash_num_tokens != checkpoint.tokens
                )
                for b in blocks.values()
            )
        ):
            raise ValueError("CPU checkpoint copy does not own a materialized boundary")
        ids = tuple((group, blocks[group].block_id) for group in self.gdn.group_ids)
        key = (request_id, checkpoint.tokens)
        previous = self._pending.get(key)
        if previous is not None:
            if (
                previous.ticket.gdn_blocks != ids
                or previous.ticket.approximate != checkpoint.approximate
            ):
                raise ValueError("CPU checkpoint copy source changed while pending")
            return False
        if len(self._pending) >= self.max_pending:
            return False
        held = tuple(blocks[group] for group in self.gdn.group_ids)
        self.gdn.pool.touch(held)
        self._sequence += 1
        ticket = CopyTicket(
            request_id, checkpoint.tokens, self._sequence, ids, checkpoint.approximate
        )
        self._pending[key] = _Copy(ticket, held)
        self._operations.append(ticket)
        return True

    def take_operations(self) -> tuple[CopyTicket, ...]:
        operations = tuple(self._operations)
        self._operations.clear()
        return operations

    def acknowledge(self, ticket: CopyTicket) -> bool:
        """Release only this copy hold after all D2H source reads have drained."""
        key = (ticket.request_id, ticket.tokens)
        pending = self._pending.get(key)
        if pending is None or pending.ticket.operation_id != ticket.operation_id:
            return False
        if pending.ticket != ticket:
            raise ValueError("CPU checkpoint acknowledgment changed its ticket")
        self.gdn.pool.free_blocks(pending.blocks)
        del self._pending[key]
        return True
