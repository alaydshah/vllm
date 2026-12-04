# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Scheduler-thread GPU placement of CPU-backed histories.

This owns resource reservations, never requests or scheduling queues. A CPU
entry stays alive while staging; native request/history leases guard eviction.
Worker acknowledgments certify that all relevant GPU events have drained.
"""

from collections.abc import Callable
from dataclasses import dataclass
from typing import TYPE_CHECKING, Literal

from vllm.agentic_kv.history import HistoryDescriptor

if TYPE_CHECKING:
    from vllm.agentic_kv.gdn import ResidentGDN
    from vllm.v1.core.kv_cache_utils import KVCacheBlock

PlacementStatus = Literal["ready", "pending", "declined"]
LeaseGuard = Callable[[str], bool]


@dataclass(frozen=True)
class StageTicket:
    descriptor: HistoryDescriptor
    operation_id: int
    reserved_bytes: int
    gdn_blocks: tuple[tuple[int, int], ...]


@dataclass(frozen=True)
class RetireTicket:
    descriptor: HistoryDescriptor
    operation_id: int


@dataclass
class _Placement:
    ticket: StageTicket
    blocks: dict[int, "KVCacheBlock"]
    phase: Literal["pending", "ready", "retiring"] = "pending"
    touched: int = 0


class CPUPlacement:
    def __init__(
        self,
        gdn: "ResidentGDN",
        capacity_bytes: int,
        max_entries: int,
        *,
        native_headroom: int = 0,
    ) -> None:
        if (
            min(capacity_bytes, max_entries) <= 0
            or native_headroom < 0
            or not gdn.groups
            or max_entries > gdn.published_capacity
            or gdn.max_pinned_blocks + native_headroom > gdn.pool.num_gpu_blocks - 1
        ):
            raise ValueError("CPU placement exceeds GPU or native checkpoint limits")
        self.gdn = gdn
        self.capacity_bytes = capacity_bytes
        self.max_entries = max_entries
        self.reserved_bytes = 0
        self._entries: dict[str, _Placement] = {}
        self._stages: list[StageTicket] = []
        self._retires: list[RetireTicket] = []
        self._clock = 0
        self._sequence = 0

    @property
    def pending_work(self) -> bool:
        return any(e.phase != "ready" for e in self._entries.values())

    @property
    def entry_count(self) -> int:
        return len(self._entries)

    def _entry(self, descriptor: HistoryDescriptor) -> _Placement | None:
        entry = self._entries.get(descriptor.entry_id)
        if entry is not None and entry.ticket.descriptor != descriptor:
            raise ValueError("CPU placement identity changed")
        return entry

    def lookup_ready(self, descriptor: HistoryDescriptor) -> StageTicket | None:
        entry = self._entry(descriptor)
        return entry.ticket if entry is not None and entry.phase == "ready" else None

    def contains(self, descriptor: HistoryDescriptor) -> bool:
        return self._entry(descriptor) is not None

    def ensure(
        self,
        descriptor: HistoryDescriptor,
        gpu_bytes: int,
        is_leased: LeaseGuard,
    ) -> PlacementStatus:
        if gpu_bytes <= 0:
            raise ValueError("CPU placement needs a positive GPU reservation")
        key = descriptor.key
        if (
            not descriptor.entry_id
            or not descriptor.bank_version
            or descriptor.block_size <= 0
            or key.prefix_tokens % descriptor.block_size
            or key.hash_block_size != self.gdn.pool.hash_block_size
            or key.prefix_tokens > self.gdn.max_tokens
            or key.prefix_tokens % self.gdn.alignment
        ):
            raise ValueError("CPU placement checkpoint geometry does not match")
        entry = self._entry(descriptor)
        if entry is not None:
            if gpu_bytes > entry.ticket.reserved_bytes:
                raise ValueError("CPU placement reservation grew during retry")
            self._clock += 1
            entry.touched = self._clock
            return "ready" if entry.phase == "ready" else "pending"
        if gpu_bytes > self.capacity_bytes:
            return "declined"

        def fits(*, after_retirement: bool) -> bool:
            retiring = (
                [e for e in self._entries.values() if e.phase == "retiring"]
                if after_retirement
                else []
            )
            released = sum(e.ticket.reserved_bytes for e in retiring)
            return (
                len(self._entries) - len(retiring) < self.max_entries
                and self.reserved_bytes - released + gpu_bytes <= self.capacity_bytes
                and self.gdn.pool.get_num_free_blocks()
                + len(retiring) * len(self.gdn.groups)
                >= len(self.gdn.groups)
            )

        if not fits(after_retirement=False):
            while not fits(after_retirement=True):
                victims = [
                    e
                    for e in self._entries.values()
                    if e.phase == "ready"
                    and not is_leased(e.ticket.descriptor.entry_id)
                ]
                if not victims:
                    return "declined"
                victim = min(victims, key=lambda e: e.touched)
                if not self.retire(victim.ticket.descriptor, is_leased):
                    return "declined"
            return "pending"

        blocks = self.gdn.pool.get_new_blocks(len(self.gdn.groups))
        owned = dict(zip(self.gdn.group_ids, blocks))
        self._sequence += 1
        ticket = StageTicket(
            descriptor,
            self._sequence,
            gpu_bytes,
            tuple((group, block.block_id) for group, block in owned.items()),
        )
        self._clock += 1
        self._entries[descriptor.entry_id] = _Placement(
            ticket, owned, touched=self._clock
        )
        self.reserved_bytes += gpu_bytes
        self._stages.append(ticket)
        return "pending"

    def retire(self, descriptor: HistoryDescriptor, is_leased: LeaseGuard) -> bool:
        """Queue disposal, or retain a pending/leased entry for a later retry."""
        entry = self._entry(descriptor)
        if entry is None:
            return True
        if entry.phase == "retiring":
            return True
        if entry.phase == "pending" or is_leased(descriptor.entry_id):
            return False
        entry.phase = "retiring"
        self._retires.append(RetireTicket(descriptor, entry.ticket.operation_id))
        return True

    def take_operations(
        self,
    ) -> tuple[tuple[StageTicket, ...], tuple[RetireTicket, ...]]:
        stages, retires = tuple(self._stages), tuple(self._retires)
        self._stages.clear()
        self._retires.clear()
        return stages, retires

    def acknowledge_stage(
        self, ticket: StageTicket, success: bool, actual_bytes: int = 0
    ) -> bool:
        """Acknowledge a drained stage; failed workers own no remaining GPU copy."""
        entry = self._entries.get(ticket.descriptor.entry_id)
        if entry is None or entry.ticket.operation_id != ticket.operation_id:
            return False
        if entry.ticket != ticket:
            raise ValueError("CPU placement stage acknowledgment changed its ticket")
        if entry.phase != "pending":
            return False
        if success:
            if not 0 < actual_bytes <= ticket.reserved_bytes:
                raise ValueError("staged GPU payload exceeds its reservation")
            self.gdn.adopt_restored(
                ticket.descriptor.entry_id, ticket.descriptor.key, entry.blocks
            )
            entry.phase = "ready"
        else:
            if actual_bytes:
                raise ValueError("failed stage still owns a GPU payload")
            self.gdn.pool.free_blocks(entry.blocks.values())
            self.reserved_bytes -= ticket.reserved_bytes
            del self._entries[ticket.descriptor.entry_id]
        return True

    def acknowledge_disposed(self, ticket: RetireTicket) -> bool:
        """Return credit only once the worker has drained and dropped this entry."""
        entry = self._entries.get(ticket.descriptor.entry_id)
        if entry is None or entry.ticket.operation_id != ticket.operation_id:
            return False
        if entry.ticket.descriptor != ticket.descriptor:
            raise ValueError("CPU placement disposal changed its descriptor")
        if entry.phase != "retiring":
            raise ValueError("CPU placement disposal was not requested")
        self.gdn.discard_history(ticket.descriptor.entry_id)
        self.reserved_bytes -= entry.ticket.reserved_bytes
        del self._entries[ticket.descriptor.entry_id]
        return True
