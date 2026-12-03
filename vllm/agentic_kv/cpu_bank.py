# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Stable anchor slots over the CPU cache's reference-counted payloads.

The inventory holds weak identities, not ownership. Published pages, producers
and transfer/reader leases keep anchors alive. Admission pauses at capacity and
resumes after their final references disappear; live slots are never rewritten.
"""

from threading import RLock

from vllm.agentic_kv.cpu_cache import (
    CPUPageCache,
    PayloadLease,
    Reservation,
    ResourceID,
)


class AnchorAdmission:
    def __init__(self, bank: "CPUAnchorBank", slot: int, reservation: Reservation):
        self.bank = bank
        self.slot = slot
        self.reservation = reservation
        self.closed = False

    def commit(self, data: bytes) -> PayloadLease:
        """Publish exactly one anchor's bytes and return producer ownership."""
        with self.bank._lock:
            if self.closed or self.bank._pending.get(self.slot) is not self:
                raise ValueError("stale or foreign anchor admission")
            if len(data) != self.bank.anchor_bytes:
                raise ValueError("wrong anchor payload size")
            lease = self.bank.cache.put_anchor(self.reservation, data)
            self.bank._slots[self.slot] = lease.resource
            self.close()
            return lease

    def close(self) -> None:
        with self.bank._lock:
            if not self.closed:
                if self.bank._pending.get(self.slot) is not self:
                    raise ValueError("foreign anchor admission")
                del self.bank._pending[self.slot]
                self.reservation.close()
                self.closed = True


class CPUAnchorBank:
    def __init__(self, cache: CPUPageCache, capacity: int, anchor_bytes: int) -> None:
        if not 0 < capacity <= 65536 or anchor_bytes <= 0:
            raise ValueError("invalid CPU anchor geometry")
        self.cache = cache
        self.capacity = capacity
        self.anchor_bytes = anchor_bytes
        self._lock = RLock()
        self._slots: dict[int, ResourceID] = {}
        self._pending: dict[int, AnchorAdmission] = {}

    def reserve(self) -> AnchorAdmission | None:
        """Reserve a free slot before encoding; a full bank does not force GC."""
        with self._lock:
            self._slots = {
                slot: identity
                for slot, identity in self._slots.items()
                if self.cache.contains(identity)
            }
            slot = next(
                (
                    i
                    for i in range(self.capacity)
                    if i not in self._slots and i not in self._pending
                ),
                None,
            )
            if slot is None:
                return None
            reservation = self.cache.reserve(self.anchor_bytes)
            if reservation is None:
                return None
            admission = AnchorAdmission(self, slot, reservation)
            self._pending[slot] = admission
            return admission

    def snapshot(self) -> dict[int, PayloadLease]:
        """Pin available anchors through encoding, transfers and GPU readers.

        An anchor reclaimed before its pin is omitted. The caller releases every
        returned lease only after the corresponding consumers have drained.
        """
        with self._lock:
            pinned = {}
            for slot, identity in tuple(self._slots.items()):
                try:
                    pinned[slot] = self.cache.retain(identity)
                except ValueError:
                    del self._slots[slot]
            return pinned
