# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Bounded immutable CPU payloads; prefix LFU and dependency-based reclamation.

The cache owns data, not request scheduling. A caller retains one lease through
CPU reads, GPU transfer and GPU readers, releasing it only after their fences.
Payload bytes (including unpublished producers) are reserved before allocation;
Python metadata is separately bounded by resource/prefix counts.
"""

from dataclasses import dataclass
from threading import RLock
from typing import Literal
from uuid import uuid4

from vllm.agentic_kv.history import HistoryKey

Kind = Literal["anchor", "page", "gdn", "prefix"]


@dataclass(frozen=True)
class ResourceID:
    cache: str
    sequence: int


@dataclass(frozen=True)
class Payload:
    kind: Kind
    data: bytes
    dependencies: tuple[ResourceID, ...]
    key: HistoryKey | None = None
    source: str = ""


@dataclass
class _Resource:
    payload: Payload
    references: int = 1


@dataclass
class _Prefix:
    resource: ResourceID
    uses: int
    touched: int


class Reservation:
    def __init__(self, cache: "CPUPageCache", size: int):
        self.cache = cache
        self.remaining = size
        self.closed = False

    def close(self) -> None:
        with self.cache._lock:
            if not self.closed:
                if self not in self.cache._reservations:
                    raise ValueError("foreign CPU reservation")
                self.cache._reservations.remove(self)
                self.cache.reserved_bytes -= self.remaining
                self.remaining = 0
                self.closed = True


class PayloadLease:
    def __init__(self, cache: "CPUPageCache", resource: ResourceID):
        self.cache = cache
        self.resource = resource
        self.released = False
        self.used = False

    def snapshot(self) -> dict[ResourceID, Payload]:
        """Read immutable data; keep this lease until every consumer drains."""
        with self.cache._lock:
            self.cache._validate_lease(self)
            result = {}
            pending = [self.resource]
            while pending:
                identity = pending.pop()
                if identity not in result:
                    payload = self.cache._resources[identity].payload
                    result[identity] = payload
                    pending.extend(payload.dependencies)
            return result

    def clone(self) -> "PayloadLease":
        with self.cache._lock:
            self.cache._validate_lease(self)
            self.cache._resources[self.resource].references += 1
            return self.cache._lease(self.resource)

    def release(self) -> None:
        with self.cache._lock:
            if not self.released:
                self.cache._validate_lease(self)
                self.cache._leases.remove(self)
                self.released = True
                self.cache._release(self.resource)


class CPUPageCache:
    def __init__(
        self, capacity_bytes: int, max_prefixes: int, max_resources: int, page: int
    ) -> None:
        if min(capacity_bytes, max_prefixes, max_resources, page) <= 0:
            raise ValueError("CPU cache limits must be positive")
        self.capacity_bytes = capacity_bytes
        self.max_prefixes = max_prefixes
        self.max_resources = max_resources
        self.page = page
        self.resident_bytes = 0
        self.reserved_bytes = 0
        self._identity = uuid4().hex
        self._sequence = 0
        self._clock = 0
        self._lock = RLock()
        self._resources: dict[ResourceID, _Resource] = {}
        self._prefixes: dict[HistoryKey, _Prefix] = {}
        self._leases: set[PayloadLease] = set()
        self._reservations: set[Reservation] = set()

    def reserve(self, size: int) -> Reservation | None:
        """Evict unused LFU entries, or decline without blocking any reader."""
        if size < 0:
            raise ValueError("negative CPU reservation")
        with self._lock:
            if size > self.capacity_bytes:
                return None
            while (
                size > self.capacity_bytes - self.resident_bytes - self.reserved_bytes
            ):
                if not self._evict_one():
                    return None
            self.reserved_bytes += size
            reservation = Reservation(self, size)
            self._reservations.add(reservation)
            return reservation

    def _lease(self, identity: ResourceID) -> PayloadLease:
        lease = PayloadLease(self, identity)
        self._leases.add(lease)
        return lease

    def _validate_lease(self, lease: PayloadLease) -> None:
        if (
            lease not in self._leases
            or lease.released
            or lease.resource not in self._resources
        ):
            raise ValueError("stale or foreign CPU payload lease")

    def _put(
        self,
        reservation: Reservation,
        payload: Payload,
        leases: tuple[PayloadLease, ...],
    ) -> PayloadLease:
        if (
            reservation.cache is not self
            or reservation not in self._reservations
            or reservation.closed
            or type(payload.data) is not bytes
            or len(payload.data) > reservation.remaining
        ):
            raise ValueError("payload lacks a valid CPU reservation")
        for lease in leases:
            self._validate_lease(lease)
        if len(self._resources) >= self.max_resources:
            raise ValueError("CPU resource metadata capacity exhausted")
        self._sequence += 1
        identity = ResourceID(self._identity, self._sequence)
        for dependency in payload.dependencies:
            self._resources[dependency].references += 1
        self._resources[identity] = _Resource(payload)
        count = len(payload.data)
        reservation.remaining -= count
        self.reserved_bytes -= count
        self.resident_bytes += count
        return self._lease(identity)

    def put_anchor(self, reservation: Reservation, data: bytes) -> PayloadLease:
        with self._lock:
            return self._put(reservation, Payload("anchor", data, ()), ())

    def _validate_key(self, key: HistoryKey) -> None:
        if key.prefix_tokens % self.page or self.page % key.hash_block_size:
            raise ValueError("CPU prefix requires complete native pages")

    def put_page(
        self,
        reservation: Reservation,
        key: HistoryKey,
        data: bytes,
        anchors: tuple[PayloadLease, ...],
        *,
        source: str,
        parent: PayloadLease | None = None,
    ) -> PayloadLease:
        with self._lock:
            self._validate_key(key)
            leases = anchors + ((parent,) if parent is not None else ())
            for lease in leases:
                self._validate_lease(lease)
            if not source or any(
                self._resources[a.resource].payload.kind != "anchor" for a in anchors
            ):
                raise ValueError("page requires anchors and source provenance")
            if parent is None:
                if key.prefix_tokens != self.page:
                    raise ValueError("first CPU page must start at zero")
            else:
                previous = self._resources[parent.resource].payload
                if (
                    previous.kind != "page"
                    or previous.key is None
                    or (
                        previous.key.namespace != key.namespace
                        or previous.key.hash_block_size != key.hash_block_size
                        or previous.key.prefix_tokens + self.page != key.prefix_tokens
                    )
                ):
                    raise ValueError("CPU page chain is not contiguous")
            deps = tuple(dict.fromkeys(lease.resource for lease in leases))
            return self._put(
                reservation, Payload("page", data, deps, key, source), leases
            )

    def put_gdn(
        self, reservation: Reservation, key: HistoryKey, data: bytes, *, source: str
    ) -> PayloadLease:
        with self._lock:
            self._validate_key(key)
            if not source:
                raise ValueError("checkpoint requires source provenance")
            return self._put(reservation, Payload("gdn", data, (), key, source), ())

    def publish(self, page: PayloadLease, gdn: PayloadLease) -> bool:
        """Publish a coherent restart point; keep the first canonical encoding."""
        with self._lock:
            self._validate_lease(page)
            self._validate_lease(gdn)
            p = self._resources[page.resource].payload
            g = self._resources[gdn.resource].payload
            if (
                p.kind != "page"
                or g.kind != "gdn"
                or p.key != g.key
                or p.source != g.source
            ):
                raise ValueError(
                    "page and GDN checkpoint do not describe one execution"
                )
            assert p.key is not None
            if p.key in self._prefixes:
                return False
            while len(self._prefixes) >= self.max_prefixes:
                if not self._evict_one():
                    return False
            reservation = self.reserve(0)
            assert reservation is not None
            try:
                root = self._put(
                    reservation,
                    Payload(
                        "prefix", b"", (page.resource, gdn.resource), p.key, p.source
                    ),
                    (page, gdn),
                )
            finally:
                reservation.close()
            self._clock += 1
            self._prefixes[p.key] = _Prefix(root.resource, 0, self._clock)
            # Transfer the root's initial reference from the producer to catalog.
            root.released = True
            self._leases.remove(root)
            return True

    def lookup(
        self,
        namespace: str,
        hashes: list[bytes],
        hash_block_size: int,
        prompt_tokens: int,
    ) -> HistoryKey | None:
        with self._lock:
            if hash_block_size <= 0 or prompt_tokens <= 0:
                raise ValueError("invalid CPU prefix lookup geometry")
            limit = min(len(hashes), (prompt_tokens - 1) // hash_block_size)
            for count in range(limit, 0, -1):
                key = HistoryKey(
                    namespace,
                    hash_block_size,
                    count * hash_block_size,
                    hashes[count - 1],
                )
                if key in self._prefixes:
                    return key
            return None

    def acquire(self, key: HistoryKey) -> PayloadLease | None:
        with self._lock:
            entry = self._prefixes.get(key)
            if entry is None:
                return None
            self._resources[entry.resource].references += 1
            return self._lease(entry.resource)

    def retain(self, identity: ResourceID) -> PayloadLease:
        """Pin a live page/anchor for encoding or transfer; reject stale IDs."""
        with self._lock:
            if identity not in self._resources:
                raise ValueError("CPU resource was reclaimed")
            self._resources[identity].references += 1
            return self._lease(identity)

    def mark_used(self, lease: PayloadLease) -> None:
        """Count admission once, not each lookup/retry or transfer lease."""
        with self._lock:
            self._validate_lease(lease)
            if lease.used:
                return
            payload = self._resources[lease.resource].payload
            if payload.kind != "prefix":
                raise ValueError("usage belongs to a prefix lease")
            assert payload.key is not None
            entry = self._prefixes.get(payload.key)
            if entry is not None and entry.resource == lease.resource:
                self._clock += 1
                entry.uses += 1
                entry.touched = self._clock
            lease.used = True

    def retire(self, key: HistoryKey) -> bool:
        with self._lock:
            entry = self._prefixes.pop(key, None)
            if entry is None:
                return False
            self._release(entry.resource)
            return True

    def _evict_one(self) -> bool:
        choices = [
            (e.uses, e.touched, k)
            for k, e in self._prefixes.items()
            if self._resources[e.resource].references == 1
        ]
        if not choices:
            return False
        self.retire(min(choices, key=lambda x: (x[0], x[1]))[2])
        return True

    def _release(self, identity: ResourceID) -> None:
        pending = [identity]
        while pending:
            resource = pending.pop()
            node = self._resources[resource]
            node.references -= 1
            if node.references == 0:
                del self._resources[resource]
                self.resident_bytes -= len(node.payload.data)
                pending.extend(node.payload.dependencies)

    def contains(self, identity: ResourceID) -> bool:
        with self._lock:
            return identity in self._resources
