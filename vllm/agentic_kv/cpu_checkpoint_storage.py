# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Worker-owned D2H copies of materialized GDN boundaries.

Native scheduler tickets retain source blocks; poll acknowledges only drained
copies. Unpublished immutable bytes remain charged to CPU reservations until a
page publisher takes them or request cleanup discards them. There is no request
queue or GPU-side scheduling here. Callers budget workspace in addition to the
CPU payload cache; only its pinned half is allocated persistently.
"""

from collections.abc import Callable, Mapping
from concurrent.futures import Future, ThreadPoolExecutor
from dataclasses import dataclass
from threading import RLock

import torch

from vllm.agentic_kv.cpu_cache import CPUPageCache, Reservation
from vllm.agentic_kv.cpu_checkpoints import CopyTicket
from vllm.agentic_kv.transport import _layout, copy_to_host
from vllm.logger import init_logger

CHECKPOINT_PINNED_BYTES = 256 << 20
CHECKPOINT_SERIALIZER_BYTES = 256 << 20
CHECKPOINT_STORAGE_WORKSPACE_BYTES = (
    CHECKPOINT_PINNED_BYTES + CHECKPOINT_SERIALIZER_BYTES
)
_MAX_PENDING = 2
logger = init_logger(__name__)
Sources = Callable[[tuple[tuple[int, int], ...]], Mapping[str, torch.Tensor]]


@dataclass
class _Pending:
    ticket: CopyTicket
    reservation: Reservation
    future: Future[bytes | None]
    discard: bool = False


@dataclass
class _Ready:
    ticket: CopyTicket
    blob: bytes
    reservation: Reservation


class CPUCheckpointStorage:
    def __init__(
        self, cache: CPUPageCache, gdn_sources: Sources, device: torch.device
    ) -> None:
        self.cache = cache
        self.gdn_sources = gdn_sources
        self.device = device
        self.workspace_bytes = CHECKPOINT_STORAGE_WORKSPACE_BYTES
        self._host = torch.empty(
            CHECKPOINT_PINNED_BYTES, dtype=torch.uint8, pin_memory=True
        )
        self.stream = torch.cuda.Stream(device=device)
        self._executor = ThreadPoolExecutor(
            max_workers=1, thread_name_prefix="gdn-checkpoint-copy"
        )
        self._pending: dict[tuple[str, int], _Pending] = {}
        self._ready: dict[tuple[str, int], _Ready] = {}
        self._lock = RLock()
        self._acknowledgments: list[CopyTicket] = []
        self._closed = False
        self.receipts = dict(
            submitted=0, copied=0, declined=0, failed=0, discarded=0, d2h_bytes=0
        )

    @property
    def pending_count(self) -> int:
        with self._lock:
            return len(self._pending) + len(self._acknowledgments)

    @property
    def completed_count(self) -> int:
        with self._lock:
            return len(self._ready)

    @property
    def reserved_payload_bytes(self) -> int:
        with self._lock:
            return sum(p.reservation.remaining for p in self._pending.values()) + sum(
                p.reservation.remaining for p in self._ready.values()
            )

    def submit(self, ticket: CopyTicket) -> bool:
        """Reserve CPU output before queueing; False launches no source reads."""
        with self._lock:
            if (
                not ticket.request_id
                or ticket.tokens <= 0
                or ticket.operation_id <= 0
                or not ticket.gdn_blocks
                or len({g for g, _ in ticket.gdn_blocks}) != len(ticket.gdn_blocks)
            ):
                raise ValueError("invalid native GDN copy ticket")
            key = ticket.request_id, ticket.tokens
            if (pending := self._pending.get(key)) is not None:
                if pending.ticket != ticket:
                    if pending.discard:
                        return False
                    raise ValueError("pending GDN copy source changed")
                return True
            if (ready := self._ready.get(key)) is not None:
                if ready.ticket != ticket:
                    raise ValueError(
                        "completed GDN copy source changed before consumption"
                    )
                # A retried command needs no read: the prior ticket is already safe.
                return False
            if (
                self._closed
                or len(self._pending) + len(self._acknowledgments) >= _MAX_PENDING
                or len(self._pending) + len(self._ready) >= self.cache.max_resources
            ):
                self.receipts["declined"] += 1
                return False
            sources = dict(self.gdn_sources(ticket.gdn_blocks))
            header, prefix = _layout(sources, {"kind": "gdn"})
            size = len(prefix) + header["payload_bytes"]
            if size > CHECKPOINT_SERIALIZER_BYTES or header["payload_bytes"] > len(
                self._host
            ):
                self.receipts["declined"] += 1
                return False
            reservation = self.cache.reserve(size)
            if reservation is None:
                self.receipts["declined"] += 1
                return False
            try:
                source_ready = torch.cuda.Event()
                source_ready.record(torch.cuda.current_stream(self.device))
                future = self._executor.submit(self._copy, sources, source_ready)
            except (OSError, RuntimeError):
                # submit did not queue a D2H task; the source ticket needs no fence.
                reservation.close()
                self.receipts["declined"] += 1
                return False
            self._pending[key] = _Pending(ticket, reservation, future)
            self.receipts["submitted"] += 1
            return True

    def _copy(self, sources, source_ready) -> bytes | None:
        """One writer owns the pinned/serializer windows until GPU completion."""
        with torch.cuda.stream(self.stream):
            self.stream.wait_event(source_ready)
            try:
                transfer = copy_to_host(
                    sources,
                    host_slab=self._host,
                    stream=self.stream,
                    metadata={"kind": "gdn"},
                )
                transfer.ready.synchronize()
                return transfer.pack()
            except Exception:
                logger.exception("Background GDN checkpoint copy failed")
                # A failed Python call can have submitted partial source reads.
                # If fencing itself fails, propagate: poll must not acknowledge.
                drained = torch.cuda.Event()
                drained.record(self.stream)
                drained.synchronize()
                return None

    def _reap(self) -> None:
        """Caller holds the metadata lock; completed futures never wait for GPU."""
        for key, pending in tuple(self._pending.items()):
            if not pending.future.done():
                continue
            # A broken GPU fence raises here and intentionally retains ownership.
            blob = pending.future.result()
            if blob is not None and len(blob) > pending.reservation.remaining:
                raise ValueError("GDN copy output exceeded its CPU reservation")
            if blob is None or pending.discard:
                pending.reservation.close()
                self.receipts["discarded" if pending.discard else "failed"] += 1
            else:
                self._ready[key] = _Ready(pending.ticket, blob, pending.reservation)
                self.receipts["copied"] += 1
                self.receipts["d2h_bytes"] += len(blob)
            del self._pending[key]
            self._acknowledgments.append(pending.ticket)

    def poll(self) -> tuple[CopyTicket, ...]:
        """Acknowledge only source reads whose GPU fence has completed."""
        with self._lock:
            self._reap()
            completed = tuple(self._acknowledgments)
            self._acknowledgments.clear()
            return completed

    def take(self, request_id: str, tokens: int) -> tuple[bytes, Reservation] | None:
        """Transfer completed bytes/credit; caller binds their native page hash."""
        with self._lock:
            self._reap()
            ready = self._ready.pop((request_id, tokens), None)
            return (ready.blob, ready.reservation) if ready is not None else None

    def discard_request(self, request_id: str) -> None:
        """Hide completed bytes now; quarantine source reads until their fence."""
        with self._lock:
            for key, pending in self._pending.items():
                if key[0] == request_id:
                    pending.discard = True
            for key, ready in tuple(self._ready.items()):
                if key[0] == request_id:
                    ready.reservation.close()
                    del self._ready[key]
                    self.receipts["discarded"] += 1

    def close(self) -> None:
        with self._lock:
            self._closed = True
            for pending in self._pending.values():
                pending.discard = True
            self._executor.shutdown(wait=True)
            self.poll()
            for ready in self._ready.values():
                ready.reservation.close()
            self._ready.clear()
