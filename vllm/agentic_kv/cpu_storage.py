# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""CPU-authoritative history publication and bounded worker prefetch.

Request scheduling and native GDN destination allocation remain caller-owned.
One background stage operation and one background save writer share a bounded
pinned window. CPU root leases protect anchors/pages through GPU residency.
"""

from concurrent.futures import Future, ThreadPoolExecutor
from contextlib import contextmanager
from dataclasses import dataclass, replace
from threading import Lock, RLock
from typing import Any
from uuid import uuid4

import torch

from vllm.agentic_kv.attention.pages import PagedHistoryLayer
from vllm.agentic_kv.cpu_bank import CPUAnchorBank
from vllm.agentic_kv.cpu_cache import (
    CPUPageCache,
    PayloadLease,
    Reservation,
    ResourceID,
)
from vllm.agentic_kv.history import HistoryDescriptor
from vllm.agentic_kv.transport import (
    copy_to_device,
    copy_to_host,
    pack_tensors,
    payload_bytes,
    unpack_anchors,
    unpack_page,
    unpack_tensors,
)
from vllm.logger import init_logger

logger = init_logger(__name__)
CPU_STORAGE_WORKSPACE_BYTES = 2 << 30
_FIELDS = ("records", "k_codes", "v_codes", "k_scales")


def _nbytes(tensors) -> int:
    return sum((t.numel() * t.element_size() + 15) // 16 * 16 for t in tensors)


@dataclass
class _Save:
    reservation: Reservation
    base: PayloadLease | None


@dataclass
class _Entry:
    descriptor: HistoryDescriptor
    cpu_bytes: int
    gpu_bytes: int
    root_id: ResourceID


@dataclass
class _Staged:
    ticket: Any
    lease: PayloadLease | None
    layers: Any
    ready: Any
    reader: Any


class CPUHistoryStorage:
    def __init__(
        self,
        layer_names,
        page,
        capacity_bytes,
        max_prefixes,
        bank_capacity,
        device,
        gdn_caches,
        *,
        staging_bytes=1 << 30,
    ):
        if capacity_bytes <= 2 * staging_bytes or not layer_names:
            raise ValueError(
                "CPU cache must leave bounded staging and serializer space"
            )
        self.layer_names = tuple(layer_names)
        self.page = page
        self.device = device
        self.gdn_caches = gdn_caches
        self.bank_capacity = bank_capacity
        self.staging_bytes = staging_bytes
        self.workspace_bytes = 2 * staging_bytes
        self.gpu_output_budget = 0
        self._host = torch.empty(staging_bytes, dtype=torch.uint8, pin_memory=True)
        self._window = Lock()
        self._window_failed = False
        self._lock = RLock()
        self.cache = CPUPageCache(
            capacity_bytes - 2 * staging_bytes,
            max_prefixes,
            bank_capacity + max_prefixes * (65536 // page + 3) + 4,
            page,
        )
        dummy = {
            name: (
                torch.zeros((4, 1, 256), dtype=torch.float32),
                torch.zeros((4, 1, 256), dtype=torch.float32),
            )
            for name in self.layer_names
        }
        self._anchor_bytes = len(self._anchor_blob(dummy, 0))
        # Save and prefetch may briefly retain separate CPU repacks.
        if 8 * self._anchor_bytes * bank_capacity > staging_bytes:
            raise ValueError("anchor capacity exceeds bounded CPU serializer workspace")
        self.anchor_bank = CPUAnchorBank(self.cache, bank_capacity, self._anchor_bytes)
        self.bank = None
        self.checkpoint_store = None
        self._publications = []
        self._saves: dict[str, _Save] = {}
        self.directory: dict[str, _Entry] = {}
        self._gpu: dict[str, tuple[Any, PayloadLease]] = {}
        self._retired_cpu: dict[str, HistoryDescriptor] = {}
        self._pending: tuple[Any, Future] | None = None
        self._executor = ThreadPoolExecutor(
            max_workers=1, thread_name_prefix="kv-prefetch"
        )
        self.stream = torch.cuda.Stream(device=device)
        self.receipts = {
            "cpu_publications": 0,
            "gpu_loads": 0,
            "gpu_load_misses": 0,
            "d2h_bytes": 0,
            "h2d_bytes": 0,
        }

    @property
    def busy(self) -> bool:
        return self._pending is not None

    def bind_bank(self, bank) -> None:
        if self.bank is not None or bank.cpu_bank is not self.anchor_bank:
            raise ValueError("CPU storage bank is already bound or foreign")
        self.bank = bank

    def _drain_window(self, stream) -> None:
        fence = torch.cuda.Event()
        fence.record(stream)
        fence.synchronize()  # Failure handling on a background resource owner.

    @contextmanager
    def _transfer_window(self, stream):
        with self._window:
            if self._window_failed:
                raise RuntimeError("CPU transfer window is quarantined")
            try:
                yield
            except BaseException:
                # A helper can fail after submitting only part of a transfer.
                # Keep the shared pinned source/destination locked until every
                # submitted copy drains; otherwise another stream can overwrite it.
                try:
                    self._drain_window(stream)
                except BaseException:
                    self._window_failed = True
                    raise
                raise

    def _anchor_blob(self, layers, slot):
        tensors = {}
        for i, (key, value) in enumerate(layers.values()):
            tensors[f"{i}/key"], tensors[f"{i}/value"] = key, value
        return pack_tensors(
            tensors,
            metadata=dict(kind="anchors", layers=list(layers), slot=f"{slot:05d}"),
        )

    def serialize_anchors(self, gpu_layers, slots):
        if not slots:
            return {}
        stream = torch.cuda.current_stream(self.device)
        ids = torch.tensor(slots, dtype=torch.long, device=self.device)
        tensors = {}
        for i, (key, value) in enumerate(gpu_layers.values()):
            tensors[f"{i}/key"] = key.index_select(1, ids)
            tensors[f"{i}/value"] = value.index_select(1, ids)
        with self._transfer_window(stream):
            copied = copy_to_host(tensors, host_slab=self._host, stream=stream)
            copied.ready.synchronize()  # Background save writer only.
            layers = {
                name: (
                    copied.bundle.tensors[f"{i}/key"],
                    copied.bundle.tensors[f"{i}/value"],
                )
                for i, name in enumerate(gpu_layers)
            }
            result = {}
            for index, slot in enumerate(slots):
                one = {
                    name: (
                        key[:, index : index + 1].contiguous(),
                        value[:, index : index + 1].contiguous(),
                    )
                    for name, (key, value) in layers.items()
                }
                result[slot] = self._anchor_blob(one, slot)
            self.receipts["d2h_bytes"] += _nbytes(tensors.values())
            return result

    def restore_anchors(self, pins, gpu_layers):
        if not pins:
            return
        slots = sorted(pins)
        columns: dict[str, tuple[list[torch.Tensor], list[torch.Tensor]]] = {
            name: ([], []) for name in gpu_layers
        }
        for slot in slots:
            lease = pins[slot]
            bundle = unpack_tensors(lease.snapshot()[lease.resource].data)
            if bundle.metadata.get("slot") != f"{slot:05d}":
                raise ValueError("CPU anchor generation/slot mismatch")
            for name, (key, value) in unpack_anchors(bundle).items():
                columns[name][0].append(key)
                columns[name][1].append(value)
        packed = {
            name: (torch.cat(key, 1), torch.cat(value, 1))
            for name, (key, value) in columns.items()
        }
        tensors = {
            f"{i}/{plane}": tensor
            for i, pair in enumerate(packed.values())
            for plane, tensor in zip(("key", "value"), pair)
        }
        blob = pack_tensors(tensors, metadata=dict(kind="anchors", layers=list(packed)))
        stream = torch.cuda.current_stream(self.device)
        with self._transfer_window(stream):
            slab = torch.empty(
                payload_bytes(blob), dtype=torch.uint8, device=self.device
            )
            pending = copy_to_device(
                blob, host_slab=self._host, device_slab=slab, stream=stream
            )
            restored = unpack_anchors(pending.bundle)
            ids = torch.tensor(slots, dtype=torch.long, device=self.device)
            with torch.cuda.stream(stream):
                for name, (key, value) in restored.items():
                    gpu_layers[name][0].index_copy_(1, ids, key)
                    gpu_layers[name][1].index_copy_(1, ids, value)
            # Only the background writer waits to recycle this pinned window.
            pending.ready.synchronize()
            self.receipts["h2d_bytes"] += payload_bytes(blob)

    def _gdn_sources(self, blocks, caches=None):
        caches = self.gdn_caches if caches is None else caches
        result = {}
        for group, block in blocks:
            for layer, states in caches[group].items():
                for plane, state in enumerate(states):
                    if not 0 <= block < len(state):
                        raise ValueError(
                            "GDN checkpoint block is outside native storage"
                        )
                    result[f"{group}/{layer}/{plane}"] = state[block]
        return result

    def reserve(self, job) -> bool:
        with self._lock:
            if job.request_id in self._saves:
                return True
            if self.gpu_output_budget and job.reserved_bytes > self.gpu_output_budget:
                return False
            keys = job.page_keys
            if not keys or keys[-1] != job.descriptor.key or not job.gdn_blocks:
                return False
            base = None
            if job.base_history is not None:
                entry = self.directory.get(job.base_history.entry_id)
                if entry is None or entry.descriptor != job.base_history:
                    return False
                base = self.cache.acquire(job.base_history.key)
                if base is None:
                    return False
            try:
                gdn = self._gdn_sources(job.gdn_blocks)
                maximum = (
                    len(keys)
                    * (len(self.layer_names) * (4 * self.page * 152 + 1024) + 4096)
                    + _nbytes(gdn.values())
                    + 4096
                    + len(gdn) * 1024
                )
                reservation = self.cache.reserve(maximum)
            except (KeyError, ValueError):
                if base:
                    base.release()
                return False
            if reservation is None:
                if base:
                    base.release()
                return False
            self._saves[job.request_id] = _Save(reservation, base)
            return True

    def abort(self, job) -> None:
        with self._lock:
            save = self._saves.pop(job.request_id, None)
        if save is not None:
            save.reservation.close()
            if save.base:
                save.base.release()

    def _prune(self) -> None:
        for identity, entry in tuple(self.directory.items()):
            lease = self.cache.acquire(entry.descriptor.key)
            if lease is None:
                self.directory.pop(identity, None)
            else:
                if lease.resource != entry.root_id:
                    self.directory.pop(identity, None)
                lease.release()

    def _publish(self, page, checkpoint, descriptor):
        if not self.cache.publish(page, checkpoint):
            return None
        lease = self.cache.acquire(descriptor.key)
        assert lease is not None
        try:
            snapshot = lease.snapshot()
            cpu_bytes = sum(len(p.data) for p in snapshot.values())
            gpu_bytes = self._gpu_size(snapshot)
            with self._lock:
                self._prune()
                self.directory[descriptor.entry_id] = _Entry(
                    descriptor, cpu_bytes, gpu_bytes, lease.resource
                )
            self.receipts["cpu_publications"] += 1
            logger.info(
                "CPU_HISTORY_PUBLISHED entry=%s prefix=%d cpu=%d gpu=%d",
                descriptor.entry_id,
                descriptor.key.prefix_tokens,
                cpu_bytes,
                gpu_bytes,
            )
            return cpu_bytes, gpu_bytes
        finally:
            lease.release()

    def _publish_boundary(self, job, key, page):
        if self.checkpoint_store is None or key == job.descriptor.key:
            return
        completed = self.checkpoint_store.take(job.request_id, key.prefix_tokens)
        if completed is None:
            return
        blob, reservation = completed
        checkpoint = None
        try:
            checkpoint = self.cache.put_gdn(
                reservation, key, blob, source=job.request_id
            )
            descriptor = replace(job.descriptor, entry_id=uuid4().hex, key=key)
            sizes = self._publish(page, checkpoint, descriptor)
            if sizes is not None:
                with self._lock:
                    self._publications.append((descriptor, *sizes))
        finally:
            if checkpoint is not None:
                checkpoint.release()
            reservation.close()

    def take_publications(self):
        with self._lock:
            publications, self._publications = self._publications, []
            return [
                (descriptor, cpu, gpu)
                for descriptor, cpu, gpu in publications
                if self.lookup(descriptor) is not None
            ]

    def write(self, job, layers, stream):
        save = self._saves.get(job.request_id)
        if save is None or self.bank is None:
            return None
        base_tokens = (
            0 if job.base_history is None else job.base_history.key.prefix_tokens
        )
        start = base_tokens // self.page
        if (
            set(layers) != set(self.layer_names)
            or any(
                not isinstance(layer, PagedHistoryLayer) for layer in layers.values()
            )
            or any(
                len(layer.pages) - start != len(job.page_keys)
                for layer in layers.values()
            )
        ):
            raise ValueError("CPU publication requires the new complete model pages")
        sources = {}
        geometries = []
        for page_index in range(len(job.page_keys)):
            geometry = []
            for layer_index, name in enumerate(self.layer_names):
                page = layers[name].pages[start + page_index]
                geometry.append(
                    dict(
                        name=name,
                        k_bases=list(page.k_bases),
                        v_bases=list(page.v_bases),
                    )
                )
                for field in _FIELDS:
                    sources[f"p/{page_index}/{layer_index}/{field}"] = getattr(
                        page, field
                    )
            geometries.append(geometry)
        gdn = self._gdn_sources(job.gdn_blocks)
        for name, tensor in gdn.items():
            sources[f"g/{name}"] = tensor
        pins = self.bank.anchor_leases()
        parent = checkpoint = None
        produced = []
        try:
            if save.base:
                snapshot = save.base.snapshot()
                root = snapshot[save.base.resource]
                parents = [r for r in root.dependencies if snapshot[r].kind == "page"]
                if len(parents) != 1:
                    raise ValueError("CPU parent does not have one page chain")
                parent = self.cache.retain(parents[0])
            with self._transfer_window(stream):
                copied = copy_to_host(sources, host_slab=self._host, stream=stream)
                # One background completion for all new pages and GDN.
                copied.ready.synchronize()
                for page_index, key in enumerate(job.page_keys):
                    tensors = {
                        f"{li}/{field}": copied.bundle.tensors[
                            f"p/{page_index}/{li}/{field}"
                        ]
                        for li in range(len(self.layer_names))
                        for field in _FIELDS
                    }
                    slots = set()
                    for li in range(len(self.layer_names)):
                        ids = tensors[f"{li}/records"][..., 0].to(torch.int64)
                        slots.update((ids & 65535).reshape(-1).tolist())
                        slots.update(((ids >> 16) & 65535).reshape(-1).tolist())
                    anchors = tuple(pins[slot] for slot in sorted(slots))
                    blob = pack_tensors(
                        tensors,
                        metadata=dict(
                            kind="page",
                            page_tokens=self.page,
                            layers=geometries[page_index],
                        ),
                    )
                    page = self.cache.put_page(
                        save.reservation,
                        key,
                        blob,
                        anchors,
                        source=job.request_id,
                        parent=parent,
                    )
                    produced.append(page)
                    self._publish_boundary(job, key, page)
                    if parent is not None:
                        parent.release()
                    parent = page.clone()
                state = {name: copied.bundle.tensors[f"g/{name}"] for name in gdn}
                blob = pack_tensors(state, metadata=dict(kind="gdn"))
                checkpoint = self.cache.put_gdn(
                    save.reservation, job.descriptor.key, blob, source=job.request_id
                )
                self.receipts["d2h_bytes"] += _nbytes(sources.values())
            assert parent is not None
            sizes = self._publish(parent, checkpoint, job.descriptor)
            return None if sizes is None else sizes[0]
        finally:
            for pin in pins.values():
                pin.release()
            for page in produced:
                page.release()
            if parent:
                parent.release()
            if checkpoint:
                checkpoint.release()
            self.abort(job)

    def _gpu_size(self, snapshot):
        pages = [p for p in snapshot.values() if p.kind == "page"]
        return sum(payload_bytes(p.data) for p in pages) + len(self.layer_names) * (
            8192 * self.bank_capacity + len(pages) * 128
        )

    def lookup(self, descriptor):
        with self._lock:
            entry = self.directory.get(descriptor.entry_id)
            if (
                entry is None
                or entry.descriptor != descriptor
                or descriptor.entry_id in self._retired_cpu
            ):
                return None
            lease = self.cache.acquire(descriptor.key)
            if lease is None:
                self.directory.pop(descriptor.entry_id, None)
                return None
            same_root = lease.resource == entry.root_id
            lease.release()
            if not same_root:
                self.directory.pop(descriptor.entry_id, None)
                return None
            return entry.gpu_bytes

    def stage(self, ticket, reader, gdn_caches=None) -> bool:
        with self._lock:
            if self._pending is not None:
                return self._pending[0] == ticket
            size = self.lookup(ticket.descriptor)
            if (
                size is None
                or size > ticket.reserved_bytes
                or not reader.can_register(size)
            ):
                return False
            lease = self.cache.acquire(ticket.descriptor.key)
            if lease is None:
                return False
            entry = self.directory.get(ticket.descriptor.entry_id)
            if entry is None or lease.resource != entry.root_id:
                lease.release()
                return False
            source_ready = torch.cuda.Event()
            source_ready.record(reader.planner.stream)
            self._pending = (
                ticket,
                self._executor.submit(
                    self._stage,
                    ticket,
                    lease,
                    reader,
                    gdn_caches or self.gdn_caches,
                    source_ready,
                ),
            )
            return True

    def _stage(self, ticket, lease, reader, caches, source_ready):
        stream = self.stream
        stream.wait_event(source_ready)
        layers = None
        try:
            snapshot = lease.snapshot()
            pages = sorted(
                (p for p in snapshot.values() if p.kind == "page"),
                key=lambda p: p.key.prefix_tokens,
            )
            anchors = [p for p in snapshot.values() if p.kind == "anchor"]
            gdns = [p for p in snapshot.values() if p.kind == "gdn"]
            if len(gdns) != 1:
                raise ValueError("CPU restart needs exactly one GDN checkpoint")
            # Ordinary CPU views are temporary serializer workspace, not a cache.
            total = sum(payload_bytes(p.data) for p in pages) + payload_bytes(
                gdns[0].data
            )
            total += len(self.layer_names) * 8192 * self.bank_capacity
            if total > self.staging_bytes:
                raise ValueError(
                    "CPU history exceeds the bounded pinned staging window"
                )
            cpu_anchors = [unpack_tensors(p.data) for p in anchors]
            with self._transfer_window(stream), torch.cuda.stream(stream):
                # Build one CPU bank bundle with the sparse physical IDs intact.
                host_bank = {
                    name: (
                        torch.zeros((4, self.bank_capacity, 256), dtype=torch.float32),
                        torch.zeros((4, self.bank_capacity, 256), dtype=torch.float32),
                    )
                    for name in self.layer_names
                }
                seen_slots = set()
                for bundle in cpu_anchors:
                    slot = int(bundle.metadata["slot"])
                    if not 0 <= slot < self.bank_capacity or slot in seen_slots:
                        raise ValueError("invalid CPU anchor slot generation")
                    seen_slots.add(slot)
                    for name, pair in unpack_anchors(bundle).items():
                        host_bank[name][0][:, slot : slot + 1].copy_(pair[0])
                        host_bank[name][1][:, slot : slot + 1].copy_(pair[1])
                tensors = {
                    f"{i}/{plane}": tensor
                    for i, pair in enumerate(host_bank.values())
                    for plane, tensor in zip(("key", "value"), pair)
                }
                bank_blob = pack_tensors(
                    tensors, metadata=dict(kind="anchors", layers=list(host_bank))
                )
                offset = 0
                slab = torch.empty(
                    payload_bytes(bank_blob), device=self.device, dtype=torch.uint8
                )
                transfer = copy_to_device(
                    bank_blob,
                    host_slab=self._host[offset:],
                    device_slab=slab,
                    stream=stream,
                )
                bank = unpack_anchors(transfer.bundle)
                offset += payload_bytes(bank_blob)
                gpu_pages: dict[str, list[Any]] = {
                    name: [] for name in self.layer_names
                }
                for p in pages:
                    count = payload_bytes(p.data)
                    slab = torch.empty(count, device=self.device, dtype=torch.uint8)
                    transfer = copy_to_device(
                        p.data,
                        host_slab=self._host[offset:],
                        device_slab=slab,
                        stream=stream,
                    )
                    restored = unpack_page(transfer.bundle, bank)
                    for name, page in restored.items():
                        gpu_pages[name].append(page)
                    offset += count
                # Native checkpoint destinations are caller-allocated and charged.
                destinations = self._gdn_sources(ticket.gdn_blocks, caches)
                count = payload_bytes(gdns[0].data)
                pinned = unpack_tensors(
                    gdns[0].data, slab=self._host[offset : offset + count]
                )
                if destinations.keys() != pinned.tensors.keys():
                    raise ValueError(
                        "GDN destination geometry does not match CPU snapshot"
                    )
                for name, destination in destinations.items():
                    source = pinned.tensors[name]
                    if (
                        destination.shape != source.shape
                        or destination.dtype != source.dtype
                    ):
                        raise ValueError("GDN state shape or dtype changed")
                    destination.copy_(source, non_blocking=True)
                layers = {
                    name: PagedHistoryLayer.append(tuple(p))
                    for name, p in gpu_pages.items()
                }
                ready = torch.cuda.Event()
                ready.record(stream)
                ready.synchronize()  # Prefetch thread; native scheduler keeps running.
                self.receipts["h2d_bytes"] += offset + count
            return _Staged(ticket, lease, layers, ready, reader)
        except Exception:
            logger.exception(
                "CPU history stage failed entry=%s", ticket.descriptor.entry_id
            )
            with torch.cuda.stream(stream):
                ready = torch.cuda.Event()
                ready.record(stream)
                ready.synchronize()  # Failure must drain native GDN writes too.
            lease.release()
            return _Staged(ticket, None, None, ready, reader)

    def poll(self):
        with self._lock:
            if self._pending is None or not self._pending[1].done():
                return None
            ticket, future = self._pending
            staged = future.result()
            self._pending = None
        actual = None
        if staged.layers is not None:
            try:
                actual = staged.reader.register(
                    ticket.descriptor,
                    staged.layers,
                    staged.ready,
                    ticket.reserved_bytes,
                )
            except ValueError:
                logger.exception("CPU staged history registration failed")
        if actual is not None:
            assert staged.lease is not None
            self._gpu[ticket.descriptor.entry_id] = (staged.reader, staged.lease)
            self.receipts["gpu_loads"] += 1
            logger.info(
                "CPU_HISTORY_STAGED entry=%s prefix=%d gpu=%d",
                ticket.descriptor.entry_id,
                ticket.descriptor.key.prefix_tokens,
                actual,
            )
        else:
            if staged.lease:
                staged.lease.release()
            self.receipts["gpu_load_misses"] += 1
        self._dispose_cpu(ticket.descriptor.entry_id)
        return ticket, actual is not None, actual or 0

    def retire(self, descriptor) -> bool:
        if self._pending is not None and self._pending[0].descriptor == descriptor:
            return False
        existing = self._gpu.get(descriptor.entry_id)
        if existing is not None:
            reader, lease = existing
            try:
                reader.retire(descriptor)
            except ValueError:
                return False
            del self._gpu[descriptor.entry_id]
            lease.release()
        self._dispose_cpu(descriptor.entry_id)
        return True

    def mark_used(self, descriptor) -> None:
        with self._lock:
            entry = self.directory.get(descriptor.entry_id)
            if entry is None or entry.descriptor != descriptor:
                return
            lease = self.cache.acquire(descriptor.key)
            if lease is not None:
                try:
                    if lease.resource == entry.root_id:
                        self.cache.mark_used(lease)
                finally:
                    lease.release()

    def retire_cpu(self, descriptor) -> bool:
        self._retired_cpu[descriptor.entry_id] = descriptor
        self._dispose_cpu(descriptor.entry_id)
        return descriptor.entry_id not in self._retired_cpu

    def _dispose_cpu(self, identity) -> None:
        descriptor = self._retired_cpu.get(identity)
        if descriptor is None or identity in self._gpu:
            return
        if self._pending is not None and self._pending[0].descriptor == descriptor:
            return
        entry = self.directory.get(identity)
        if entry is not None and entry.descriptor == descriptor:
            lease = self.cache.acquire(descriptor.key)
            if lease is not None:
                try:
                    if lease.resource == entry.root_id:
                        self.cache.retire(descriptor.key)
                finally:
                    lease.release()
        self.directory.pop(identity, None)
        del self._retired_cpu[identity]

    def close(self) -> None:
        self._executor.shutdown(wait=True)
        if self._pending is not None:
            self.poll()
        for identity in tuple(self._gpu):
            self.retire(self.directory[identity].descriptor)
