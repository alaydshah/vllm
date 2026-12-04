# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

"""Finish-time page handoff and one bounded background encoder."""

from __future__ import annotations

from collections.abc import Mapping
from concurrent.futures import Future, ThreadPoolExecutor
from dataclasses import dataclass
from typing import TYPE_CHECKING, Protocol, cast

import torch

from vllm.agentic_kv.history import HistoryDescriptor, HistoryKey
from vllm.logger import init_logger

if TYPE_CHECKING:
    from vllm.agentic_kv.attention.plans import HistoryLayer
    from vllm.agentic_kv.worker import ResidentDecode

logger = init_logger(__name__)


@dataclass(frozen=True)
class SaveJob:
    request_id: str
    descriptor: HistoryDescriptor
    block_ids: tuple[int, ...]
    reserved_bytes: int
    base_history: HistoryDescriptor | None = None
    source_block_ids: tuple[int, ...] = ()
    source_tokens: int = 0
    gdn_blocks: tuple[tuple[int, int], ...] = ()
    page_keys: tuple[HistoryKey, ...] = ()


class SaveCodec(Protocol):
    """Read native pages on the supplied stream and return immutable Forge data."""

    def candidate_bytes(self, prefix_tokens: int) -> int: ...

    def encode(
        self, job: SaveJob, caches: Mapping[str, torch.Tensor]
    ) -> Mapping[str, HistoryLayer] | None: ...


class SavePublisher(Protocol):
    """Optional CPU destination; reserve before the background writer starts."""

    def reserve(self, job: SaveJob) -> bool: ...

    def write(
        self,
        job: SaveJob,
        layers: Mapping[str, HistoryLayer],
        stream: torch.cuda.Stream,
    ) -> int | None: ...

    def abort(self, job: SaveJob) -> None: ...


class ObservedSaveCodec(SaveCodec, Protocol):
    """Optional buffer lease owned from submission through save completion.

    begin_save seals actual observations without a host GPU wait. Returning
    False declines this save. finish_save runs on the worker control thread
    after background completion, including unsuccessful encoding.
    """

    def begin_save(self, job: SaveJob) -> bool: ...

    def finish_save(self, job: SaveJob) -> None: ...


class ExtendingSaveCodec(SaveCodec, Protocol):
    """Optional extension of an immutable compressed prefix using new pages."""

    def extend(
        self,
        job: SaveJob,
        caches: Mapping[str, torch.Tensor],
        base: Mapping[str, HistoryLayer],
    ) -> Mapping[str, HistoryLayer] | None: ...


@dataclass(frozen=True)
class SaveResult:
    layers: Mapping[str, HistoryLayer] | None
    ready: torch.cuda.Event
    published_bytes: int | None = None


class AsyncSave:
    """Submit once from the model thread and poll without waiting for the GPU."""

    def __init__(
        self,
        reader: ResidentDecode,
        codec: SaveCodec,
        caches: Mapping[str, torch.Tensor],
        block_size: int,
        *,
        publisher: SavePublisher | None = None,
    ) -> None:
        self.reader = reader
        self.codec = codec
        self.caches = dict(caches)
        self.block_size = block_size
        self.publisher = publisher
        planner = reader.planner
        if self.caches.keys() != set(planner.layers) or any(
            cache.device != planner.device
            or cache.dtype != torch.bfloat16
            or cache.ndim != 4
            or cache.shape[1:] != (4, block_size, 512)
            for cache in self.caches.values()
        ):
            raise ValueError("async save requires native packed BF16 Forge pages")
        self.num_blocks = min(cache.size(0) for cache in self.caches.values())
        self.stream = torch.cuda.Stream(device=planner.device)
        self._executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="kv-save")
        self._pending: tuple[SaveJob, Future[SaveResult]] | None = None

    @property
    def busy(self) -> bool:
        return self._pending is not None

    @property
    def pending_request_id(self) -> str | None:
        return self._pending[0].request_id if self._pending is not None else None

    def submit(self, job: SaveJob) -> bool:
        prefix = job.descriptor.key.prefix_tokens
        base = job.base_history.key.prefix_tokens if job.base_history else 0
        if (
            self.busy
            or prefix >= self.reader.planner.max_seq_len
            or prefix > len(self.reader.planner.rotary)
            or job.descriptor.block_size != self.block_size
            or prefix - base != len(job.block_ids) * job.descriptor.block_size
            or not 0 <= base < prefix
            or (base and not callable(getattr(self.codec, "extend", None)))
            or any(not 0 <= block < self.num_blocks for block in job.block_ids)
            or self.publisher is None
            and not self.reader.can_register(job.reserved_bytes)
            or not 0 < self.codec.candidate_bytes(prefix) <= job.reserved_bytes
        ):
            return False
        if self.publisher is not None and not self.publisher.reserve(job):
            return False
        begin = getattr(self.codec, "begin_save", None)
        if begin is not None and not begin(job):
            if self.publisher is not None:
                self.publisher.abort(job)
            return False
        source_ready = torch.cuda.Event()
        source_ready.record(self.reader.planner.stream)
        self._pending = (job, self._executor.submit(self._encode, job, source_ready))
        return True

    def _encode(self, job: SaveJob, source_ready: torch.cuda.Event) -> SaveResult:
        with torch.inference_mode(), torch.cuda.stream(self.stream):
            self.stream.wait_event(source_ready)
            published_bytes = None
            try:
                if job.base_history is None:
                    layers = self.codec.encode(job, self.caches)
                else:
                    layers = cast(ExtendingSaveCodec, self.codec).extend(
                        job, self.caches, self.reader.resolve(job.base_history)
                    )
                if layers is not None and self.publisher is not None:
                    published_bytes = self.publisher.write(job, layers, self.stream)
                    layers = None
            except Exception:
                logger.exception("Agentic KV save failed for %s", job.request_id)
                layers = None
            # On failure too, release is legal only after all source reads drain.
            ready = torch.cuda.Event()
            ready.record(self.stream)
            ready.synchronize()
        return SaveResult(layers, ready, published_bytes)

    def poll(self) -> tuple[SaveJob, int | None] | None:
        if self._pending is None or not self._pending[1].done():
            return None
        job, future = self._pending
        # A failure to establish GPU completion must never release source pages.
        result = future.result()
        num_bytes = result.published_bytes
        if self.publisher is not None and num_bytes is None:
            self.publisher.abort(job)
        if result.layers is not None:
            try:
                num_bytes = self.reader.register(
                    job.descriptor, result.layers, result.ready, job.reserved_bytes
                )
            except ValueError:
                logger.exception("Invalid Agentic KV candidate for %s", job.request_id)
        finish = getattr(self.codec, "finish_save", None)
        if finish is not None:
            finish(job)
        self._pending = None
        return job, num_bytes

    def close(self) -> None:
        self._executor.shutdown(wait=True)
        if self._pending is not None:
            if self.publisher is not None:
                self.publisher.abort(self._pending[0])
            finish = getattr(self.codec, "finish_save", None)
            if finish is not None:
                finish(self._pending[0])
            self._pending = None
