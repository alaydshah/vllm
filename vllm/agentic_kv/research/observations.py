# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Bounded real-query capture; reductions are owned by the asynchronous save.

No probabilities, synthetic observations, scheduler decisions or model-stream
host waits. Native connector completion owns release. Prefill keeps its last
32 queries; decode samples ordinals 1, 9, 17, ... and fails closed on overflow.
"""

import json
from dataclasses import dataclass, field

import torch

from vllm.logger import init_logger

logger = init_logger(__name__)

OBSERVATIONS = "agentic_kv_research_observations"


@dataclass(frozen=True)
class ObservationGeometry:
    starts: tuple[int, ...]
    ends: tuple[int, ...]
    prefilling: tuple[bool, ...]

    @classmethod
    def from_common(cls, common):
        if common.is_prefilling is None or common.seq_lens_cpu_upper_bound is None:
            raise ValueError("research statistics need native CPU batch geometry")
        if common.is_prefilling.device.type != "cpu":
            raise ValueError("research observations must not read GPU flags on host")
        return cls(
            tuple(common.query_start_loc_cpu.tolist()),
            tuple(common.seq_lens_cpu_upper_bound.tolist()),
            tuple(common.is_prefilling.tolist()),
        )


@dataclass
class CapturedQueries:
    request_id: str
    slot: int
    prefill: dict[int, int] = field(default_factory=dict)
    decode: list[int] = field(default_factory=list)
    ordinal: int = 0
    last_end: int = 0
    failed: bool = False
    written: set[int] = field(default_factory=set)


class QueryObservations:
    def __init__(self, layers, slots, decode_samples, device):
        self.layers = tuple(layers)
        self.layer_indices = {name: i for i, name in enumerate(layers)}
        self.decode_samples = decode_samples
        self.q = torch.empty(
            (slots, len(layers), 32 + decode_samples, 24, 256),
            device=device,
            dtype=torch.bfloat16,
        )
        self.y2 = torch.empty(
            (slots, len(layers), 32 + decode_samples, 24),
            device=device,
            dtype=torch.float32,
        )
        self.free = list(range(slots))
        self.owners: dict[str, CapturedQueries] = {}
        self.active = []
        self.completed: list[tuple[int, torch.cuda.Event]] = []
        self.receipts = dict(prefill_queries=0, decode_queries=0, pool_declines=0)

    def reap(self):
        pending = []
        for slot, event in self.completed:
            if event.query():
                self.free.append(slot)
            else:
                pending.append((slot, event))
        self.completed = pending

    def prepare(self, request_ids, geometry):
        self.reap()
        self.active = []
        if len(request_ids) != len(geometry.ends):
            raise ValueError("observation owners disagree with native batch")
        for row, req_id in enumerate(request_ids):
            owner = self.owners.get(req_id)
            if owner is None:
                if not self.free:
                    self.receipts["pool_declines"] += 1
                    continue
                owner = CapturedQueries(req_id, self.free.pop())
                self.owners[req_id] = owner
            start, stop = geometry.starts[row : row + 2]
            end = geometry.ends[row]
            begin = end - (stop - start)
            if begin < owner.last_end:
                owner.failed = True  # preemption/replay never mixes generations
            owner.last_end = end
            writes = []
            if geometry.prefilling[row]:
                if owner.ordinal:
                    owner.failed = True
                for position in range(max(begin, end - 32), end):
                    target = position % 32
                    owner.prefill[target] = position
                    writes.append((start + position - begin, target))
                self.receipts["prefill_queries"] += len(writes)
            else:
                if stop - start != 1:
                    owner.failed = True
                # Sampling follows native absolute progress, not a parallel
                # request execution counter.
                owner.ordinal = (
                    end - (max(owner.prefill.values()) + 1) if owner.prefill else 0
                )
                if owner.ordinal <= 0:
                    owner.failed = True
                if (owner.ordinal - 1) % 8 == 0:
                    if len(owner.decode) == self.decode_samples:
                        owner.failed = True
                    else:
                        writes.append((start, 32 + len(owner.decode)))
                        owner.decode.append(end - 1)
                        self.receipts["decode_queries"] += 1
            if writes and not owner.failed:
                self.active.append((owner, tuple(writes)))

    def capture(self, layer_name, query, output):
        layer = self.layer_indices[layer_name]
        query = query.view(-1, 24, 256)
        output = output.view(-1, 24, 256)
        # Consecutive source/destination runs use views and async device copies.
        for owner, writes in self.active:
            spans: list[tuple[int, int, int]] = []
            for src, dst in writes:
                if (
                    spans
                    and src == spans[-1][0] + spans[-1][2]
                    and dst == spans[-1][1] + spans[-1][2]
                ):
                    a, b, n = spans.pop()
                    spans.append((a, b, n + 1))
                else:
                    spans.append((src, dst, 1))
            for src, dst, count in spans:
                self.q[owner.slot, layer, dst : dst + count].copy_(
                    query[src : src + count]
                )
                self.y2[owner.slot, layer, dst : dst + count].copy_(
                    output[src : src + count].float().square().sum(-1)
                )
            owner.written.add(layer)

    def _receipt(self, owner, action):
        logger.info(
            "RESEARCH_CAPTURE_RECEIPT %s",
            json.dumps(
                dict(
                    request_id=owner.request_id,
                    action=action,
                    prefill_samples=len(owner.prefill),
                    decode_samples=len(owner.decode),
                    layers_written=len(owner.written),
                    failed=owner.failed,
                    ordinal=owner.ordinal,
                )
            ),
        )

    def detach(self, req_id, source_tokens=None):
        owner = self.owners.pop(req_id, None)
        if owner is None:
            return None
        if source_tokens is not None:
            # Native async scheduling can have computed an extra, discarded
            # step after stop. Only committed source positions may be replayed.
            owner.prefill = {
                slot: pos for slot, pos in owner.prefill.items() if pos < source_tokens
            }
            owner.decode = [pos for pos in owner.decode if pos < source_tokens]
        self._receipt(owner, "save")
        if owner.failed or not owner.prefill or len(owner.written) != len(self.layers):
            self.release(owner)
            return None
        return owner

    def release(self, owner):
        event = torch.cuda.Event()
        event.record(torch.cuda.current_stream(self.q.device))
        self.completed.append((owner.slot, event))

    def discard(self, req_ids):
        for req_id in req_ids:
            if (owner := self.owners.pop(req_id, None)) is not None:
                self._receipt(owner, "discard")
                self.release(owner)
        self.active = []
        self.reap()

    def samples(self, owner, layer, head, phase):
        if phase == "prefill":
            pairs = sorted(owner.prefill.items(), key=lambda item: item[1])
            rows, positions = zip(*pairs)
        else:
            rows = tuple(range(32, 32 + len(owner.decode)))
            positions = tuple(owner.decode)
        ids = torch.tensor(rows, dtype=torch.long, device=self.q.device)
        return (
            self.q[owner.slot, layer].index_select(0, ids)[
                :, head * 6 : (head + 1) * 6
            ],
            self.y2[owner.slot, layer].index_select(0, ids)[
                :, head * 6 : (head + 1) * 6
            ],
            positions,
        )


def attention_moments(query, output_energy, positions, key, *, prefill):
    """Four original moments, averaged over samples and six grouped Q heads.

    Query energies follow the original producers: prefill / 65536, decode
    unscaled. Output energy is observed from the model's BF16 attention output.
    Replay reads the exact representation the attention call used, not the
    original uncompressed values when a compressed prefix was consumed.
    """
    length = len(key)
    result = torch.zeros((4, length), device=key.device, dtype=torch.float32)
    if not len(positions):
        return result
    keys = key.float()
    token_ids = torch.arange(length, device=key.device)
    for begin in range(0, len(positions), 4):
        q = query[begin : begin + 4].float().reshape(-1, 256)
        visible = torch.tensor(
            positions[begin : begin + 4], device=key.device
        ).repeat_interleave(6)
        p = q @ keys.T * 0.0625
        p.masked_fill_(token_ids[None] > visible[:, None], -float("inf"))
        p = p.softmax(-1)
        energy = q.square().sum(-1) / (65536 if prefill else 1)
        y2 = output_energy[begin : begin + 4].reshape(-1)
        result[0].add_(p.sum(0))
        p.square_()
        result[1].add_(p.sum(0))
        result[2].add_(energy @ p)
        result[3].add_((energy * y2) @ p)
    return result / (6 * len(positions))
