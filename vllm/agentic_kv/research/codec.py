# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Append-only research selection behind SaveCodec; no original-KV archive.

Published anchors, parent/scale records and correction choices never change.
Research ranking applies only to newly eligible whole pages while native delayed
free retains their exact source. The optional paged format retains old payloads
and encodes only the new span.
"""

import json
from collections import deque
from dataclasses import replace
from functools import partial
from typing import Any

import torch

from vllm.agentic_kv.append_only_bank import AppendOnlyBank
from vllm.agentic_kv.attention.pages import PagedHistoryLayer, split_new_pages
from vllm.agentic_kv.attention.plans import ForgeHistoryLayer
from vllm.agentic_kv.cpu_codec_bank import CPUCodecBank
from vllm.agentic_kv.research import admission, encoder, gpu_codec
from vllm.agentic_kv.research.allocation import apportion, worker_choose
from vllm.agentic_kv.research.budget_policy import BudgetInfeasible, head_budget
from vllm.agentic_kv.research.observations import attention_moments
from vllm.agentic_kv.research.trigger_projection import project_trigger
from vllm.agentic_kv.residual_codec import ResidualCodec
from vllm.logger import init_logger

logger = init_logger(__name__)


class ResearchCodec(ResidualCodec):
    """Original numerical primitives, with append-only serving publication."""

    bank: AppendOnlyBank

    def __init__(
        self,
        *args,
        observations,
        target=10,
        paged_history=False,
        encoder_backend="reference",
        **kwargs,
    ):
        if encoder_backend not in encoder.BACKENDS:
            raise ValueError("unsupported research encoder backend")
        self.encoder_backend = encoder_backend
        super().__init__(*args, **kwargs)
        self.observations = observations
        self.target = target
        self.paged_history = paged_history
        self.pending = None
        self.receipts: deque[dict[str, Any]] = deque(maxlen=64)

    def begin_save(self, job):
        if self.pending is not None:
            raise RuntimeError("research codec already owns a save observation")
        captured = self.observations.detach(job.request_id, job.source_tokens)
        if captured is None:
            logger.warning(
                "Research save declined: no valid observations request=%s",
                job.request_id,
            )
            return False
        self.pending = captured
        return True

    def finish_save(self, job):
        if self.pending is None or self.pending.request_id != job.request_id:
            raise ValueError("research save completion does not own its observation")
        self.observations.release(self.pending)
        self.pending = None
        if isinstance(self.bank, CPUCodecBank):
            self.bank.end_encode()

    def candidate_bytes(self, prefix_tokens):
        try:
            budget = head_budget(
                [prefix_tokens], self.bank.capacity, apportion, target=self.target
            )
        except BudgetInfeasible:
            return 0
        packet = (
            4 * prefix_tokens * 16
            + 4 * (budget.key_quotas[0] + budget.value_quotas[0] + 2) * 68
        )
        if self.paged_history:
            # Four head descriptors and K/V dummy correction rows per page.
            packet += (prefix_tokens // self.block_size) * (128 + 4 * 136)
        return len(self.layers) * (packet + 8192 * self.bank.capacity)

    def _exact_positions(self, job, native, head, positions, page_ids):
        """Read only the appended span. No old exact pages or CPU originals."""
        if self.encoder_backend == "fused":
            base = 0 if job.base_history is None else job.base_history.key.prefix_tokens
            return encoder.gather(
                native,
                page_ids,
                positions,
                head,
                base,
                self.block_size,
                self.inverse_cos,
                self.inverse_sin,
            )
        raw = native[
            page_ids[positions // self.block_size], head, positions % self.block_size
        ]
        key, value = raw.float().split(256, -1)
        base = 0 if job.base_history is None else job.base_history.key.prefix_tokens
        ids = positions + base
        c, s = self.inverse_cos[ids], self.inverse_sin[ids]
        a, b = key[:, :64].split(32, -1)
        return torch.cat((a * c + b * s, b * c - a * s, key[:, 64:]), -1), value

    def _decoded(self, old, head, begin, end, plane):
        """Bounded reconstruction for probability replay, never an originals cache."""
        if isinstance(old, PagedHistoryLayer):
            pieces = []
            while begin < end:
                index, offset = divmod(begin, old.page_size)
                stop = min(end, (index + 1) * old.page_size)
                pieces.append(
                    self._decoded(
                        old.pages[index], head, offset, offset + stop - begin, plane
                    )
                )
                begin = stop
            return torch.cat(pieces)
        records = old.records[head, begin:end]
        word, scales = records[:, 0], records[:, 1]
        key = plane == "key"
        ids = (word & 65535) if key else ((word >> 16) & 65535)
        bits = (scales & 65535) if key else ((scales >> 16) & 65535)
        gamma = bits.to(torch.int16).view(torch.float16).float()
        bank = old.bank_k[head] if key else old.bank_v[head]
        if key:
            bank = self.bank.unpack_key(bank)
        result = bank[ids.long()] * gamma[:, None]
        refs = records[:, 2 if key else 3].long()
        if key:
            rows = old.k_bases[head] + refs.clamp_min(0)
            codes = old.k_codes[rows].index_select(1, self.key_bytes)
            ids = ((codes[..., None].int() >> self.shifts) & 3).reshape(-1, 256)
            values = self.centroids[ids.long()]
            residual = gpu_codec.hadamard(values) * (16 * old.k_scales[rows, None])
        else:
            rows = old.v_bases[head] + refs.clamp_min(0)
            residual = gpu_codec.unpack_gpu(old.v_codes[rows], "value", 2)
        return result + residual * (refs >= 0).float()[:, None]

    def _attention_key(self, job, native, old, head):
        # At most one head of K (64 MiB at 64K), inside encoder workspace.
        count = job.source_tokens
        base = 0 if old is None else old.prefix_tokens
        keys = torch.empty((count, 256), device=native.device, dtype=torch.float32)
        if old is not None:
            for begin in range(0, base, 256):
                end = min(begin + 256, base)
                key = self._decoded(old, head, begin, end, "key")
                c, s = self.inverse_cos[begin:end], self.inverse_sin[begin:end]
                denom = c.square() + s.square()
                c, s = c / denom, s / denom
                a, b = key[:, :64].split(32, -1)
                keys[begin:end] = torch.cat(
                    (a * c - b * s, b * c + a * s, key[:, 64:]), -1
                )
        for i, physical in enumerate(job.source_block_ids):
            begin = base + i * self.block_size
            end = min(begin + self.block_size, count)
            if begin >= end:
                break
            keys[begin:end].copy_(native[physical, head, : end - begin, :256])
        return keys

    def _moments(self, job, native, old, layer, head):
        keys = self._attention_key(job, native, old, head)
        q, y, pos = self.observations.samples(self.pending, layer, head, "prefill")
        if not pos or max(pos) >= len(keys):
            raise ValueError("prefill capture outside source")
        prefill = attention_moments(q, y, pos, keys, prefill=True)
        prompt_end = max(pos) + 1
        q, y, dpos = self.observations.samples(self.pending, layer, head, "decode")
        if dpos and max(dpos) >= len(keys):
            raise ValueError("decode capture outside source")
        decode = attention_moments(q, y, dpos, keys, prefill=False)
        prefix = job.descriptor.key.prefix_tokens
        if prefix > max((*pos, *dpos)) + 1:
            raise ValueError("published boundary exceeds sampled observation coverage")
        if prefix > prompt_end:
            prefill[:, prompt_end:prefix] = decode[:, prompt_end:prefix]
        base = 0 if old is None else old.prefix_tokens
        moments = prefill[:, base:prefix].clone()
        if (
            not torch.isfinite(moments).all()
            or (moments < 0).any()
            or moments[0].sum() <= 0
        ):
            raise ValueError("append research selection needs actual nonempty moments")
        return moments

    def _seed(self, name, job, native, moments, page_ids):
        slots = (
            self.bank.new_slots
            if isinstance(self.bank, CPUCodecBank)
            else tuple(range(self.bank.capacity))
        )
        count = len(slots)
        if moments.shape[-1] < count:
            raise ValueError("prefix shorter than anchor capacity")
        all_k = []
        all_v = []
        for head in range(4):
            ids = worker_choose(moments[head, 0].cpu(), count, int(0.7 * count), 27183)
            key, value = self._exact_positions(
                job, native, head, torch.tensor(ids, device=native.device), page_ids
            )

            def quant(rows, plane):
                return gpu_codec.unpack_gpu(
                    gpu_codec.pack_gpu(gpu_codec.quantize_gpu(rows, plane, 4), 4),
                    plane,
                    4,
                )

            all_k.append(self.bank.pack_key(quant(key, "key")))
            all_v.append(quant(value, "value"))
        ks, vs = torch.stack(all_k), torch.stack(all_v)
        if not torch.isfinite(ks).all() or not torch.isfinite(vs).all():
            raise ValueError("nonfinite research anchor payload")
        for index, slot in enumerate(slots):
            self.bank.stage(name, slot, ks[:, index], vs[:, index])

    def _packet(self, heads, old):
        added = heads[0]["stream"]["kp"].numel()
        base = 0 if old is None else old.prefix_tokens
        records = torch.empty(
            (4, base + added, 4), device=self.anchor.device, dtype=torch.int32
        )
        if old is not None:
            records[:, :base].copy_(old.records)
        keys: list[torch.Tensor] = []
        values: list[torch.Tensor] = []
        scales: list[torch.Tensor] = []
        kb: list[int] = []
        vb: list[int] = []
        for head, result in enumerate(heads):
            st, selected = result["stream"], result["selected_residual"]
            records[head, base:, 0] = st["kp"].int() | (st["vp"].int() << 16)
            records[head, base:, 1] = (st["kc"].view(torch.int16).int() & 65535) | (
                st["vc"].view(torch.int16).int() << 16
            )
            for col, plane, storage, bases, width in [
                (2, "k", keys, kb, 64),
                (3, "v", values, vb, 68),
            ]:
                bases.append(sum(len(t) for t in storage))
                old_count = 0
                if old is not None:
                    offsets = old.k_bases if plane == "k" else old.v_bases
                    data = old.k_codes if plane == "k" else old.v_codes
                    stop = offsets[head + 1] if head < 3 else len(data)
                    old_count = stop - offsets[head]
                    storage.append(data[offsets[head] : stop])
                    if plane == "k":
                        scales.append(old.k_scales[offsets[head] : stop])
                chosen = selected[plane]
                raw = chosen["raw"]
                records[head, base:, col] = -1
                records[head, base + chosen["positions"], col] = (
                    old_count
                    + torch.arange(len(raw), device=records.device, dtype=torch.int32)
                )
                if plane == "k":
                    codes = raw[:, :64].index_select(1, self.key_bytes)
                    norm = (
                        raw[:, 64:].contiguous().view(torch.float16).float().reshape(-1)
                    )
                    scales.append(norm * gpu_codec.key_inverse_gpu(raw) / 16)
                else:
                    codes = raw
                storage.append(codes)
                if old is None:
                    storage.append(
                        torch.zeros(
                            (1, width), device=records.device, dtype=torch.uint8
                        )
                    )
                    if plane == "k":
                        scales.append(torch.zeros(1, device=records.device))
        return (
            records,
            torch.cat(keys),
            torch.cat(values),
            torch.cat(scales),
            tuple(kb),
            tuple(vb),
        )

    def _encode(self, job, caches, base):
        if self.pending is None or self.pending.request_id != job.request_id:
            raise ValueError("research save requires observed native queries")
        prefix = job.descriptor.key.prefix_tokens
        old_end = 0 if base is None else job.base_history.key.prefix_tokens
        added = prefix - old_end
        if added != len(job.block_ids) * self.block_size or not job.source_block_ids:
            raise ValueError(
                "research append requires new whole pages and retained suffix"
            )
        page_ids = torch.tensor(
            job.block_ids, device=self.anchor.device, dtype=torch.long
        )
        budget = head_budget(
            [prefix], self.bank.capacity, apportion, target=self.target
        )
        host_bank = self.bank if isinstance(self.bank, CPUCodecBank) else None
        if host_bank is not None:
            host_bank.begin_encode(added)
        first = self.bank.size == 0
        layers: dict[str, ForgeHistoryLayer | PagedHistoryLayer] = {}
        summaries = []
        for layer, name in enumerate(self.layers):
            old = None if base is None else base[name]
            moments = torch.stack(
                [self._moments(job, caches[name], old, layer, h) for h in range(4)]
            )
            if first or (host_bank is not None and host_bank.new_slots):
                self._seed(name, job, caches[name], moments, page_ids)
            bk, bv = (
                host_bank.projection_bank(name)
                if host_bank is not None
                else self.bank.layers[name]
            )
            bk = self.bank.unpack_key(bk)
            old_k = 0 if old is None else old.correction_count(True)
            old_v = 0 if old is None else old.correction_count(False)
            qk = min(added, max(0, budget.key_quotas[0] - old_k))
            qv = min(added, max(0, budget.value_quotas[0] - old_v))
            heads = []
            for head in range(4):
                key_bank, value_bank = bk[head], bv[head]
                key_norm = key_bank.square().sum(-1).clamp_min(1e-20)
                value_norm = value_bank.square().sum(-1).clamp_min(1e-20)

                def fetch(begin, end, head=head, native=caches[name]):
                    return self._exact_positions(
                        job,
                        native,
                        head,
                        torch.arange(begin, end, device=native.device),
                        page_ids,
                    )

                def positions(ids, plane, head=head, native=caches[name]):
                    k, v = self._exact_positions(job, native, head, ids, page_ids)
                    return k if plane == "key" else v

                def pack(rows, plane, bits):
                    return gpu_codec.pack_gpu(
                        gpu_codec.quantize_gpu(rows, plane, bits), bits
                    )

                heads.append(
                    project_trigger(
                        row_tile=256
                        if self.encoder_backend == "reference"
                        else encoder.ENCODER_TILE,
                        prior={},
                        old_end=0,
                        new_end=added,
                        bank_k=key_bank,
                        bank_v=value_bank,
                        bank_k_norm=key_norm,
                        bank_v_norm=value_norm,
                        bank_version="append-only",
                        prior_bank_version="append-only",
                        fetch_exact=fetch,
                        projection=(
                            admission.projection
                            if self.encoder_backend == "reference"
                            else encoder.projection
                            if self.encoder_backend == "fused"
                            else partial(
                                admission.projection, chunk_size=encoder.GEMM_TILE
                            )
                        ),
                        pack_residual=pack,
                        fetch_positions=positions,
                        moments=dict(
                            zip(("mass", "w2", "qw2", "qoutw2"), moments[head])
                        ),
                        quota_k=qk,
                        quota_v=qv,
                    )
                )
            if host_bank is not None:
                for head in heads:
                    for field in ("kp", "vp"):
                        head["stream"][field] = host_bank.active_ids[
                            head["stream"][field].long()
                        ]
            records, kcodes, vcodes, kscale, kbases, vbases = self._packet(
                heads, None if self.paged_history else old
            )
            if (
                not torch.isfinite(kscale).all()
                or not torch.isfinite(
                    vcodes[:, 64:].contiguous().view(torch.float16)
                ).all()
            ):
                raise ValueError("nonfinite research correction payload")
            encoded = ForgeHistoryLayer(
                records,
                kcodes,
                vcodes,
                kscale,
                self.bank.layers[name][0],
                self.bank.layers[name][1],
                kbases,
                vbases,
            )
            layers[name] = encoded
            if self.paged_history:
                if old is not None and not isinstance(old, PagedHistoryLayer):
                    raise ValueError("cannot extend flat history in paged mode")
                if host_bank is not None and old is not None:
                    # CPU histories own immutable anchors. The temporary encoder
                    # mirror has identical old slots but a new allocation. Share
                    # old records/corrections while rebinding only bank metadata.
                    pages = tuple(
                        replace(page, bank_k=encoded.bank_k, bank_v=encoded.bank_v)
                        for page in old.pages
                    )
                    old = replace(
                        old,
                        pages=pages,
                        payloads=(old.table, encoded.bank_k, encoded.bank_v)
                        + tuple(t for page in pages for t in page.tensors[:4]),
                    )
                layers[name] = PagedHistoryLayer.append(
                    split_new_pages(encoded, self.block_size), old
                )
            totals = moments.sum((0, 2)).tolist()
            summaries.append(
                dict(
                    layer=name,
                    prefill_samples=len(self.pending.prefill),
                    decode_samples=len(self.pending.decode),
                    mass=totals[0],
                    moment_sums=dict(zip(("mass", "w2", "qw2", "qoutw2"), totals)),
                    new_key_quota=qk,
                    new_value_quota=qv,
                )
            )
        if host_bank is not None:
            host_bank.commit_encoded()
        elif first:
            self.bank.commit(self.bank.capacity)
        receipt = dict(
            encoder_backend=self.encoder_backend,
            encoder_tile=256
            if self.encoder_backend == "reference"
            else encoder.ENCODER_TILE,
            request_id=job.request_id,
            prefix_tokens=prefix,
            base_tokens=old_end,
            encoded_tokens=added,
            anchors=self.bank.size,
            bank_placement="cpu-authoritative"
            if host_bank is not None
            else "gpu-resident",
            layers=summaries,
            collector=self.observations.receipts.copy(),
            policy="append-only-research-per-token",
            producer="captured-query-background-replay",
            originals_archive=False,
            compressed_layout="paged" if self.paged_history else "flat",
            old_payload_bytes_copied=0 if self.paged_history else None,
            old_rows_reselected=0,
        )
        self.receipts.append(receipt)
        logger.info("RESEARCH_CODEC_RECEIPT %s", json.dumps(receipt))
        return layers
