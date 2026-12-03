# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

"""Bounded two-bit reference encoder for the existing Forge residual format."""

from collections.abc import Mapping
from typing import TYPE_CHECKING

import torch

from vllm.agentic_kv.attention.plans import ForgeHistoryLayer
from vllm.agentic_kv.save import SaveJob
from vllm.logger import init_logger

if TYPE_CHECKING:
    from vllm.agentic_kv.append_only_bank import AppendOnlyBank

_OUTER = 0.09434740990400314
_INNER = 0.028285745531320572
logger = init_logger(__name__)


def residual_candidate_bytes(layers: int, prefix: int, bank_capacity: int) -> int:
    # 16-byte record and 64 + 68 + 4 residual bytes per head and token.
    # Charge the full bank conservatively for each catalog entry.
    return layers * (4 * prefix * 152 + 8192 * bank_capacity)


def build_decode_lookup(device: torch.device) -> torch.Tensor:
    """Expand packed bytes; apply the first two Hadamard stages to K."""
    shifts = torch.arange(4) * 2
    codes = (torch.arange(256)[:, None] >> shifts) & 3
    centroids = torch.tensor([-_OUTER, -_INNER, _INNER, _OUTER], dtype=torch.float64)
    a, b, c, d = centroids[codes].unbind(-1)
    keys = torch.stack((a + b + c + d, a - b + c - d, a + b - c - d, a - b - c + d), -1)
    return torch.cat((keys, codes), dim=0).to(device=device, dtype=torch.float32)


class ResidualCodec:
    """Encode whole native pages into Forge records and two-bit residuals."""

    def __init__(
        self,
        layers: tuple[str, ...],
        cos: torch.Tensor,
        sin: torch.Tensor,
        block_size: int,
        *,
        bank: "AppendOnlyBank | None" = None,
    ) -> None:
        self.layers = layers
        self.block_size = block_size
        self.bank = bank
        inverse = (cos.square() + sin.square()).reciprocal()
        self.inverse_cos = cos * inverse
        self.inverse_sin = sin * inverse
        device = cos.device
        self.centroids = torch.tensor([-_OUTER, -_INNER, _INNER, _OUTER], device=device)
        self.boundaries = (self.centroids[:-1] + self.centroids[1:]) / 2
        lanes = torch.arange(64, device=device)
        self.key_bytes = (lanes & ~0x28) | ((lanes & 8) << 2) | ((lanes & 32) >> 2)
        self.shifts = torch.arange(4, device=device, dtype=torch.int32) * 2
        self.indices = torch.arange(block_size, device=device, dtype=torch.int32)
        self.anchor = torch.zeros((4, 1, 256), device=device, dtype=torch.float32)

    def candidate_bytes(self, prefix_tokens: int) -> int:
        return residual_candidate_bytes(
            len(self.layers), prefix_tokens, self.bank.capacity if self.bank else 1
        )

    def _pack(self, codes: torch.Tensor) -> torch.Tensor:
        groups = codes.reshape(-1, 64, 4)
        return (groups << self.shifts).sum(-1).to(torch.uint8)

    def _unrotate_key(self, key: torch.Tensor, positions: slice) -> torch.Tensor:
        key = key.float()
        first, second = key[..., :64].split(32, dim=-1)
        cos = self.inverse_cos[positions]
        sin = self.inverse_sin[positions]
        return torch.cat(
            (first * cos + second * sin, second * cos - first * sin, key[..., 64:]),
            dim=-1,
        )

    def _encode_key(self, key: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        key = key.reshape(-1, 256)
        norm = key.norm(dim=-1, keepdim=True)
        transformed = key / (norm.clamp_min(1e-8) * 16)
        # The original encoder uses an orthonormal Walsh-Hadamard transform.
        # Normalization is included above so each butterfly is a sum/difference.
        for width in (1, 2, 4, 8, 16, 32, 64, 128):
            left, right = transformed.reshape(-1, 2, width).unbind(1)
            transformed = torch.stack((left + right, left - right), dim=1)
        codes = torch.bucketize(
            transformed.reshape(-1, 256), self.boundaries, right=True
        )
        code_norm = self.centroids[codes].norm(dim=-1)
        scale = norm.squeeze(-1) / (16 * code_norm)
        return self._pack(codes).index_select(1, self.key_bytes), scale

    def _encode_value(self, value: torch.Tensor) -> torch.Tensor:
        value = value.float().reshape(-1, 256)
        minimum = value.amin(-1, keepdim=True)
        scale = ((value.amax(-1, keepdim=True) - minimum) / 3).clamp_min(1e-8)
        codes = ((value - minimum) / scale + 0.5).floor().clamp_(0, 3).int()
        header = torch.cat((scale, minimum), dim=-1).half().view(torch.uint8)
        return torch.cat((self._pack(codes), header), dim=-1)

    @staticmethod
    def _project(rows: torch.Tensor, anchors: torch.Tensor):
        # Source projection chooses the basis explaining the most row energy.
        dots = rows @ anchors.transpose(-1, -2)
        norm = anchors.square().sum(-1).clamp_min_(1e-20)
        ids = (dots.square() / norm[:, None, :]).argmax(-1)
        scale = (
            dots.gather(-1, ids[..., None]).squeeze(-1) / norm.gather(1, ids)
        ).half()
        basis = anchors.gather(1, ids[..., None].expand_as(rows))
        return rows - basis * scale[..., None], ids.to(torch.int32), scale

    def _fit_bank(self, name, slot, key, value, records, valid):
        bank = self.bank
        assert bank is not None
        key = bank.pack_key(key)
        value = value.float()
        if slot < bank.capacity:
            # One candidate per head and plane. The page mean is a simple
            # seed policy; selection itself is per token against all anchors.
            bank.stage(name, slot, key.mean(dim=1), value.mean(dim=1))
        bank_k, bank_v = bank.layers[name]
        active = min(slot + 1, bank.capacity)
        key, k_ids, k_scale = self._project(key, bank_k[:, :active])
        value, v_ids, v_scale = self._project(value, bank_v[:, :active])
        records[..., 0] = k_ids | (v_ids << 16)
        records[..., 1] = (k_scale.view(torch.int16).int() & 0xFFFF) | (
            v_scale.view(torch.int16).int() << 16
        )
        valid.logical_and_(
            torch.isfinite(k_scale).all() & torch.isfinite(v_scale).all()
        )
        return bank.unpack_key(key), value

    def encode(
        self, job: SaveJob, caches: Mapping[str, torch.Tensor]
    ) -> Mapping[str, ForgeHistoryLayer] | None:
        return self._encode(job, caches, None)

    def extend(
        self,
        job: SaveJob,
        caches: Mapping[str, torch.Tensor],
        base: Mapping[str, ForgeHistoryLayer],
    ) -> Mapping[str, ForgeHistoryLayer] | None:
        return self._encode(job, caches, base)

    def _copy_prefix(self, old, records, key_codes, value_codes, scales):
        """Copy this codec's compressed streams without decoding or gathering."""
        prefix = old.records.shape[1]
        bases = (0, prefix, 2 * prefix, 3 * prefix)
        if (
            old.k_bases != bases
            or old.v_bases != bases
            or old.k_codes.shape != (4 * prefix, 64)
            or old.v_codes.shape != (4 * prefix, 68)
            or old.k_scales.shape != (4 * prefix,)
        ):
            raise ValueError("base history is not in this codec's append format")
        records[:, :prefix].copy_(old.records)
        key_codes[:, :prefix].copy_(old.k_codes.view(4, prefix, 64))
        value_codes[:, :prefix].copy_(old.v_codes.view(4, prefix, 68))
        scales[:, :prefix].copy_(old.k_scales.view(4, prefix))

    def _encode(self, job, caches, base):
        prefix = job.descriptor.key.prefix_tokens
        old_prefix = job.base_history.key.prefix_tokens if job.base_history else 0
        if (
            caches.keys() != set(self.layers)
            or job.descriptor.block_size != self.block_size
            or prefix > len(self.inverse_cos)
            or bool(old_prefix) != (base is not None)
            or prefix - old_prefix != len(job.block_ids) * self.block_size
        ):
            raise ValueError("native pages do not match the Forge residual encoder")
        result = {}
        valid = torch.ones((), dtype=torch.bool, device=self.anchor.device)
        bases = (0, prefix, 2 * prefix, 3 * prefix)
        first_slot = self.bank.size if self.bank is not None else 0
        for name in self.layers:
            native = caches[name]
            records = torch.zeros(
                (4, prefix, 4), dtype=torch.int32, device=native.device
            )
            key_codes = torch.empty(
                (4, prefix, 64), dtype=torch.uint8, device=native.device
            )
            value_codes = torch.empty(
                (4, prefix, 68), dtype=torch.uint8, device=native.device
            )
            scales = torch.empty((4, prefix), dtype=torch.float32, device=native.device)
            if base is not None:
                old = base[name]
                banks = (
                    self.bank.layers[name] if self.bank else (self.anchor, self.anchor)
                )
                if old.records.shape[1] != old_prefix or any(
                    previous.data_ptr() != current.data_ptr()
                    for previous, current in zip((old.bank_k, old.bank_v), banks)
                ):
                    raise ValueError("cannot append across different anchor banks")
                self._copy_prefix(old, records, key_codes, value_codes, scales)
            for logical, physical in enumerate(job.block_ids):
                start = old_prefix + logical * self.block_size
                positions = slice(start, start + self.block_size)
                key, value = native[physical].split(256, dim=-1)
                key = self._unrotate_key(key, positions)
                if self.bank is not None:
                    key, value = self._fit_bank(
                        name,
                        first_slot + logical,
                        key,
                        value,
                        records[:, positions],
                        valid,
                    )
                codes, scale = self._encode_key(key)
                values = self._encode_value(value)
                valid.logical_and_(torch.isfinite(scale).all())
                valid.logical_and_(
                    torch.isfinite(
                        values[:, 64:].contiguous().view(torch.float16)
                    ).all()
                )
                key_codes[:, positions] = codes.view(4, self.block_size, 64)
                value_codes[:, positions] = values.view(4, self.block_size, 68)
                scales[:, positions] = scale.view(4, self.block_size)
                records[:, positions, 2:] = (self.indices + start)[None, :, None]
            bank_k, bank_v = (
                self.bank.layers[name]
                if self.bank is not None
                else (self.anchor, self.anchor)
            )
            result[name] = ForgeHistoryLayer(
                records,
                key_codes.view(-1, 64),
                value_codes.view(-1, 68),
                scales.view(-1),
                bank_k,
                bank_v,
                bases,
                bases,
            )
        if not valid.item():
            return None
        if self.bank is not None:
            self.bank.commit(min(first_slot + len(job.block_ids), self.bank.capacity))
            logger.debug(
                "Agentic KV bank encoded request=%s anchors=%d capacity=%d",
                job.request_id,
                self.bank.size,
                self.bank.capacity,
            )
        return result
