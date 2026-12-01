# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

"""A conservative scale-only encoder for a frozen single-anchor Forge bank."""

from collections.abc import Mapping

import torch

from vllm.agentic_kv.attention.plans import ForgeHistoryLayer
from vllm.agentic_kv.save import SaveJob

# Match Forge's log2 scoring and packed K coordinates.
_SCORE_SCALE = 0.0625 * 1.4426950408889634


class FrozenAnchorCodec:
    """Fit FP16 scales, with an error gate for every saved K and V row.

    One caller-owned, natural-layout pre-RoPE K anchor and V anchor per layer
    and KV head. Workspace is reused one page at a time on the save stream.
    """

    def __init__(
        self,
        anchors: Mapping[str, tuple[torch.Tensor, torch.Tensor]],
        rotary: torch.Tensor,
        block_size: int,
        *,
        max_relative_error: float,
    ) -> None:
        if (
            not anchors
            or block_size <= 0
            or not 0 <= max_relative_error < 1
            or rotary.ndim != 2
            or rotary.shape[1] != 68
            or rotary.dtype != torch.float32
            or not rotary.is_cuda
            or any(
                anchor.shape != (4, 256)
                or anchor.dtype != torch.float32
                or anchor.device != rotary.device
                for pair in anchors.values()
                for anchor in pair
            )
        ):
            raise ValueError("invalid frozen Forge bank or save workspace")
        self.block_size = block_size
        self.error_squared = max_relative_error**2
        device = rotary.device
        self.anchors = {
            name: (
                key.detach().clone(memory_format=torch.contiguous_format),
                value.detach().clone(memory_format=torch.contiguous_format),
            )
            for name, (key, value) in anchors.items()
        }
        permutation: list[int] = []
        signs: list[int] = []
        for lane in range(64):
            dim = ((lane >> 4) & 1) | ((lane & 7) << 2) | ((lane & 32) << 1)
            dim |= (lane & 8) << 4
            permutation.extend(dim + offset for offset in (0, 32, 2, 34))
            signs.extend([-1 if (lane & 0xB).bit_count() % 2 else 1] * 4)
        order = torch.tensor(permutation, device=device)
        sign = torch.tensor(signs, device=device)
        self.packed_keys = {
            name: (key.index_select(-1, order) * sign).unsqueeze(1)
            for name, (key, _) in self.anchors.items()
        }
        cos_columns = [0] * 32
        sin_columns = [0] * 32
        for rank in range(16):
            dim = (rank >> 3) | ((rank & 7) << 2)
            cos_columns[dim] = 4 * rank
            cos_columns[dim + 2] = 4 * rank + 1
            sin_columns[dim] = 4 * rank + 2
            sin_columns[dim + 2] = 4 * rank + 3
        cos = rotary[:, cos_columns]
        sin = rotary[:, sin_columns]
        inverse = _SCORE_SCALE / (cos.square() + sin.square())
        self.inverse_cos = cos * inverse
        self.inverse_sin = sin * inverse
        self.page = torch.empty(
            (4, block_size, 256), device=device, dtype=torch.float32
        )
        self.work = torch.empty_like(self.page)
        self.k_codes = torch.zeros((1, 64), dtype=torch.uint8, device=device)
        self.v_codes = torch.zeros((1, 68), dtype=torch.uint8, device=device)
        self.k_scales = torch.zeros(1, dtype=torch.float32, device=device)

    def candidate_bytes(self, prefix_tokens: int) -> int:
        return len(self.anchors) * (64 * prefix_tokens + 8192 + 64 + 68 + 4)

    def _fit(self, anchor: torch.Tensor, good: torch.Tensor) -> torch.Tensor:
        anchor = anchor[:, None, :]
        self.work.copy_(self.page).mul_(anchor)
        scale = self.work.sum(-1) / anchor.square().sum(-1).clamp_min(1e-30)
        scale = scale.to(torch.float16)
        self.work.copy_(self.page).addcmul_(anchor, scale.unsqueeze(-1), value=-1)
        error = self.work.square_().sum(-1)
        reference = self.page.square_().sum(-1)
        good.logical_and_(
            (
                torch.isfinite(reference)
                & torch.isfinite(error)
                & (error <= self.error_squared * reference)
            ).all()
        )
        return scale.view(torch.int16).to(torch.int32) & 0xFFFF

    def encode(
        self, job: SaveJob, caches: Mapping[str, torch.Tensor]
    ) -> Mapping[str, ForgeHistoryLayer] | None:
        prefix = job.descriptor.key.prefix_tokens
        if (
            caches.keys() != self.anchors.keys()
            or job.descriptor.block_size != self.block_size
            or prefix > len(self.inverse_cos)
        ):
            raise ValueError("native pages do not match the frozen Forge encoder")
        result = {}
        good = torch.ones((), dtype=torch.bool, device=self.page.device)
        for name, native in caches.items():
            bank_k, bank_v = self.anchors[name]
            records = torch.full(
                (4, prefix, 4), -1, dtype=torch.int32, device=native.device
            )
            records[..., 0].zero_()
            for logical, physical in enumerate(job.block_ids):
                start = logical * self.block_size
                positions = slice(start, start + self.block_size)
                key, value = native[physical].split(256, dim=-1)
                self.page.copy_(key)
                first, second = self.page[..., :64].split(32, dim=-1)
                cos = self.inverse_cos[positions]
                sin = self.inverse_sin[positions]
                rotated_first = first * cos + second * sin
                second.copy_(second * cos - first * sin)
                first.copy_(rotated_first)
                k_scale = self._fit(bank_k, good)
                self.page.copy_(value)
                v_scale = self._fit(bank_v, good)
                records[:, positions, 1] = k_scale | (v_scale << 16)
            result[name] = ForgeHistoryLayer(
                records,
                self.k_codes,
                self.v_codes,
                self.k_scales,
                self.packed_keys[name],
                bank_v.unsqueeze(1),
                (0,) * 4,
                (0,) * 4,
            )
        # The encoder thread owns this wait. A rejected candidate stays private.
        return result if good.item() else None
