# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

"""Bounded two-bit reference encoder for the existing Forge residual format."""

from collections.abc import Mapping

import torch

from vllm.agentic_kv.attention.plans import ForgeHistoryLayer
from vllm.agentic_kv.save import SaveJob

_OUTER = 0.09434740990400314
_INNER = 0.028285745531320572


def build_decode_lookup(device: torch.device) -> torch.Tensor:
    """Expand packed bytes; apply the first two Hadamard stages to K."""
    shifts = torch.arange(4) * 2
    codes = (torch.arange(256)[:, None] >> shifts) & 3
    centroids = torch.tensor([-_OUTER, -_INNER, _INNER, _OUTER], dtype=torch.float64)
    a, b, c, d = centroids[codes].unbind(-1)
    keys = torch.stack((a + b + c + d, a - b + c - d, a + b - c - d, a - b - c + d), -1)
    return torch.cat((keys, codes), dim=0).to(device=device, dtype=torch.float32)


class ResidualCodec:
    """Store native KV as residual rows against zero anchors, one page at a time.

    This bring-up codec supplies real model histories through the SaveCodec
    interface. It does not require a trained bank or select shared anchors.
    """

    def __init__(
        self,
        layers: tuple[str, ...],
        cos: torch.Tensor,
        sin: torch.Tensor,
        block_size: int,
    ) -> None:
        self.layers = layers
        self.block_size = block_size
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
        # Each head has a 16-byte record and 64 + 68 + 4 bytes of residuals per
        # token. Conservatively charge even the zero anchors shared by layers.
        return len(self.layers) * (4 * prefix_tokens * 152 + 8192)

    def _pack(self, codes: torch.Tensor) -> torch.Tensor:
        groups = codes.reshape(-1, 64, 4)
        return (groups << self.shifts).sum(-1).to(torch.uint8)

    def _encode_key(
        self, key: torch.Tensor, positions: slice
    ) -> tuple[torch.Tensor, torch.Tensor]:
        key = key.float()
        first, second = key[..., :64].split(32, dim=-1)
        cos = self.inverse_cos[positions]
        sin = self.inverse_sin[positions]
        key = torch.cat(
            (first * cos + second * sin, second * cos - first * sin, key[..., 64:]),
            dim=-1,
        ).reshape(-1, 256)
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

    def encode(
        self, job: SaveJob, caches: Mapping[str, torch.Tensor]
    ) -> Mapping[str, ForgeHistoryLayer] | None:
        prefix = job.descriptor.key.prefix_tokens
        if (
            caches.keys() != set(self.layers)
            or job.descriptor.block_size != self.block_size
            or prefix > len(self.inverse_cos)
        ):
            raise ValueError("native pages do not match the Forge residual encoder")
        result = {}
        valid = torch.ones((), dtype=torch.bool, device=self.anchor.device)
        bases = (0, prefix, 2 * prefix, 3 * prefix)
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
            for logical, physical in enumerate(job.block_ids):
                start = logical * self.block_size
                positions = slice(start, start + self.block_size)
                key, value = native[physical].split(256, dim=-1)
                codes, scale = self._encode_key(key, positions)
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
            result[name] = ForgeHistoryLayer(
                records,
                key_codes.view(-1, 64),
                value_codes.view(-1, 68),
                scales.view(-1),
                self.anchor,
                self.anchor,
                bases,
                bases,
            )
        return result if valid.item() else None
