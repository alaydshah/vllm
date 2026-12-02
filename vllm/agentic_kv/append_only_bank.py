# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

"""Fixed-address Forge anchor storage owned by one asynchronous save writer."""

import torch

MAX_ANCHORS = 1 << 16


class AppendOnlyBank:
    """Each slot holds one K and V anchor per layer and KV head.

    The writer can fill slots above the committed frontier. Readers retain the
    full backing allocation and address only IDs assigned to their records.
    """

    def __init__(
        self, layers: tuple[str, ...], capacity: int, device: torch.device
    ) -> None:
        if type(capacity) is not int or not 1 <= capacity <= MAX_ANCHORS:
            raise ValueError("Forge anchor capacity must be in [1, 65536]")
        self.capacity = capacity
        self.size = 0
        shape = (4, capacity, 256)
        self.layers = {
            name: tuple(
                torch.empty(shape, device=device, dtype=torch.float32) for _ in range(2)
            )
            for name in layers
        }
        order: list[int] = []
        signs: list[int] = []
        for lane in range(64):
            dim = ((lane >> 4) & 1) | ((lane & 7) << 2) | ((lane & 32) << 1)
            dim |= (lane & 8) << 4
            order.extend(dim + offset for offset in (0, 32, 2, 34))
            signs.extend([-1 if (lane & 0xB).bit_count() % 2 else 1] * 4)
        self.key_order = torch.tensor(order, device=device)
        self.key_inverse_order = self.key_order.argsort()
        self.key_sign = torch.tensor(signs, device=device)

    def pack_key(self, key: torch.Tensor) -> torch.Tensor:
        return key.index_select(-1, self.key_order) * self.key_sign

    def unpack_key(self, key: torch.Tensor) -> torch.Tensor:
        return (key * self.key_sign).index_select(-1, self.key_inverse_order)

    def stage(
        self, name: str, slot: int, key: torch.Tensor, value: torch.Tensor
    ) -> None:
        if not self.size <= slot < self.capacity:
            raise ValueError("cannot write a committed or out-of-range anchor")
        keys, values = self.layers[name]
        keys[:, slot].copy_(key)
        values[:, slot].copy_(value)

    def commit(self, size: int) -> None:
        if not self.size <= size <= self.capacity:
            raise ValueError("invalid append-only bank frontier")
        self.size = size
