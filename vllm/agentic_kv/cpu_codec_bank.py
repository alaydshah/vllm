# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""CPU-authoritative anchor ownership with a temporary encoder mirror.

Only the background save writer calls begin/commit. The publisher clones the
anchor leases it needs before finish_save drops producer ownership, after GPU
completion. Returned Forge layers must be serialized, not served from this
mutable encoder workspace. CPU payload encoding/decoding is caller-owned.
"""

from collections.abc import Callable, Mapping

import torch

from vllm.agentic_kv.append_only_bank import AppendOnlyBank
from vllm.agentic_kv.cpu_bank import AnchorAdmission, CPUAnchorBank
from vllm.agentic_kv.cpu_cache import PayloadLease

LayerAnchors = Mapping[str, tuple[torch.Tensor, torch.Tensor]]
RestoreAnchors = Callable[[Mapping[int, PayloadLease], LayerAnchors], None]
SerializeAnchors = Callable[[LayerAnchors, tuple[int, ...]], Mapping[int, bytes]]


class CPUCodecBank(AppendOnlyBank):
    """Pin live CPU IDs, reserve new IDs and fit only against active anchors."""

    def __init__(
        self,
        layers: tuple[str, ...],
        capacity: int,
        device: torch.device,
        cpu_bank: CPUAnchorBank,
        *,
        restore_anchors: RestoreAnchors,
        serialize_anchors: SerializeAnchors,
        admit_per_save: int = 24,
    ) -> None:
        if cpu_bank.capacity != capacity or admit_per_save <= 0:
            raise ValueError("CPU codec bank geometry does not match anchor storage")
        super().__init__(layers, capacity, device)
        self.layer_names = layers
        self.device = device
        self.cpu_bank = cpu_bank
        self.restore_anchors = restore_anchors
        self.serialize_anchors = serialize_anchors
        self.admit_per_save = admit_per_save
        self.layers = {}
        self._pins: dict[int, PayloadLease] = {}
        self._admissions: dict[int, AnchorAdmission] = {}
        self._written: set[tuple[str, int]] = set()
        self._encoding = False
        self._committed = False
        self._has_committed = False
        self.active_ids = torch.empty(0, dtype=torch.long, device=device)
        self.new_slots: tuple[int, ...] = ()

    def begin_encode(self, added_tokens: int) -> None:
        """Reserve before encoding; runs off the model's critical path.

        If this raises after any asynchronous copy was submitted, end_encode
        still belongs after that stream's completion fence, never in an eager
        exception handler that could recycle a transfer's source bytes.
        """
        if self._encoding or added_tokens <= 0:
            raise ValueError("CPU bank already encoding or has no new rows")
        self._encoding = True
        self._committed = False
        self._pins = self.cpu_bank.snapshot()
        limit = min(
            added_tokens,
            self.capacity
            if not self._pins and not self._has_committed
            else self.admit_per_save,
        )
        for _ in range(limit):
            admission = self.cpu_bank.reserve()
            if admission is None:
                break
            self._admissions[admission.slot] = admission
        self.new_slots = tuple(sorted(self._admissions))
        active = tuple(sorted((*self._pins, *self._admissions)))
        if not active:
            raise ValueError("no CPU anchor capacity available for this save")
        self.size = len(active)
        self.active_ids = torch.tensor(active, device=self.device, dtype=torch.long)
        shape = (4, self.capacity, 256)
        self.layers = {
            name: (
                torch.empty(shape, device=self.device, dtype=torch.float32),
                torch.empty(shape, device=self.device, dtype=torch.float32),
            )
            for name in self.layer_names
        }
        self.restore_anchors(self._pins, self.layers)

    def stage(
        self, name: str, slot: int, key: torch.Tensor, value: torch.Tensor
    ) -> None:
        if (
            not self._encoding
            or self._committed
            or slot not in self._admissions
            or name not in self.layers
            or (name, slot) in self._written
            or key.shape != (4, 256)
            or value.shape != key.shape
        ):
            raise ValueError("anchor write does not own an unused CPU admission")
        keys, values = self.layers[name]
        keys[:, slot].copy_(key)
        values[:, slot].copy_(value)
        self._written.add((name, slot))

    def projection_bank(self, name: str) -> tuple[torch.Tensor, torch.Tensor]:
        if not self._encoding or any(
            (name, slot) not in self._written for slot in self.new_slots
        ):
            raise ValueError("projection requires all new anchors for this layer")
        key, value = self.layers[name]
        return key.index_select(1, self.active_ids), value.index_select(
            1, self.active_ids
        )

    def commit_encoded(self) -> None:
        """Publish reserved CPU anchors only after every layer is initialized."""
        if (
            not self._encoding
            or self._committed
            or len(self._written) != len(self.layer_names) * len(self.new_slots)
        ):
            raise ValueError("CPU anchor commit is incomplete or duplicated")
        payloads = self.serialize_anchors(self.layers, self.new_slots)
        if set(payloads) != set(self.new_slots) or any(
            type(data) is not bytes or len(data) != self.cpu_bank.anchor_bytes
            for data in payloads.values()
        ):
            raise ValueError(
                "CPU anchor serializer returned invalid fixed-size payloads"
            )
        for slot in self.new_slots:
            self._pins[slot] = self._admissions[slot].commit(payloads[slot])
        self._committed = True
        self._has_committed = True

    def anchor_leases(self) -> dict[int, PayloadLease]:
        """Clone publisher ownership; release unused clones after linking pages."""
        if not self._committed:
            raise ValueError("CPU anchors are not committed")
        return {slot: lease.clone() for slot, lease in self._pins.items()}

    def end_encode(self) -> None:
        """Release producer holds after GPU completion and CPU publication/abort."""
        if not self._encoding:
            return
        for admission in self._admissions.values():
            admission.close()
        for lease in self._pins.values():
            lease.release()
        self._pins.clear()
        self._admissions.clear()
        self._written.clear()
        self.layers = {}
        self.new_slots = ()
        self.active_ids = torch.empty(0, dtype=torch.long, device=self.device)
        self._encoding = False
        self._committed = False
