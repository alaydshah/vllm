# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Original quota allocation and top-score / seeded-random selection."""

import math


def apportion(weights, capacities, count):
    """Largest-remainder apportionment of ``count`` slots with per-group caps.

    Args:
        weights: non-negative finite numbers, one per group (if they are all
            zero among unsaturated groups, groups are weighted equally).
        capacities: maximum quota per group.
        count: total to distribute; must be <= sum(capacities).

    Returns:
        list of int quotas with ``sum == count`` and ``quota[i] <=
        capacities[i]``.

    Each pass gives every unsaturated group ``floor(ideal)`` of the remaining
    slots (clipped to its capacity) and then hands out single slots in order
    of largest fractional remainder (ties: lower index first); passes repeat
    until all slots are placed.
    """
    assert len(weights) == len(capacities) and count <= sum(capacities)
    assert all(math.isfinite(w) and w >= 0 for w in weights)
    quota = [0] * len(weights)
    # Largest remainder, with redistribution when a candidate pool saturates.
    while sum(quota) < count:
        active = [i for i, c in enumerate(capacities) if quota[i] < c]
        total = sum(weights[i] for i in active)
        mass = {i: weights[i] if total > 0 else 1.0 for i in active}
        total = sum(mass.values())
        remaining = count - sum(quota)
        ideal = {i: remaining * mass[i] / total for i in active}
        for i in active:
            quota[i] += min(capacities[i] - quota[i], int(ideal[i]))
        for i in sorted(active, key=lambda i: (-(ideal[i] - int(ideal[i])), i)):
            if sum(quota) == count:
                break
            if quota[i] < capacities[i]:
                quota[i] += 1
    assert sum(quota) == count and all(q <= c for q, c in zip(quota, capacities))
    return quota


def worker_choose(scores, count, scored, seed):
    """Pick ``count`` indices: the ``scored`` highest scores plus seeded random others.

    Args:
        scores: 1-D tensor of scores (any device).
        count: total number of picks (<= len(scores)).
        scored: how many of them are the top-scoring items (<= count).
        seed: seed for the CPU ``torch.Generator`` used for the random part.

    Returns:
        list of int indices: top-``scored`` indices (topk order) followed by
        ``count - scored`` random indices drawn without replacement from the
        rest.
    """
    import torch

    assert 0 <= scored <= count <= len(scores)
    top = torch.topk(scores, scored).indices.cpu().tolist()
    available = torch.ones(len(scores), dtype=torch.bool)
    available[top] = False
    available = torch.where(available)[0]
    generator = torch.Generator().manual_seed(seed)
    random = available[
        torch.randperm(len(available), generator=generator)[: count - scored]
    ].tolist()
    return top + random
