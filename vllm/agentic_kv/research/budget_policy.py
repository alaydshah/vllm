# SPDX-License-Identifier: Apache-2.0
# ruff: noqa: E501
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Byte-budget competition between 4-bit anchors and 2-bit residual rows.

The objective uses the existing codec utility surrogate, not measured PPL.
Every candidate is charged its full 270 bytes before residual apportionment.
There is no round-based ceiling. Parent representation permits at most 65535
entries. Admission of a bigger bank still needs the large-bank kernel gates.

Purpose
-------
For one (layer, KV head), all owners share a single compressed-byte budget
equal to 1/10 of their BF16 K+V bytes (the "10x" target). Bank anchors (4-bit
K and V vectors, 270 B each) and per-token 2-bit residual rows (66 B for K,
68 B for V) compete for that budget. :func:`head_budget` charges the fixed
costs first and gives the rest to residual rows, split across owners in
proportion to their token counts.

Budget formula (bytes, per (layer, head)), with ``ends[w]`` = number of
compressed tokens of owner ``w`` (its BF16 tail of 32 tokens excluded)::

    cap  = ((sum(end_w + 32) * 4 * 1024) // target - 16) // 4
           # 1024 B = BF16 K (256*2) + V (256*2) per token per head.
           # Computed for 4 heads then divided by 4 -> ~1/target of BF16 bytes.
    base = 16                       # per-head header
         + anchors * 270            # 4-bit bank entries
         + reserved_bank_bytes      # other retained bank versions (linear policy)
         + n_owners * (12 + 32*1024) # per-owner header + 32-token BF16 tail
         + sum(end_w) * 10          # per-token record (parents, gammas, ...)
    residual rows: n_k * 66 + n_v * 68 <= cap - base

:func:`utility_loss` and :func:`choose_growth` implement an alternative
"marginal utility" growth rule (``shared10x_marginal_utility_v1``) that picks
how many of up to 24 proposed anchors to accept. It is used by
``budget_growth.evaluate_proposal``.

Pipeline position: bank policy (called from the background bank builder).

Invariants: pure arithmetic plus small GPU reductions in ``utility_loss``
(``float(loss)`` syncs the GPU; it is only called from background builders).

Status: ``head_budget`` and ``BudgetInfeasible`` are on the production path
(``DynamicBankManager`` with the default ``linear_event_fast`` policy).
``utility_loss`` / ``choose_growth`` are only reached through
``budget_growth.evaluate_proposal``, which the production manager uses only
when ``KV_REGRESSION_POLICY`` is neither ``linear_event_fast`` nor
``old_round_table`` (and which the legacy ``PagedBankManager`` always uses).
"""

from dataclasses import dataclass

import torch


class BudgetInfeasible(MemoryError):
    """Fixed costs (header, bank, retained banks, tails, token records) exceed the cap.

    The background builder treats this as an ordinary "do not publish" decision
    (see ``DynamicBankManager._build``), not as a failure.
    """

    pass


# Bytes per bank entry per KV head (4-bit packed K and V anchor vectors plus metadata).
ENTRY_BYTES = 270
# Parent anchor ids are stored as u16, so a bank may hold at most 65535 entries.
MAX_ENTRIES = 65535
# At most 24 new anchors may be added in one bank-build event.
MAX_ADDITIONS = 24


@dataclass(frozen=True)
class Budget:
    """Result of :func:`head_budget` for one (layer, KV head).

    Attributes:
        cap: total byte budget.
        base: fixed bytes (header, anchors, retained banks, tails, token records).
        used: ``base + 66 * sum(key_quotas) + 68 * sum(value_quotas)``.
        key_quotas: per-owner number of tokens that get a 2-bit K residual row.
        value_quotas: per-owner number of tokens that get a 2-bit V residual row.
    """

    cap: int
    base: int
    used: int
    key_quotas: tuple
    value_quotas: tuple


def head_budget(ends, anchors, apportion, target=10, *, reserved_bank_bytes=0):
    """Split one (layer, head) byte budget between the bank and residual rows.

    Args:
        ends: list of per-owner compressed token counts (BF16 tail excluded).
        anchors: number of entries in the bank being charged (1..65535).
        apportion: largest-remainder apportionment function
            (``allocation.apportion``).
        target: compression ratio versus BF16 (default 10).
        reserved_bank_bytes: bytes of other retained bank versions to charge
            (non-negative ``int``; see ``linear_bank_policy.reserved_bytes``).

    Returns:
        A :class:`Budget`. Residual quotas are apportioned across owners in
        proportion to ``ends``.

    Raises:
        ValueError: invalid geometry or retained-bank charge.
        BudgetInfeasible: fixed costs alone exceed the cap.
    """
    if not ends or min(ends) < 0 or not 0 < anchors <= MAX_ENTRIES:
        raise ValueError("invalid bank/source geometry")
    total = sum(ends)
    # ~ (total tokens incl. 32-token tails) * 1024 B / target, per head.
    cap = ((sum(n + 32 for n in ends) * 4 * 1024) // target - 16) // 4
    if type(reserved_bank_bytes) is not int or reserved_bank_bytes < 0:
        raise ValueError("invalid retained bank charge")
    # 16 B header + 270 B/anchor + retained banks + per owner (12 B header +
    # 32-token BF16 tail at 1024 B/token) + 10 B per compressed token record.
    base = (
        16
        + anchors * ENTRY_BYTES
        + reserved_bank_bytes
        + len(ends) * (12 + 32 * 1024)
        + total * 10
    )
    if base > cap:
        raise BudgetInfeasible("bank/window exceed shared compression budget")
    # 134 = 66 (K residual row) + 68 (V residual row): give K and V the same
    # number of rows, then one extra V row if the leftover still fits 68 B.
    nk = min(total, (cap - base) // 134)
    nv = min(total, nk + int(cap - base - nk * 134 >= 68 and nk < total))
    used = base + 66 * nk + 68 * nv
    return Budget(
        cap,
        base,
        used,
        tuple(apportion(ends, ends, nk)),
        tuple(apportion(ends, ends, nv)),
    )


def utility_loss(errors_k, errors_v, moments, value_norms, budget):
    """Weighted uncorrected projection error after existing residual allocation.

    Uses exactly the current uk/uv ranking surrogate. Residual quantization error
    and downstream PPL remain empirical acceptance gates.

    Args:
        errors_k, errors_v: per-owner fp32 tensors ``[end_w]`` of squared
            projection error of each token's K / V against the candidate bank.
        moments: per-owner dicts of attention moments (``qw2``, ``qoutw2``, ``w2``,
            each ``[>= end_w]``) collected during decode.
        value_norms: per-owner ``[end_w]`` squared V norms.
        budget: :class:`Budget` giving per-owner residual quotas.

    Returns:
        fp64 scalar tensor: sum of the utility of the tokens that do NOT receive a
        residual row (those keep their uncorrected projection error). The tokens
        with the largest utility are assumed to receive the residual rows.
    """
    loss = torch.zeros((), device=errors_k[0].device, dtype=torch.float64)
    for w, (ek, ev, m, vnorm) in enumerate(
        zip(errors_k, errors_v, moments, value_norms)
    ):
        # K utility: error weighted by query energy times value norm plus the
        # output-weighted query energy; V utility: error weighted by attention w2.
        uk = ek * (m["qw2"][: len(ek)] * vnorm + m["qoutw2"][: len(ek)])
        uv = ev * m["w2"][: len(ev)]
        for values, quota in ((uk, budget.key_quotas[w]), (uv, budget.value_quotas[w])):
            # Sum the retained error directly: avoids cancellation of large total/top sums.
            count = values.numel() - quota
            if count:
                loss += torch.topk(values, count, largest=False).values.double().sum()
    return loss


def choose_growth(
    *, old_entries, ends, errors_by_count, moments, value_norms, apportion
):
    """Choose best proposed prefix of at most 24 new anchors under the same cap.

    errors_by_count[0] must be the retired bank with no additions, reconstructed
    against the same immutable sources and moments as every other candidate.

    Args:
        old_entries: number of anchors kept after retirement (before additions).
        ends: per-owner compressed token counts.
        errors_by_count: list (length 1..25) indexed by number of additions; each
            item is ``(errors_k_list, errors_v_list)`` as for :func:`utility_loss`.
        moments, value_norms: as for :func:`utility_loss`.
        apportion: apportionment function passed to :func:`head_budget`.

    Returns:
        ``(best_count, report)``: the number of additions with the lowest loss
        (ties and near-ties favour fewer anchors) and a JSON-able report.

    Raises:
        ValueError: more than 25 candidates.
        FloatingPointError: non-finite loss.
        BudgetInfeasible: not even the zero-addition bank fits.

    Note: ``head_budget`` is called here without ``reserved_bank_bytes``.
    """
    if not errors_by_count or len(errors_by_count) > MAX_ADDITIONS + 1:
        raise ValueError("event growth exceeds24")
    reports = []
    best_count = 0
    best_loss = None
    baseline = None
    for additions, (ek, ev) in enumerate(errors_by_count):
        if old_entries + additions > MAX_ENTRIES:
            break
        try:
            budget = head_budget(ends, old_entries + additions, apportion)
        except MemoryError:
            # BudgetInfeasible is a MemoryError: larger banks no longer fit.
            break
        loss = utility_loss(ek, ev, moments, value_norms, budget)
        if not bool(torch.isfinite(loss)):
            raise FloatingPointError("nonfinite marginal bank utility")
        score = float(loss)
        if baseline is None:
            baseline = score
        # Prefer fewer anchors on equality. A bank entry must buy net utility after
        # charging bytes and removing displaced residuals, never just improve fit.
        if best_loss is None or score < best_loss - max(1e-12, abs(best_loss) * 1e-9):
            best_count = additions
            best_loss = score
        reports.append(
            dict(
                additions=additions,
                anchors=old_entries + additions,
                utility_loss=score,
                encoded_bytes=budget.used,
                cap=budget.cap,
                residual_bytes=budget.used - budget.base,
            )
        )
    if not reports:
        raise BudgetInfeasible("retired bank does not fit shared10x budget")
    return best_count, dict(
        policy="shared10x_marginal_utility_v1",
        objective="existing uk/uv surrogate after charged residual displacement",
        baseline_loss=baseline,
        chosen_loss=best_loss,
        accepted_additions=best_count,
        max_event_additions=24,
        round_ceiling=None,
        candidates=reports,
    )
