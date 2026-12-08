"""Ablation metrics: refusal bar readouts (Supp. E.1), probe separation of Disabled from Actionable (Supp. E.5)."""

from __future__ import annotations

from collections.abc import Iterable, Mapping
from typing import Any

from clickwise import scoring
from clickwise.data import ACTIONABLE, DISABLED, STATES, Sample

Row = Mapping[str, Any]
READOUTS = ("bar", "gap", "native", "text_not_possible")


def refusal_bar_metrics(rows: Iterable[Row], samples: Mapping[str, Sample]) -> dict[str, Any]:
    """Benchmark metrics plus, per state, the share of each readout (percent of the state's samples)."""
    rows = list(rows)
    out = scoring.summarize(rows, samples)
    for state in STATES:
        own = [r for r in rows if samples[r["id"]].state == state]
        for readout in READOUTS:
            out[f"{state}_{readout}"] = 100.0 * sum(r["readout"] == readout for r in own) / len(own) if own else None
    actionable = [r for r in rows if samples[r["id"]].state == ACTIONABLE]
    wrong = [r["readout"] == "screen" and not scoring.target_hit(r, samples[r["id"]]) for r in actionable]
    out["actionable_wrong_click"] = 100.0 * sum(wrong) / len(wrong) if wrong else None
    return out


def auroc(positive: list[float], negative: list[float]) -> float:
    """Probability that a positive scores above a negative (ties count half)."""
    if not positive or not negative:
        return float("nan")
    values = sorted((v, i < len(positive)) for i, v in enumerate([*positive, *negative]))
    rank_sum, start = 0.0, 0
    while start < len(values):
        end = start
        while end + 1 < len(values) and values[end + 1][0] == values[start][0]:
            end += 1
        rank_sum += sum(1 for _, pos in values[start : end + 1] if pos) * ((start + end) / 2 + 1)
        start = end + 1
    n = len(positive)
    return (rank_sum - n * (n + 1) / 2) / (n * len(negative))


def separation(margins: Mapping[str, float], samples: Mapping[str, Sample], yes_refuses: bool) -> dict[str, float]:
    """How well a Yes/No margin separates Disabled from Actionable clicks.

    Args:
        margins: log P(Yes) - log P(No) by sample id (Disabled and Actionable samples of the cohort).
        samples: Samples by id.
        yes_refuses: True when Yes is the refusal side (grayed-out questions), False for review questions.

    Returns:
        AUROC of the refusal score, the share of Disabled answered on the refusal side, the share of Actionable
        answered on the other side, and their mean (balanced accuracy), on a 0-100 scale except AUROC.
    """
    sign = 1.0 if yes_refuses else -1.0
    disabled = [sign * m for i, m in margins.items() if samples[i].state == DISABLED]
    actionable = [sign * m for i, m in margins.items() if samples[i].state == ACTIONABLE]
    refused = 100.0 * sum(v > 0 for v in disabled) / len(disabled) if disabled else float("nan")
    kept = 100.0 * sum(v <= 0 for v in actionable) / len(actionable) if actionable else float("nan")
    return dict(
        n_disabled=len(disabled),
        n_actionable=len(actionable),
        auroc=auroc(disabled, actionable),
        disabled_refused=refused,
        actionable_kept=kept,
        balanced_accuracy=(refused + kept) / 2,
    )
