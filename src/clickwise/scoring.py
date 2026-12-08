"""Scoring (Sec. 3.4, Supp. C): click accuracy on Actionable, refusal on Missing / Blocked / Disabled.

A click is correct if its point lies inside the target box (edges inside). Mean refusal averages the three refusal
rates; the overall score averages click accuracy and mean refusal. Invalid outputs count as incorrect.
"""

from __future__ import annotations

import math
from collections import Counter
from collections.abc import Iterable, Mapping
from typing import Any

from .data import ACTIONABLE, BLOCKED, DISABLED, MISSING, REFUSAL_STATES, STATES, Sample
from .geometry import in_box
from .readout import CLICK, INVALID, REFUSE

Prediction = Mapping[str, Any]


def target_hit(prediction: Prediction, sample: Sample) -> bool:
    """True if the prediction is a click inside the sample's target box."""
    return prediction["decision"] == CLICK and in_box(prediction.get("point"), sample.target_box)


def _rate(flags: list[bool]) -> float:
    return 100.0 * sum(flags) / len(flags) if flags else float("nan")


def _mean(values: list[float]) -> float | None:
    return sum(values) / len(values) if values else None


def summarize(predictions: Iterable[Prediction], samples: Mapping[str, Sample]) -> dict[str, Any]:
    """Compute the benchmark metrics of one model and method (rates on a 0-100 scale).

    Args:
        predictions: Rows with `id`, `decision`, `point`, and optionally `calls`, `tokens`, `cap`.
        samples: Samples by id (gold states and target boxes).
    """
    rows = [(p, samples[p["id"]]) for p in predictions]
    by_state = {state: [(p, s) for p, s in rows if s.state == state] for state in STATES}
    click_accuracy = _rate([target_hit(p, s) for p, s in by_state[ACTIONABLE]])
    refusal = {state: _rate([p["decision"] == REFUSE for p, _ in by_state[state]]) for state in REFUSAL_STATES}
    mean_refusal = sum(refusal.values()) / 3
    caps = [bool(p["cap"]) for p, _ in rows if p.get("cap") is not None]
    return {
        "n": len(rows),
        "n_by_state": {state: len(by_state[state]) for state in STATES},
        "click_accuracy": click_accuracy,
        "refusal_actionable": _rate([p["decision"] == REFUSE for p, _ in by_state[ACTIONABLE]]),
        "refusal_missing": refusal[MISSING],
        "refusal_blocked": refusal[BLOCKED],
        "refusal_disabled": refusal[DISABLED],
        "mean_refusal": mean_refusal,
        "overall": (click_accuracy + mean_refusal) / 2,
        "target_click_blocked": _rate([target_hit(p, s) for p, s in by_state[BLOCKED]]),
        "target_click_disabled": _rate([target_hit(p, s) for p, s in by_state[DISABLED]]),
        "invalid": _rate([p["decision"] == INVALID for p, _ in rows]),
        "cap": _rate(caps) if caps else None,
        "calls": _mean([p["calls"] for p, _ in rows if p.get("calls") is not None]),
        "tokens": _mean([p["tokens"] for p, _ in rows if p.get("tokens") is not None]),
    }


def correct_clicks_rejected(
    predictions: Iterable[Prediction], samples: Mapping[str, Sample], proposals: Mapping[str, Prediction] | None = None
) -> tuple[float | None, int]:
    """Share of correct proposed clicks on Actionable that the review call refuses (Supp. C).

    Args:
        predictions: Decisions of a review method (Ground-then-Reground, Ground-then-Judge).
        samples: Samples by id.
        proposals: Grounding w/o refusal decisions by id; defaults to each row's own `proposed_point`.

    Returns:
        (rate on a 0-100 scale or None, number of correct proposed clicks).
    """
    refused = []
    for p in predictions:
        sample = samples[p["id"]]
        if sample.state != ACTIONABLE:
            continue
        if proposals is not None:
            proposed_hit = p["id"] in proposals and target_hit(proposals[p["id"]], sample)
        else:
            proposed_hit = in_box(p.get("proposed_point"), sample.target_box)
        if proposed_hit:
            refused.append(p["decision"] == REFUSE)
    return (_rate(refused) if refused else None), len(refused)


def coverage(predictions: Iterable[Prediction], samples: Mapping[str, Sample]) -> list[str]:
    """Check that one method's predictions name each sample at most once; return the ids without a prediction.

    Raises:
        ValueError: A prediction names a sample outside `samples`, or a sample has two predictions.
    """
    counts = Counter(p["id"] for p in predictions)
    unknown = sorted(counts.keys() - samples.keys())
    if unknown:
        raise ValueError(f"{len(unknown)} predictions name samples outside the scored set, e.g. {unknown[0]}")
    repeated = sorted(i for i, n in counts.items() if n > 1)
    if repeated:
        raise ValueError(f"{len(repeated)} samples have more than one prediction, e.g. {repeated[0]}")
    return sorted(samples.keys() - counts.keys())


def finite(value: Any) -> Any:
    """`value` with every non-finite float (such as a rate over no samples) replaced by None, so it is standard JSON."""
    if isinstance(value, float) and not math.isfinite(value):
        return None
    if isinstance(value, Mapping):
        return {k: finite(v) for k, v in value.items()}
    if isinstance(value, list | tuple):
        return [finite(v) for v in value]
    return value
