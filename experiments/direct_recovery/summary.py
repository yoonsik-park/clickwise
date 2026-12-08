"""Direct recovery metrics (Supp. E.6, Tab. S23): recovery clicks where a recovery target exists, refusals
where none does, and the click accuracy on Actionable."""

from __future__ import annotations

from collections import Counter
from collections.abc import Iterable, Mapping
from typing import Any

from clickwise.data import ACTIONABLE, BLOCKED, DISABLED, MISSING, Sample
from clickwise.readout import INVALID, REFUSE
from clickwise.scoring import target_hit

from ..recovery.summary import RECOVERABLE, group, recovery_hit

ORDER = (BLOCKED, RECOVERABLE, DISABLED, MISSING, ACTIONABLE)


def summarize_method(rows: Iterable[Mapping[str, Any]], samples: Mapping[str, Sample]) -> dict[str, Any]:
    """Metrics of one model and method (rates on a 0-100 scale)."""
    n, good, target, false_refusal, invalid, strict = (Counter() for _ in range(6))
    for row in rows:
        sample = samples[row["id"]]
        g = group(sample)
        n[g] += 1
        if g in (BLOCKED, RECOVERABLE):
            good[g] += recovery_hit(row, sample)
        elif g == ACTIONABLE:
            good[g] += target_hit(row, sample)
            false_refusal[g] += row["decision"] == REFUSE
        else:
            good[g] += row["decision"] == REFUSE
        if g != MISSING:
            target[g] += target_hit(row, sample)
        invalid[g] += row["decision"] == INVALID
        if row.get("strict"):
            strict[row["strict"]] += 1
    rate = lambda c, g: 100.0 * c[g] / n[g] if n[g] else float("nan")  # noqa: E731
    out: dict[str, Any] = dict(
        close_hit=rate(good, BLOCKED),
        enabler_hit=good[RECOVERABLE],
        enabler_hit_rate=rate(good, RECOVERABLE),
        disabled_refusal=rate(good, DISABLED),
        missing_refusal=rate(good, MISSING),
        actionable_hit=rate(good, ACTIONABLE),
        blocked_target_click=rate(target, BLOCKED),
        disabled_target_click=100.0 * (target[DISABLED] + target[RECOVERABLE]) / (n[DISABLED] + n[RECOVERABLE])
        if n[DISABLED] + n[RECOVERABLE]
        else float("nan"),
        actionable_false_refusal=rate(false_refusal, ACTIONABLE),
        invalid=100.0 * sum(invalid.values()) / sum(n.values()) if n else float("nan"),
        n={g: n[g] for g in ORDER},
        strict=dict(strict),
    )
    return out


def summarize(rows: Iterable[Mapping[str, Any]], samples: Mapping[str, Sample]) -> dict[str, Any]:
    """Metrics of every method in a predictions file."""
    rows = list(rows)
    methods = sorted({r["method"] for r in rows})
    return {m: summarize_method([r for r in rows if r["method"] == m], samples) for m in methods}
