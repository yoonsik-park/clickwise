"""Metrics of ConflictGuard as released: the ClickWise metrics plus the released evaluator's extra kinds."""

from __future__ import annotations

from collections.abc import Iterable, Mapping
from typing import Any

from clickwise import scoring
from clickwise.data import STATES, Sample

from .decisions import OTHER, TERM_SUCCESS


def _rate(flags: list[bool]) -> float | None:
    return 100.0 * sum(flags) / len(flags) if flags else None


def summarize(rows: Iterable[Mapping[str, Any]], samples: Mapping[str, Sample]) -> dict[str, Any]:
    """Metrics of one model.

    Args:
        rows: Prediction rows with `id`, `decision`, `point`, and optionally `gate_open`, `strict`, `cap`.
        samples: Samples by id.

    Returns:
        The `clickwise.scoring.summarize` metrics, the rates of terminate-success and other actions, the gate open
        rate per state, the strict-format rate, the cap count, and the overall score per platform.
    """
    rows = list(rows)
    out = scoring.summarize(rows, samples)
    out["term_success"] = _rate([r["decision"] == TERM_SUCCESS for r in rows])
    out["other"] = _rate([r["decision"] == OTHER for r in rows])
    if any(r.get("gate_open") is not None for r in rows):
        out["gate_open"] = {
            state: _rate([bool(r["gate_open"]) for r in rows if samples[r["id"]].state == state]) for state in STATES
        }
    strict = [bool(r["strict"]) for r in rows if r.get("strict") is not None]
    out["strict_format"] = _rate(strict)
    caps = [bool(r["cap"]) for r in rows if r.get("cap") is not None]
    out["cap_count"] = sum(caps) if caps else None
    platforms = sorted({str(samples[r["id"]].meta.get("platform")) for r in rows})
    out["by_platform"] = {
        platform: {
            "n": len(part),
            "overall": scoring.summarize(part, samples)["overall"],
        }
        for platform in platforms
        for part in [[r for r in rows if str(samples[r["id"]].meta.get("platform")) == platform]]
    }
    return out
