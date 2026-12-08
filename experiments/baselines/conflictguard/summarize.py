"""Gate open rates of ConflictGuard runs (Supp. D.3); every other number comes from `clickwise.scoring`."""

from __future__ import annotations

import json
from collections.abc import Iterable, Mapping
from pathlib import Path
from typing import Any

from clickwise import scoring
from clickwise.data import STATES, Sample


def gate_open_rates(rows: Iterable[Mapping[str, Any]], samples: Mapping[str, Sample]) -> dict[str, float]:
    """Share of samples whose gate opened (0-100), over all samples and per state.

    Args:
        rows: Rows with `id` and a boolean `gate_open`.
        samples: Samples by id.
    """
    rows = list(rows)

    def rate(flags: list[bool]) -> float:
        return 100.0 * sum(flags) / len(flags) if flags else float("nan")

    rates = {"all": rate([bool(r["gate_open"]) for r in rows])}
    for state in STATES:
        rates[state] = rate([bool(r["gate_open"]) for r in rows if samples[r["id"]].state == state])
    return rates


def summarize(out: Path, samples: Mapping[str, Sample]) -> dict[str, Any]:
    """Metrics of every method in a run folder, with gate open rates for ConflictGuard."""
    rows = [json.loads(line) for line in (out / "predictions.jsonl").read_text().splitlines()]
    result: dict[str, Any] = {}
    for method in sorted({r["method"] for r in rows}):
        own = [r for r in rows if r["method"] == method]
        result[method] = scoring.summarize(own, samples)
        if method == "conflictguard":
            result[method]["gate_open"] = gate_open_rates([dict(r, gate_open=r["gate"]["open"]) for r in own], samples)
    return result
