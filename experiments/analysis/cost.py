"""Cost per sample: model calls and input / output tokens summed over a method's calls (Supp. D.2, Tab. S10)."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any

# methods of Tab. 3, in table order
METHODS = (
    "vanilla-grounding",
    "grounding-with-conditions",
    "reason-then-ground",
    "ground-then-reground",
    "ground-then-judge",
)


def cost(rows: Sequence[Mapping[str, Any]]) -> dict[str, float]:
    """Means per sample of one model and method: calls, input, output and total tokens."""
    n = len(rows)
    return {
        "n": n,
        "calls": sum(r["calls"] or 0 for r in rows) / n,
        "input": sum(r["tokens_in"] for r in rows) / n,
        "output": sum(r["tokens_out"] for r in rows) / n,
        "tokens": sum(r["tokens"] for r in rows) / n,
    }
