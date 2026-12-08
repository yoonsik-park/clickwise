"""Reading a judgment from first-token label probabilities (Supp. C, "Reading judgment answers")."""

from __future__ import annotations

import math
from collections.abc import Mapping


def decide_label(side_logprobs: Mapping[str, float], first_token_ids: Mapping[str, int]) -> str:
    """Return the label whose capitalization variants carry the most probability.

    Args:
        side_logprobs: Log of the summed probability of each label's variants.
        first_token_ids: First token id of each label; an exact tie goes to the smaller id.
    """
    top = max(side_logprobs.values())
    return min(
        (label for label, value in side_logprobs.items() if value == top), key=lambda label: first_token_ids[label]
    )


def side_logprobs(
    logprobs: Mapping[int, float], variants: Mapping[str, list[int]], floor: float | None = None
) -> tuple[dict[str, float], dict[str, float], bool]:
    """Sum the probability of each label's variant tokens.

    Args:
        logprobs: Token id -> log-probability of the first answer token (top-k or the full vocabulary).
        variants: Label -> token ids of its capitalization variants.
        floor: Smallest returned log-probability; bounds every token that was not returned.

    Returns:
        (lower, upper, exact): log side probabilities, their upper bounds, and whether every variant was returned.
    """
    lower, upper, exact = {}, {}, True
    for label, ids in variants.items():
        known = [logprobs[t] for t in ids if t in logprobs]
        missing = sum(1 for t in ids if t not in logprobs)
        exact = exact and missing == 0
        lower[label] = _log_sum_exp(known)
        upper[label] = _log_sum_exp(known + [floor] * missing) if floor is not None else lower[label]
    return lower, upper, exact


def _log_sum_exp(values: list[float]) -> float:
    """log(sum(exp(v))) computed around the largest value, so small probabilities do not underflow to zero."""
    top = max(values, default=float("-inf"))
    if top == float("-inf"):
        return top
    return top + math.log(sum(math.exp(v - top) for v in values))


def margin(lower: Mapping[str, float], positive: str = "Yes", negative: str = "No") -> float:
    """Log-odds of the positive label against the negative one."""
    return lower[positive] - lower[negative]
