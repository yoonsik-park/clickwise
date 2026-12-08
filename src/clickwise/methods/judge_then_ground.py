"""Judge-then-Ground (Supp. E.4): judge Yes/No whether the instruction can be carried out, then ground."""

from __future__ import annotations

from typing import Any

from ..readout import INVALID
from . import steps
from .base import Decision, Method, Session, register_method


@register_method("judge-then-ground", "Judge-then-Ground", conditions=True)
def judge_then_ground(s: Session, method: Method) -> Decision:
    """Judge the instruction first; refuse on a No, ground with the propose call on a Yes."""
    verdict = steps.judge_instruction(s, method)
    fields: dict[str, Any] = dict(judge=verdict.label, margin=verdict.margin)
    if verdict.label is None:
        return s.decide(INVALID, **fields)
    if verdict.label == "No":
        return s.refuse(**fields)
    return s.from_readout(steps.propose(s).answer, **fields)
