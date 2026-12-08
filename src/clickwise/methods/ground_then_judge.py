"""Ground-then-Judge (Sec. 5.2, ours): propose a click, then judge Yes/No whether it carries out the instruction."""

from __future__ import annotations

from typing import Any

from ..readout import CLICK, INVALID
from . import steps
from .base import Decision, Method, Session, register_method


@register_method("ground-then-judge-without-conditions", "Ground-then-Judge, conditions not stated", conditions=False)
@register_method("ground-then-judge", "Ground-then-Judge", conditions=True)
def ground_then_judge(s: Session, method: Method) -> Decision:
    """Propose a click, then keep it on a Yes and refuse on a No of the review call."""
    proposed = steps.propose(s).answer
    if proposed.kind != CLICK or proposed.point is None:
        return s.from_readout(proposed)
    verdict = steps.judge_click(s, method, proposed.point)
    fields: dict[str, Any] = dict(proposed=proposed.point, judge=verdict.label, margin=verdict.margin)
    if verdict.label is None:
        return s.decide(INVALID, **fields)
    return s.refuse(**fields) if verdict.label == "No" else s.from_readout(proposed, **fields)
