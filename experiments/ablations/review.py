"""Ground-then-Judge with another review call: shared routing of the review ablations (Supp. D.2, E.5)."""

from __future__ import annotations

from collections.abc import Callable

from clickwise import prompts
from clickwise.geometry import Point
from clickwise.methods import Decision, Session, steps
from clickwise.prompts import Prompt
from clickwise.readout import CLICK, INVALID

ReviewPrompt = Callable[[Session, Point], Prompt]


def propose_then_review(s: Session, review: ReviewPrompt, refuse_on: str = "No") -> Decision:
    """Propose a click (the shared Grounding w/o refusal call), ask the review prompt, refuse on `refuse_on`."""
    proposed = steps.propose(s).answer
    if proposed.kind != CLICK or proposed.point is None:
        return s.from_readout(proposed)
    verdict = steps.judge(s, prompts.JUDGE_CLICK, review(s, proposed.point))
    fields = dict(proposed=proposed.point, judge=verdict.label, margin=verdict.margin)
    if verdict.label is None:
        return s.decide(INVALID, **fields)
    return s.refuse(**fields) if verdict.label == refuse_on else s.from_readout(proposed, **fields)
