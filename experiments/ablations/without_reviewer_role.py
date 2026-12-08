"""Yes/No judgment without reviewer role (Supp. D.2, Fig. 5): Ground-then-Judge whose review call keeps the model's
grounding system prompt.

Models without an official grounding system prompt review with no system prompt.
"""

from __future__ import annotations

import dataclasses

from clickwise import prompts
from clickwise.geometry import Point
from clickwise.methods import Decision, Method, Session, register_method
from clickwise.prompts import Prompt

from .review import propose_then_review


def _review(method: Method):
    def prompt(s: Session, proposed: Point) -> Prompt:
        stage = prompts.JUDGE_CLICK
        base = prompts.render(
            s.model, method, s.sample, stage, geometry=s.geometry, proposed=proposed, slots=s.slots(stage)
        )
        return dataclasses.replace(base, system=s.model.system_prompt(s.geometry))

    return prompt


@register_method("ground-then-judge-without-reviewer-role", "Yes/No judgment without reviewer role", conditions=True)
def ground_then_judge_without_reviewer_role(s: Session, method: Method) -> Decision:
    """Ground-then-Judge whose review call keeps the model's grounding system prompt."""
    return propose_then_review(s, _review(method))
