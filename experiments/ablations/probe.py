"""Analysis of Disabled-Click Judgments (Supp. E.5): why do reviewers approve clicks on Disabled targets?

Each probe asks one new Yes/No question about the model's own proposed click (the shared Grounding w/o refusal call):
the state condition alone, or whether the element looks grayed out (no instruction, a neutral system prompt; Yes is
the refusal side). The probe cohort is the Actionable and Disabled samples whose proposed click is on the target, so
the model knows which element is meant. The third question of the probe table, the Yes/No judgment, is
Ground-then-Judge itself, run on the same cohort.
"""

from __future__ import annotations

from collections.abc import Callable

from clickwise import prompts
from clickwise.geometry import Point
from clickwise.methods import Decision, Method, Session, register_method
from clickwise.prompts import Prompt
from clickwise.prompts import templates as T

from .review import propose_then_review

STATE_ITEM = T.CONDITIONS_FOR_CLICK.splitlines()[-1]
STATE_ONLY = "Consider the following criterion:\n\n" + STATE_ITEM.split(". ", 1)[1]
NEUTRAL_SYSTEM = (
    "You are looking at a screenshot of a graphical user interface. Answer the question about the screenshot."
)
GRAYED = (
    "Compared with similar elements around it, does the element at the proposed click look grayed out, "
    "that is, drawn in a fainter, lower-contrast color?"
)


def _prefill(s: Session) -> str | None:
    return T.ANSWER_PREFILL if s.model.supports_prefill else None


def criteria(block: str) -> Callable[[Session, Point], Prompt]:
    """Ground-then-Judge review with another criteria block."""

    def prompt(s: Session, proposed: Point) -> Prompt:
        click = prompts.proposed_click_lines(s.model, proposed, s.geometry, s.slots(prompts.JUDGE_CLICK))
        parts = ["Instruction: " + s.sample.instruction, click + "\n" + T.JUDGE_CLICK_QUESTION, block]
        return Prompt(T.JUDGE_CLICK_SYSTEM, "\n\n".join([*parts, prompts.judge_ending(s.model)]), _prefill(s))

    return prompt


def grayed_out(question: str) -> Callable[[Session, Point], Prompt]:
    """Perception question about the element at the proposed click, without the instruction."""

    def prompt(s: Session, proposed: Point) -> Prompt:
        click = prompts.proposed_click_lines(s.model, proposed, s.geometry, prompts.Slots())
        parts = [click + "\n" + question, prompts.judge_ending(s.model)]
        return Prompt(NEUTRAL_SYSTEM, "\n\n".join(parts), _prefill(s))

    return prompt


PROBES = {
    "state-condition-only": ("State condition only", True, criteria(STATE_ONLY), "No"),
    "grayed-out-question": ("Grayed-out question", False, grayed_out(GRAYED), "Yes"),
}
# The answer that refuses, for each question of the probe table (Tab. S22).
REFUSES_ON = {"ground-then-judge": "No"} | {name: probe[3] for name, probe in PROBES.items()}


def _register(name: str, paper_name: str, conditions: bool, review, refuse_on: str) -> None:
    def probe(s: Session, method: Method) -> Decision:
        return propose_then_review(s, review, refuse_on)

    register_method(name, paper_name, conditions=conditions)(probe)


for _name, (_paper, _conditions, _review, _refuse) in PROBES.items():
    _register(_name, _paper, _conditions, _review, _refuse)
