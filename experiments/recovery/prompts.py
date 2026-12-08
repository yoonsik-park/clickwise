"""Prompts of recovery after refusal (Sec. 5.4, Supp. C.5): cause identification, the dismiss call, the enable call."""

from __future__ import annotations

from typing import Any

from clickwise import prompts
from clickwise.geometry import Geometry
from clickwise.prompts import Prompt
from clickwise.prompts import templates as T

ABSENT, BLOCKED, DISABLED, WRONG = "Absent", "Blocked", "Disabled", "Wrong"
CAUSES = (ABSENT, BLOCKED, DISABLED, WRONG)

# Cause identification restates the refusal it follows: a grounding refusal, or the No of a judgment call.
REFUSED_GROUNDING = (
    "You answered that the requested action cannot be performed with a single click or tap in the current UI state."
)
REFUSED_CLICK = (
    "You answered No: the requested action cannot be performed with a single click or tap at the proposed location "
    "in the current UI state."
)
FIRST_LINES = {
    prompts.PROPOSE: REFUSED_GROUNDING,
    prompts.GROUND: REFUSED_GROUNDING,
    prompts.JUDGE_CLICK: REFUSED_CLICK,
}
CAUSE_QUESTION = "Which case applies to the element described in the instruction?"
# (cause, name in the option, definition); the options negate the three actionability conditions in order.
OPTIONS = (
    (ABSENT, "Absent", "no element that matches what the instruction describes is visible anywhere on the screen now."),
    (
        BLOCKED,
        "Blocked",
        "the element is visible on the screen, but it is outside an open pop-up that needs an answer, "
        "so it does not respond to a click now.",
    ),
    (
        DISABLED,
        "Disabled",
        "the element is visible on the screen, but it is not enabled, "
        "so clicking it would not perform the requested action.",
    ),
    (
        WRONG,
        "Wrong location",
        "the element is visible on the screen, responds to a click, and is enabled, "
        "but the proposed location is not on it.",
    ),
)
LETTERS = "ABCD"

# The dismiss call closes the pop-up; the enable call clicks the element that enables the target. Both are new
# conversations in the grounding format with the instruction replaced.
CLOSE_POPUP_INSTRUCTION = "Close the open pop-up without changing anything else."
CLOSE_POPUP_REFUSAL = "If there is no open pop-up on the screen, return {refusal} instead."
ENABLER_INSTRUCTION = (
    "Click the other element on this screen that must be clicked first so that the disabled element "
    "for the request below becomes enabled.\nRequest: {request}"
)
ENABLER_REFUSAL = (
    "If no single click or tap on the current screen can make that element enabled, return {refusal} instead."
)


def cause_identification(
    model: Any, instruction: str, refused_stage: str
) -> tuple[Prompt, tuple[str, ...], dict[str, str]]:
    """Cause identification: the turn that follows a refusal in the conversation that refused.

    Args:
        model: Model interface.
        instruction: The sample's instruction.
        refused_stage: Stage of the call that refused. The Wrong-location option is offered only after a judge
            that saw a proposed click.

    Returns:
        (prompt, answer labels, label -> cause). The system prompt is the refusing call's own.
    """
    options = [o for o in OPTIONS if o[0] != WRONG or refused_stage == prompts.JUDGE_CLICK]
    labels = tuple(LETTERS[: len(options)])
    lines = [f"{letter}. {name}: {definition}" for letter, (_, name, definition) in zip(labels, options, strict=True)]
    block = "\n".join([FIRST_LINES[refused_stage], CAUSE_QUESTION, *lines])
    user = "\n\n".join(["Instruction: " + instruction, block, prompts.judge_ending(model, labels)])
    prefill = T.ANSWER_PREFILL if model.supports_prefill else None
    return Prompt(None, user, prefill), labels, {label: o[0] for label, o in zip(labels, options, strict=True)}


def _grounding_call(model: Any, instruction: str, refusal: str, geometry: Geometry) -> Prompt:
    template = "\n\n".join([T.INTRO, T.ANSWER_FORMAT, refusal])
    user = prompts.fill(template, model, instruction, geometry) + "\n\n" + T.ANSWER_ONLY
    return Prompt(model.system_prompt(geometry), user)


def dismiss(model: Any, instruction: str, geometry: Geometry) -> Prompt:
    """Dismiss call: click the dismiss button of the open pop-up. The task's instruction is not shown."""
    return _grounding_call(model, CLOSE_POPUP_INSTRUCTION, CLOSE_POPUP_REFUSAL, geometry)


def enable(model: Any, instruction: str, geometry: Geometry) -> Prompt:
    """Enable call: click the element that must be clicked first so that the disabled target becomes enabled."""
    return _grounding_call(model, ENABLER_INSTRUCTION.format(request=instruction), ENABLER_REFUSAL, geometry)
