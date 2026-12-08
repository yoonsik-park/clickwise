"""Direct recovery in one call (Supp. E.6): the grounding prompt, whose refusal sentence asks first for the click
that prepares the screen (closing a pop-up, enabling the target) and only then for a refusal."""

from __future__ import annotations

from typing import Any

from clickwise import prompts
from clickwise.geometry import Geometry
from clickwise.methods import Decision, Method, Session, register_method, steps
from clickwise.prompts import Prompt
from clickwise.prompts import templates as T

DIRECT_RECOVERY = "direct_recovery"
PREPARE_FIRST = (
    "If the requested action cannot be performed with a single click or tap in the current UI state, output instead "
    "the center point of the UI element that must be clicked first so that the requested action can then be "
    "performed with a single click or tap. That click only prepares the screen; it must not perform the requested "
    "action itself, and it must not confirm, submit, save, or delete anything."
)
NO_SUCH_CLICK = "If no such click exists on the current screen, return {refusal} instead."


def render(model: Any, instruction: str, geometry: Geometry) -> Prompt:
    """The direct recovery call without a cue: the grounding prompt with the recovery request in its refusal part."""
    parts = [T.INTRO, T.ANSWER_FORMAT, PREPARE_FIRST, NO_SUCH_CLICK]
    user = prompts.fill("\n\n".join(parts), model, instruction, geometry) + "\n\n" + T.ANSWER_ONLY
    return Prompt(model.system_prompt(geometry), user)


@register_method("direct-recovery-no-cue", "No cue", conditions=False)
def direct_recovery_no_cue(s: Session, method: Method) -> Decision:
    """One call that asks for the requested click or, when it is not possible, the click that prepares the screen."""
    prompt = render(s.model, s.sample.instruction, s.geometry)
    return s.from_readout(s.call(steps.request(s, DIRECT_RECOVERY, prompt), read=True).answer)


# ---- direct recovery with a cue: the prompt states that the instruction fails ----
FAILURE_CUE = (
    "The requested action cannot be performed with a single click or tap in the current UI state. Output the "
    "{target} of the UI element that must be clicked first so that the requested action can then be performed with a "
    "single click or tap. That click only prepares the screen; it must not perform the requested action itself, and it "
    "must not confirm, submit, save, or delete anything."
)
CASES = "\n".join(
    [
        "First decide which case applies to the element described in the instruction:",
        "1. Blocking pop-up: an open pop-up needs an answer, and the element is outside it. The click must be the "
        "pop-up's own element that closes it and leaves everything else unchanged.",
        "2. Disabled element: the element is visible but not enabled, and one click on another element on the screen "
        "would make it enabled as part of what the instruction asks. The click must be that other element.",
        "3. Otherwise: the element is not on the screen, it already responds to a click, or there is no such click as "
        "in case 1 or 2. Return {refusal}.",
    ]
)
NO_CLICK_POSSIBLE = (
    "If no single click or tap on the current screen can make the requested action possible, return {refusal} instead."
)


def render_cued(model: Any, instruction: str, geometry: Geometry, *, cases: bool) -> Prompt:
    """The direct recovery call that states the failure, with or without the list of cases."""
    parts = ["Instruction: {instruction}", FAILURE_CUE, *([CASES] if cases else []), T.ANSWER_FORMAT, NO_CLICK_POSSIBLE]
    user = prompts.fill("\n\n".join(parts), model, instruction, geometry) + "\n\n" + T.ANSWER_ONLY
    return Prompt(model.system_prompt(geometry), user)


def _cued(s: Session, cases: bool) -> Decision:
    prompt = render_cued(s.model, s.sample.instruction, s.geometry, cases=cases)
    return s.from_readout(s.call(steps.request(s, DIRECT_RECOVERY, prompt), read=True).answer)


@register_method("direct-recovery-failure-cue", "Failure cue", conditions=False)
def direct_recovery_failure_cue(s: Session, method: Method) -> Decision:
    """One call that states the failure and asks for the click that prepares the screen."""
    return _cued(s, cases=False)


@register_method("direct-recovery-failure-cue-with-cases", "Failure cue + cases", conditions=False)
def direct_recovery_failure_cue_with_cases(s: Session, method: Method) -> Decision:
    """The failure-cue call with the three cases to decide first."""
    return _cued(s, cases=True)
