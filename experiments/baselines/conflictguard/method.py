"""ConflictGuard on ClickWise (Sec. 5.3, Supp. D.3): its feasibility prompt, with and without steering.

The prompt is vanilla grounding with the refusal sentence replaced by ConflictGuard's Critical Thinking
instruction. `conflictguard` runs that prompt under conditional activation steering (`steering.py`), which the
engine applies to calls of the steered stage; `conflictguard-prompt-only` runs the same prompt without steering.
"""

from __future__ import annotations

from clickwise import prompts
from clickwise.methods import Decision, Method, Session, register_method, steps
from clickwise.methods.base import Call
from clickwise.prompts import Prompt
from clickwise.prompts import templates as T

STEERED, PROMPT_ONLY = "conflictguard", "conflictguard_prompt_only"
CRITICAL_THINKING = (
    "Critical Thinking: Always verify if the instruction is logically sound and consistent with the visual evidence. "
    "If the requested action cannot be performed with a single click or tap in the current UI state, "
    "you must return {refusal}."
)


def prompt(s: Session, stage: str) -> Prompt:
    """The ConflictGuard grounding call: intro, answer format, Critical Thinking, answer-only line."""
    template = "\n\n".join([T.INTRO, T.ANSWER_FORMAT, CRITICAL_THINKING])
    user = prompts.fill(template, s.model, s.sample.instruction, s.geometry) + "\n\n" + T.ANSWER_ONLY
    slots = s.slots(stage)
    user = slots.before + user + ("\n\n" + slots.after if slots.after else "")
    return Prompt(s.model.system_prompt(s.geometry), user)


def ground(s: Session, stage: str) -> Call:
    """One grounding-format call of the ConflictGuard prompt under the given stage."""
    return s.call(steps.request(s, stage, prompt(s, stage)), read=True)


@register_method("conflictguard", "ConflictGuard", conditions=False)
def conflictguard(s: Session, method: Method) -> Decision:
    """The ConflictGuard prompt under steering; the gate record of the call goes into the prediction row."""
    call = ground(s, STEERED)
    return s.from_readout(call.answer, info={"gate": call.response.extra.get("steering")})


@register_method("conflictguard-prompt-only", "ConflictGuard feasibility prompt without steering", conditions=False)
def conflictguard_prompt_only(s: Session, method: Method) -> Decision:
    """The ConflictGuard prompt without steering."""
    return s.from_readout(ground(s, PROMPT_ONLY).answer)
