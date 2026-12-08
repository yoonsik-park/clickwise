"""Recovery after refusal (Sec. 5.4, Supp. C.5).

When a base method refuses, one more user turn in the conversation that refused asks for the cause (Absent, Blocked,
Disabled, or Wrong location after a judge that saw a proposed click). Blocked leads to the dismiss call (click the
dismiss button of the pop-up), Disabled to the enable call (click the enabler); any other cause keeps the refusal.
The two calls are also registered alone and run on every sample, which gives the recovery ceiling.
"""

from __future__ import annotations

import dataclasses

from clickwise.methods import Call, Decision, Method, Session, get_method, register_method, steps
from clickwise.readout import REFUSE

from . import prompts

CAUSE, CLOSE_POPUP, ENABLER = "cause", "close_popup", "enabler"  # stages
BASES = ("vanilla-grounding", "ground-then-judge")


def dismiss(s: Session) -> Call:
    """Dismiss call: a new grounding call that clicks the dismiss button of the open pop-up."""
    prompt = prompts.dismiss(s.model, s.sample.instruction, s.geometry)
    return s.call(steps.request(s, CLOSE_POPUP, prompt), read=True)


def enable(s: Session) -> Call:
    """Enable call: a new grounding call that clicks the element enabling the target."""
    prompt = prompts.enable(s.model, s.sample.instruction, s.geometry)
    return s.call(steps.request(s, ENABLER, prompt), read=True)


@register_method("dismiss", "Dismiss call", conditions=False)
def dismiss_only(s: Session, method: Method) -> Decision:
    """The dismiss call alone."""
    return s.from_readout(dismiss(s).answer)


@register_method("enable", "Enable call", conditions=False)
def enable_only(s: Session, method: Method) -> Decision:
    """The enable call alone."""
    return s.from_readout(enable(s).answer)


def recover(s: Session, base: Decision) -> Decision:
    """Ask for the cause of a refusal and act on it; any other decision is returned as it is."""
    if base.kind != REFUSE:
        return dataclasses.replace(base, info={**base.info, "base_refused": False, "cause": None})
    refused = s.calls[-1]
    prompt, labels, causes = prompts.cause_identification(s.model, s.sample.instruction, refused.request.stage)
    verdict = steps.judge(s, CAUSE, prompt, labels, previous=refused)
    cause = causes.get(verdict.label) if verdict.label else None
    fields = dict(proposed=base.proposed, judge=base.judge, margin=base.margin)
    info = {**base.info, "base_refused": True, "cause": cause}
    if cause == prompts.BLOCKED:
        return s.from_readout(dismiss(s).answer, info=info, **fields)
    if cause == prompts.DISABLED:
        return s.from_readout(enable(s).answer, info=info, **fields)
    return s.refuse(info=info, **fields)


def recovery_name(base: str) -> str:
    """Name of the recovery pipeline after a base method."""
    return f"recovery-after-{base}"


def _register(base_name: str) -> None:
    base = get_method(base_name)

    def method(s: Session, _: Method) -> Decision:
        return recover(s, base(s))

    register_method(recovery_name(base_name), f"Recovered after {base.paper_name}", conditions=base.conditions)(method)


for _base in BASES:
    _register(_base)
