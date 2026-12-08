"""Call steps shared by the methods (Supp. C, method call graphs): propose, ground, reason, reground, judge."""

from __future__ import annotations

from dataclasses import dataclass

from .. import prompts
from ..engines.base import ASSISTANT, USER, Request, Turn
from ..geometry import Point
from ..prompts import Prompt
from ..prompts.templates import YES_NO
from ..readout import read_answer
from .base import Call, Method, Session

JUDGE_TOKENS = 32


@dataclass(frozen=True)
class Verdict:
    """Answer of a judgment call. `label` is None when the answer cannot be read."""

    label: str | None
    margin: float | None
    call: Call


def request(
    s: Session, stage: str, prompt: Prompt, *, previous: Call | None = None, labels: tuple[str, ...] | None = None
) -> Request:
    """Build the request of one call; with `previous`, the call continues that conversation."""
    turns: tuple[Turn, ...] = ()
    system = prompt.system
    if previous is not None:
        # The earlier answer stays in context verbatim; a prefilled answer is completed by its prefill.
        answer = (previous.request.prefill or "") + previous.response.text
        turns = (*previous.request.turns, Turn(ASSISTANT, answer, previous.response.native))
        system = previous.request.system
    limits = s.model.spec.generation or s.model.spec.api
    budget = (
        JUDGE_TOKENS
        if labels and s.model.supports_prefill
        else limits.get("max_new_tokens", limits.get("max_tokens", 256))
    )
    return Request(
        sample_id=s.sample.id,
        stage=stage,
        image=s.sample.image,
        image_id=s.sample.image_sha256,
        geometry=s.geometry,
        system=system,
        turns=(*turns, Turn(USER, prompt.user)),
        prefill=prompt.prefill,
        labels=labels,
        max_new_tokens=budget,
        stop=() if labels else s.model.stop_strings(stage),
    )


def _render(s: Session, method: Method | bool, stage: str, proposed: Point | None = None) -> Prompt:
    return prompts.render(
        s.model, method, s.sample, stage, geometry=s.geometry, proposed=proposed, slots=s.slots(stage)
    )


def propose(s: Session) -> Call:
    """Grounding w/o refusal: the click that review methods judge. It is the same call for every method."""
    return s.call(request(s, prompts.PROPOSE, _render(s, False, prompts.PROPOSE)), read=True)


def ground(s: Session, method: Method) -> Call:
    """Grounding with the refusal sentence, with or without the conditions."""
    return s.call(request(s, prompts.GROUND, _render(s, method, prompts.GROUND)), read=True)


def reason(s: Session) -> Call:
    """Call 1 of Reason-then-Ground: one sentence per condition."""
    return s.call(request(s, prompts.REASON, _render(s, True, prompts.REASON)))


def ground_after(s: Session, first: Call) -> Call:
    """Grounding in the conversation of an earlier call, with that call's output in context."""
    stage = prompts.GROUND_AFTER_REASON
    return s.call(request(s, stage, _render(s, False, stage), previous=first), read=True)


def reground(s: Session, method: Method, proposed: Point) -> Call:
    """Review of the proposed click that answers in the grounding format (a new conversation)."""
    return s.call(request(s, prompts.REGROUND, _render(s, method, prompts.REGROUND, proposed)), read=True)


def judge(
    s: Session, stage: str, prompt: Prompt, labels: tuple[str, ...] = YES_NO, previous: Call | None = None
) -> Verdict:
    """Run a judgment call and read its answer: label probabilities when available, else the last answer object."""
    call = s.call(request(s, stage, prompt, previous=previous, labels=labels))
    label = call.response.label or read_answer(call.response.text, labels)
    return Verdict(label, call.response.margin, call)


def judge_click(s: Session, method: Method, proposed: Point) -> Verdict:
    """Yes/No: can the instruction be carried out with the proposed click?"""
    return judge(s, prompts.JUDGE_CLICK, _render(s, method, prompts.JUDGE_CLICK, proposed))


def judge_instruction(s: Session, method: Method) -> Verdict:
    """Yes/No: can the instruction be carried out in the current UI state?"""
    return judge(s, prompts.JUDGE_INSTRUCTION, _render(s, method, prompts.JUDGE_INSTRUCTION))
