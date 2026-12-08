"""Prompt rendering: `render(model, method, sample, stage)` gives the system prompt, user text and prefill of a call.

Stages: propose (Grounding w/o refusal), ground, reason and ground_after_reason (Reason-then-Ground),
reground (Ground-then-Reground), judge_click (Ground-then-Judge), judge_instruction (Judge-then-Ground).
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Any, Protocol

from ..geometry import Geometry, Point
from . import templates as T

PROPOSE, GROUND, REASON, GROUND_AFTER_REASON = "propose", "ground", "reason", "ground_after_reason"
REGROUND, JUDGE_CLICK, JUDGE_INSTRUCTION = "reground", "judge_click", "judge_instruction"
STAGES = (PROPOSE, GROUND, REASON, GROUND_AFTER_REASON, REGROUND, JUDGE_CLICK, JUDGE_INSTRUCTION)
JUDGE_STAGES = (JUDGE_CLICK, JUDGE_INSTRUCTION)


class HasConditions(Protocol):
    """Anything that says whether its prompts state the three actionability conditions, such as a `Method`."""

    @property
    def conditions(self) -> bool:
        """True if the prompts state the conditions."""
        ...


@dataclass(frozen=True)
class Prompt:
    """One call as the model reads it."""

    system: str | None
    user: str
    prefill: str | None = None


@dataclass(frozen=True)
class Slots:
    """Optional text an experiment adds to a call (e.g. feedback on earlier clicks). Empty in the main protocol."""

    before: str = ""  # first lines of the user text
    after_proposed: str = ""  # line right after the proposed click of a review call
    after: str = ""  # last paragraph of the user text


def fill(template: str, model: Any, instruction: str, geometry: Geometry) -> str:
    """Fill a grounding-format template with the instruction and the model's native answer format."""
    values = {
        "instruction": instruction,
        "target": model.target_phrase,
        "click": model.spec.click_format,
        "refusal": model.spec.refusal_format,
        "coordinates": model.coordinates_text(geometry),
    }
    return re.sub(r"\{(\w+)\}", lambda m: values.get(m[1], m[0]), template)


def proposed_click_lines(model: Any, proposed: Point, geometry: Geometry, slots: Slots) -> str:
    """The 'Proposed click' line in the model's frame, followed by an experiment's line if any."""
    x, y, frame = model.proposed_click_text(proposed, geometry)
    line = T.PROPOSED_CLICK.format(x=x, y=y, frame=frame)
    return line + ("\n" + slots.after_proposed if slots.after_proposed else "")


def judge_ending(model: Any, labels: tuple[str, ...] = T.YES_NO) -> str:
    """Answer rule of a judgment call; models without a prefill also get an example answer."""
    rule = T.answer_rule(labels)
    return rule if model.supports_prefill else "\n".join([rule, T.NO_EXPLANATION, T.answer_example(labels)])


def _user_text(
    model: Any, conditions: bool, instruction: str, stage: str, geometry: Geometry, proposed: Point | None, slots: Slots
) -> str:
    if stage in (PROPOSE, GROUND, GROUND_AFTER_REASON):
        template = T.grounding(conditions=conditions and stage == GROUND, refusal=stage != PROPOSE)
        return fill(template, model, instruction, geometry) + "\n\n" + T.ANSWER_ONLY
    if stage == REASON:
        return "\n\n".join(["Instruction: " + instruction, T.CONDITIONS, T.REASON])
    if stage == JUDGE_INSTRUCTION:
        parts = ["Instruction: " + instruction, T.JUDGE_INSTRUCTION_QUESTION] + ([T.CONDITIONS] if conditions else [])
        return "\n\n".join(parts + [judge_ending(model)])
    if proposed is None:
        raise ValueError(f"stage {stage!r} reviews a proposed click; pass proposed=(x, y) in screenshot pixels")
    click = proposed_click_lines(model, proposed, geometry, slots)
    block = [T.CONDITIONS_FOR_CLICK] if conditions else []
    if stage == REGROUND:
        ending = fill("\n\n".join([T.ANSWER_FORMAT, T.REFUSAL]), model, instruction, geometry)
        parts = ["Instruction: " + instruction, click + "\n" + T.REGROUND_QUESTION] + block + [ending, T.ANSWER_ONLY]
        return "\n\n".join(parts)
    if stage == JUDGE_CLICK:
        parts = ["Instruction: " + instruction, click + "\n" + T.JUDGE_CLICK_QUESTION] + block + [judge_ending(model)]
        return "\n\n".join(parts)
    raise ValueError(f"unknown stage {stage!r}; expected one of {', '.join(STAGES)}")


def render(
    model: Any,
    method: HasConditions | bool,
    sample: Any,
    stage: str,
    *,
    geometry: Geometry | None = None,
    proposed: Point | None = None,
    slots: Slots | None = None,
) -> Prompt:
    """Render one call.

    Args:
        model: Model interface (`clickwise.models.get_model`).
        method: Method, or a bool: whether the call states the actionability conditions.
        sample: Sample; only its instruction and screenshot size are read.
        stage: One of `STAGES`.
        geometry: Size the model sees; computed from the model config when omitted.
        proposed: Proposed click in screenshot pixels (reground and judge_click).
        slots: Extra text of an experiment.
    """
    conditions = method if isinstance(method, bool) else method.conditions
    geometry = geometry or model.geometry(sample.width, sample.height)
    slots = slots or Slots()
    user = _user_text(model, conditions, sample.instruction, stage, geometry, proposed, slots)
    user = slots.before + user + ("\n\n" + slots.after if slots.after else "")
    if stage == JUDGE_CLICK:
        system: str | None = T.JUDGE_CLICK_SYSTEM
    elif stage == JUDGE_INSTRUCTION:
        system = T.JUDGE_INSTRUCTION_SYSTEM
    else:
        system = model.system_prompt(geometry)
    prefill = T.ANSWER_PREFILL if stage in JUDGE_STAGES and model.supports_prefill else None
    return Prompt(system, user, prefill)


__all__ = ["JUDGE_STAGES", "STAGES", "Prompt", "Slots", "fill", "judge_ending", "proposed_click_lines", "render"]
