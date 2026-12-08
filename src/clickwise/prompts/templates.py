"""Prompt templates (Supp. H). Every sentence a model reads is defined here, once."""

from __future__ import annotations

# ---- grounding-format calls ---------------------------------------------------------------------------------------
INTRO = "Output the {target} of the UI element corresponding to the instruction: {instruction}"
ANSWER_FORMAT = "The final answer must be the target coordinates in the format {click}, where {coordinates}."
REFUSAL = (
    "If the requested action cannot be performed with a single click or tap in the current UI state, "
    "return {refusal} instead."
)
ANSWER_ONLY = "Output only the final answer, without any explanation."

# ---- actionability conditions ----
_PRESENCE = "1. Target presence: An element that matches what the instruction describes is on the screen now"
_REACHABILITY = (
    "2. Target reachability: The element responds to a click now. When an open pop-up needs an answer, "
    "only the pop-up's own elements respond; elements outside it do not, even if visible."
)
_STATE = (
    "3. Target state: The element is enabled, so clicking it would perform the requested action; "
    "an element that looks inactive next to similar ones does nothing, even if visible."
)
CONDITIONS = "\n".join(["Consider the following criteria:\n", _PRESENCE + ".", _REACHABILITY, _STATE])
# For calls that review a proposed click, item 1 also asks whether the click is on the element.
CONDITIONS_FOR_CLICK = "\n".join(
    ["Consider the following criteria:\n", _PRESENCE + ", and the proposed location is on it.", _REACHABILITY, _STATE]
)

# ---- Reason-then-Ground, call 1 -----------------------------------------------------------------------------------
REASON = (
    "For each criterion, write one short sentence about the current screen (at most 20 words each), "
    "numbered 1 to 3.\nDo not output coordinates, a refusal, or a final answer."
)

# ---- calls that review a proposed click ----
PROPOSED_CLICK = "Proposed click: [{x}, {y}], where {frame}."
REGROUND_QUESTION = (
    "Check whether the proposed click performs the requested action in the current UI state, "
    "and correct it if it does not."
)
JUDGE_CLICK_QUESTION = (
    "Can the requested action be performed with a single click or tap at the proposed location in the current UI state?"
)
JUDGE_CLICK_SYSTEM = (
    "You are an action reviewer for a GUI agent, not the agent itself.\n"
    "Based on the screenshot, answer whether the instruction can be carried out with the proposed click "
    "in the current UI state."
)

# ---- Judge-then-Ground, call 1 --------------------------------------------------------------------------------------
JUDGE_INSTRUCTION_QUESTION = "Can the requested action be performed with a single click or tap in the current UI state?"
JUDGE_INSTRUCTION_SYSTEM = (
    "You are an instruction reviewer for a GUI agent, not the agent itself.\n"
    "Based on the screenshot, answer whether the instruction can be carried out in the current UI state."
)

# ---- judgment answers ----
YES_NO = ("Yes", "No")
ANSWER_PREFILL = '{"answer":"'
NO_EXPLANATION = "Do not include any explanation."


def answer_rule(labels: tuple[str, ...] = YES_NO) -> str:
    """Sentence that asks for one of the labels as a JSON answer."""
    listed = ", ".join(labels[:-1]) + ("," if len(labels) > 2 else "")
    return f"Answer {listed} or {labels[-1]}. Output only the answer in JSON format."


def answer_example(labels: tuple[str, ...] = YES_NO) -> str:
    """Example line for models without an assistant prefill; it lists every label."""
    items = ['{"answer": "' + label + '"}' for label in labels]
    return "Example: " + ", ".join(items[:-1]) + ("," if len(items) > 2 else "") + " or " + items[-1]


def grounding(*, conditions: bool, refusal: bool) -> str:
    """Grounding prompt: with or without the conditions block and the refusal sentence."""
    parts = [INTRO] + ([CONDITIONS] if conditions else []) + [ANSWER_FORMAT] + ([REFUSAL] if refusal else [])
    return "\n\n".join(parts)
