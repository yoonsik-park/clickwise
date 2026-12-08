"""ClickWise samples as released ConflictGuard inputs, and released outputs as ClickWise decisions.

Only the instruction and the screenshot reach the model. The decision follows the released evaluator: the released
parser reads the action, answers it counts as refusals become terminate(failure), and clicks are mapped to original
pixels by the released rescaling.
"""

from __future__ import annotations

import hashlib
import re
from collections.abc import Callable
from typing import Any

from clickwise.data import Sample
from clickwise.geometry import Point
from clickwise.readout import CLICK, INVALID, REFUSE

TERM_SUCCESS, OTHER = "term_success", "other"
Args = dict[str, Any]


def released_row(sample: Sample, template: str, adapt_row: Callable[[dict, str], dict]) -> dict[str, Any]:
    """The ConflictGUI row of a sample, rendered by the released `adapt_row`. Gold fields are left empty."""
    row = {
        "instruction": sample.instruction,
        "images": [str(sample.image)],
        "action": None,
        "task_id": sample.id,
        "dataset": "clickwise",
        "data_type": None,
        "imgwidth": sample.width,
        "imgheight": sample.height,
    }
    return adapt_row(row, template)


def prompt_sha256(item: dict[str, Any]) -> str:
    """Hash of the user text of a rendered row (the only text the model reads)."""
    return hashlib.sha256(item["messages"][0]["content"].encode()).hexdigest()


def decide(parsed: Args | None, rescaled: Args | None, normalized: Args | None) -> tuple[str, Point | None]:
    """Decision and original-pixel click of one released output.

    Args:
        parsed: Arguments read by the released parser, or None when it cannot read the output.
        rescaled: The same arguments after the released rescaling to original pixels.
        normalized: `parsed` after the released evaluator's refusal normalization.

    Returns:
        (kind, point): kind is click, refuse, invalid, term_success (terminate without failure), or other (any
        other action, including a click without a readable coordinate).
    """
    if normalized is None:
        return INVALID, None
    action = normalized.get("action")
    if action == "terminate":
        failed = str(normalized.get("status", "")).lower() == "failure"
        return (REFUSE if failed else TERM_SUCCESS), None
    coordinate = (parsed or {}).get("coordinate")
    if action == "click" and isinstance(coordinate, list) and len(coordinate) == 2 and rescaled:
        x, y = rescaled["coordinate"]
        return CLICK, (float(x), float(y))
    return OTHER, None


def strict_format(raw_output: str, parsed: Args | None, adapter: str) -> bool:
    """Strict-format diagnostic: the released parser read the output without its lenient fallbacks.

    UI-Venus also needs one closed <action>...</action> whose parentheses are balanced; the Qwen3-VL parser already
    requires a closed <tool_call> with valid JSON.
    """
    if parsed is None:
        return False
    if adapter != "uivenus":
        return True
    match = re.search(r"<action>\s*(.*?)\s*</action>", raw_output, re.IGNORECASE | re.DOTALL)
    return bool(match) and match.group(1).count("(") <= match.group(1).count(")")
