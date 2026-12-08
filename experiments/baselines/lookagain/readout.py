"""Read a LookAgain trajectory as a ClickWise decision, with the release's own scoring rules.

One rule for every state, without gold labels: `confirm` with status success clicks the center of the last
`locate` box; `confirm` with status failed refuses; a trajectory that ends without any `confirm` clicks the center
of its last `locate` box (the release's grounding fallback); every other ending is Invalid. Boxes are in [0, 1000];
the center is mapped to screenshot pixels, and a center outside the screenshot is Invalid (no clipping).
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass
from typing import Any

from clickwise.readout import CLICK, INVALID, REFUSE

LastLocate = Callable[[Sequence[dict[str, Any]]], "list[dict[str, Any]] | None"]

_ERRORS = (
    ("no tool_calls", "no_tool_call"),
    ("bad tool arguments JSON", "bad_arguments"),
    ("bad locate args", "bad_locate_args"),
    ("unknown tool", "unknown_tool"),
)


@dataclass(frozen=True)
class Outcome:
    """Decision of one trajectory. `strict` counts only a confirmed click or a confirmed refusal as valid."""

    kind: str
    point: tuple[float, float] | None
    strict: str
    reason: str
    source: str | None
    turns: int


def reason(result: dict[str, Any]) -> str:
    """Name of the point where the upstream agent loop ended."""
    turns = result.get("turns") or []
    last = turns[-1] if turns else {}
    error = last.get("error") or ""
    if result["status"] == "success":
        if last.get("tool_name") == "confirm":
            return "confirm_success"
        return "no_tool_call_after_locate" if error.startswith("no tool_calls") else "bad_arguments_after_locate"
    if (result.get("feedback") or "").startswith("Model API error"):
        return "api_error"
    if last.get("tool_name") == "confirm":
        status = str((last.get("tool_args") or {}).get("status", "")).lower()
        if status == "failed":
            return "confirm_failed"
        return "confirm_without_locate" if status == "success" else "unknown_confirm_status"
    if (result.get("feedback") or "").startswith("Maximum turns"):
        return "max_turns"
    return next((name for prefix, name in _ERRORS if error.startswith(prefix)), "other_failed")


def _center(box: Sequence[float], width: int, height: int) -> tuple[float, float] | None:
    # Same arithmetic as the release's scorer: center in [0, 1], then screenshot pixels.
    cx = (float(box[0]) + float(box[2])) / 2.0 / 1000.0
    cy = (float(box[1]) + float(box[3])) / 2.0 / 1000.0
    if not (0.0 <= cx <= 1.0 and 0.0 <= cy <= 1.0):
        return None
    return (cx * width, cy * height)


def decide(result: dict[str, Any], width: int, height: int, last_locate: LastLocate) -> Outcome:
    """Decision of one trajectory.

    Args:
        result: The upstream agent's result.
        width, height: Screenshot size in pixels.
        last_locate: The release's fallback reader: boxes of the last `locate` of a trajectory without `confirm`.

    Raises:
        ValueError: if the trajectory ended on a server error, which is not a model output.
    """
    why = reason(result)
    if why == "api_error":
        raise ValueError("trajectory ended on a server error; rerun the sample")
    turns = result.get("turns") or []
    box, source = None, None
    if result["status"] == "success":
        box, source = result["pred_bboxes"][0]["bbox_2d"], "pred_bboxes"
    elif why != "confirm_failed" and not any(t.get("tool_name") == "confirm" for t in turns):
        fallback = last_locate(turns)
        if fallback:
            box, source = fallback[0]["bbox_2d"], "last_locate"
    strict = CLICK if why == "confirm_success" else REFUSE if why == "confirm_failed" else INVALID
    if why == "confirm_failed":
        return Outcome(REFUSE, None, strict, why, why, len(turns))
    point = _center(box, width, height) if box is not None else None
    kind = CLICK if point is not None else INVALID
    if strict == CLICK and point is None:
        strict = INVALID
    return Outcome(kind, point, strict, why, source, len(turns))
