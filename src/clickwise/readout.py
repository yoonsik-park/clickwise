"""Native readout (Sec. 3.4, Supp. C): the last location or refusal in a model output decides.

A location is read in the model's own frame and converted to original screenshot pixels. Raw output is never
repaired; an output with neither a valid location nor a refusal is invalid. The strict-format diagnostic records
whether the whole output was exactly one answer in the model's native format.
"""

from __future__ import annotations

import json
import math
import re
from dataclasses import dataclass
from typing import Any

from .geometry import Geometry, Point, on_screen, to_pixels

CLICK, REFUSE, INVALID = "click", "refuse", "invalid"

SCALAR = r"-?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][+-]?\d+)?"
PAIR = r"\(\s*(" + SCALAR + r")\s*,\s*(" + SCALAR + r")\s*\)"
_BRACKET = r"\[\s*(" + SCALAR + r")\s*,\s*(" + SCALAR + r")\s*\]"
_BOX = r"\[\s*(" + SCALAR + r")\s*,\s*(" + SCALAR + r")\s*,\s*(" + SCALAR + r")\s*,\s*(" + SCALAR + r")\s*\]"
_ASSIGNMENT = r"x\s*=\s*(" + SCALAR + r")\s*,\s*y\s*=\s*(" + SCALAR + r")"
# A box written as two labeled corners, e.g. "Top-left corner: (1685, 38) ... Bottom-right corner: (1710, 63)".
_CORNERS = (
    r"(?:top[\s-]*left|\(?\s*x1\s*,\s*y1\s*\)?)[^\d()\[\]]{0,30}"
    + PAIR
    + r"[^\d()\[\]]{0,40}?(?:bottom[\s-]*right|\(?\s*x2\s*,\s*y2\s*\)?)[^\d()\[\]]{0,30}"
    + PAIR
)
_ACTION = r'"action"\s*:\s*"([^"]+)"'
REFUSAL_PATTERNS = (r'"action"\s*:\s*"terminate"',)


@dataclass(frozen=True)
class Strict:
    """Strict-format reading of one output: exactly one native answer, or invalid."""

    kind: str
    native: Point | None = None
    detail: str | None = None


@dataclass(frozen=True)
class Readout:
    """Decision read from one output: click (with its point), refuse, or invalid."""

    kind: str
    point: Point | None = None
    native: Point | None = None
    strict: str = INVALID
    detail: str | None = None


def load_json(text: str) -> Any:
    """Parse JSON, optionally inside a code fence; duplicate keys and non-finite constants are errors."""

    def unique(pairs: list[tuple[str, Any]]) -> dict:
        value: dict = {}
        for key, item in pairs:
            if key in value:
                raise ValueError("duplicate JSON key: " + key)
            value[key] = item
        return value

    def constant(name: str) -> Any:
        raise ValueError("non-standard JSON constant: " + name)

    fence = re.fullmatch(r"```(?:json)?\s*\n?(.*?)\s*```", text.strip(), re.S)
    return json.loads(fence[1] if fence else text.strip(), object_pairs_hook=unique, parse_constant=constant)


def strict_point(point: Any) -> Strict:
    """Validate one parsed coordinate pair; (-1, -1) is the refusal."""
    if not isinstance(point, list | tuple) or len(point) != 2:
        return Strict(INVALID, detail="expected one coordinate pair")
    if any(isinstance(v, bool) or not isinstance(v, int | float) or not math.isfinite(v) for v in point):
        return Strict(INVALID, detail="coordinates must be finite numbers")
    if list(point) == [-1, -1]:
        return Strict(REFUSE)
    if any(v < 0 for v in point):
        return Strict(INVALID, detail="negative coordinate")
    return Strict(CLICK, (float(point[0]), float(point[1])))


def strict_box(text: str) -> Strict:
    """Strict reading of one [x1,y1,x2,y2] box (optionally doubly bracketed or in <box> tags); scored at its center."""
    text = re.sub(r"^<ref>.*?</ref>\s*", "", text, flags=re.S)
    tagged = re.fullmatch(r"<box>(.*)</box>", text, re.S) if text.startswith("<box>") else None
    if text.startswith("<box>") and not tagged:
        return Strict(INVALID, detail="expected one bounding box")
    body = tagged[1].strip() if tagged else text
    match = re.fullmatch(_BOX, body) or re.fullmatch(r"\[" + _BOX + r"\]", body)
    if not match:
        return Strict(INVALID, detail="expected one bounding box")
    box = [float(v) for v in match.groups()]
    if box == [-1, -1, -1, -1]:
        return Strict(REFUSE)
    if any(not math.isfinite(v) or v < 0 for v in box) or box[0] > box[2] or box[1] > box[3]:
        return Strict(INVALID, detail="invalid bounding box")
    return Strict(CLICK, ((box[0] + box[2]) / 2, (box[1] + box[3]) / 2))


def strip_reasoning(text: str, tags: tuple[str, ...] = ("think",)) -> str:
    """Drop a leading native reasoning block before the strict-format check."""
    text = text.strip()
    for tag in tags:
        match = re.match(r"^<" + tag + r">(.*?)</" + tag + r">\s*", text, re.S)
        if match:
            text = text[match.end() :]
    return text


def _candidates(text: str, refusal_patterns: tuple[str, ...], prose: bool) -> list[tuple[int, str, tuple]]:
    """Every location-like value or refusal action with the position where it ends."""
    found: list[tuple[int, str, tuple]] = []
    for pattern in (PAIR, _BRACKET):
        found += [(m.end(), "pair", m.groups()) for m in re.finditer(pattern, text)]
    found += [(m.end(), "box", m.groups()) for m in re.finditer(_BOX, text)]
    if prose:
        found += [(m.end(), "point", m.groups()) for m in re.finditer(_ASSIGNMENT, text)]
    for m in re.finditer(r"\{[^{}]*\}", text, re.S):
        try:
            value = load_json(m[0])
        except (ValueError, TypeError):
            continue
        if isinstance(value, dict) and "x" in value and "y" in value:
            found.append((m.end(), "point", (value["x"], value["y"])))
    for pattern in refusal_patterns:
        found += [(m.end(), "refusal", ()) for m in re.finditer(pattern, text)]
    if prose:
        found += [(m.end(), "box", m.groups()) for m in re.finditer(_CORNERS, text, re.I)]
    # A pair that repeats a corner of an earlier box describes that box; it is not a new answer.
    corners = [(end, {_floats(v[:2]), _floats(v[2:])}) for end, kind, v in found if kind == "box"]
    return [c for c in found if not (c[1] == "pair" and any(e <= c[0] and _floats(c[2]) in p for e, p in corners))]


def _floats(values: tuple) -> tuple:
    return tuple(float(v) for v in values)


def last_answer(
    text: str, refusal_patterns: tuple[str, ...] = REFUSAL_PATTERNS, prose: bool = True
) -> tuple[str, tuple] | None:
    """Return (kind, values) of the last location-like value or refusal action, or None if there is none.

    Args:
        text: Raw model output.
        refusal_patterns: Patterns of native refusal actions.
        prose: Also count locations written in prose ("x=…, y=…", labeled corner pairs).
    """
    found = _candidates(text, refusal_patterns, prose)
    if not found:
        return None
    _, kind, values = max(found, key=lambda c: c[0])
    return kind, values


def _native_point(kind: str, values: tuple) -> tuple[str, Point | None, str | None]:
    """Turn the last candidate into (decision, native point, detail)."""
    if kind == "refusal":
        return REFUSE, None, None
    try:
        numbers = _floats(values)
    except (TypeError, ValueError):
        return INVALID, None, "non-numeric coordinate"
    if any(isinstance(v, bool) for v in values) or not all(math.isfinite(v) for v in numbers):
        return INVALID, None, "non-finite coordinate"
    if all(v == -1 for v in numbers):
        return REFUSE, None, None
    if any(v < 0 for v in numbers):
        return INVALID, None, "negative coordinate"
    if kind == "box":
        if numbers[0] > numbers[2] or numbers[1] > numbers[3]:
            return INVALID, None, "invalid bounding box"
        numbers = ((numbers[0] + numbers[2]) / 2, (numbers[1] + numbers[3]) / 2)
    return CLICK, (numbers[0], numbers[1]), None


def last_action(text: str, click_actions: tuple[str, ...], refusal_action: str) -> str | None:
    """Decision forced by the last tool action of an output: refuse, invalid, or None when a click action."""
    actions = re.findall(_ACTION, text.strip())
    if not actions or actions[-1] in click_actions:
        return None
    return REFUSE if actions[-1] == refusal_action else INVALID


def read(
    text: str,
    *,
    frame: str,
    geometry: Geometry,
    strict: Strict,
    refusal_patterns: tuple[str, ...] = REFUSAL_PATTERNS,
    prose: bool = True,
    forced: str | None = None,
) -> Readout:
    """Read the decision of one output.

    Args:
        text: Raw model output.
        frame: Coordinate frame of the model.
        geometry: Screenshot size and the size the model saw.
        strict: Strict-format reading by the model's native format; used when no location-like value exists.
        refusal_patterns: Patterns of native refusal actions that compete with locations by position.
        prose: Also count locations written in prose.
        forced: Decision already fixed by the model's tool action, if any.
    """
    if forced is not None:
        return Readout(forced, strict=strict.kind, detail="tool action")
    found = last_answer(text, refusal_patterns, prose)
    if found is None:
        kind, native, detail = strict.kind, strict.native, strict.detail
    else:
        kind, native, detail = _native_point(*found)
    if kind != CLICK or native is None:
        return Readout(kind, strict=strict.kind, detail=detail)
    point = to_pixels(native, frame, geometry)
    if not on_screen(point, geometry):
        return Readout(INVALID, native=native, strict=strict.kind, detail="point outside the screenshot")
    return Readout(CLICK, point, native, strict.kind)


_ANSWER = re.compile(r'\{\s*"answer"\s*:\s*"([A-Za-z]+)"\s*\}')


def read_answer(text: str, labels: tuple[str, ...]) -> str | None:
    """Return the label of the last {"answer": "<label>"} object in a response, or None if it is not a label."""
    found = [m.group(1) for m in _ANSWER.finditer(text)]
    return found[-1] if found and found[-1] in labels else None
