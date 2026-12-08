"""Sentences of the feedback on ineffective clicks (Sec. 4.2, Supp. D.1, E.2).

Calls that answer in the grounding format get a `Feedback:` paragraph before the prompt; calls that review a proposed
click get a history line right after the `Proposed click` line. Text feedback writes each failed click as a point in the
model's own output notation; marker feedback refers to red circles drawn on the screenshot instead.
"""

from __future__ import annotations

import re

from clickwise.geometry import NORMALIZED

EFFECT = "had no effect; the screen did not change."
COUNT = {2: "Two", 3: "Three"}
_PLACEHOLDER = re.compile(r'(?<![A-Za-z_"])(x1|y1|x2|y2|x|y)(?![A-Za-z_"0-9])')

# Marker lines by (failed clicks, circles drawn).
_MARKED = {
    (1, 1): "A previous click, marked by the red circle,",
    (2, 1): "Two previous clicks, both at the spot marked by the red circle,",
    (2, 2): "Two previous clicks, marked by the two red circles,",
    (3, 1): "Three previous clicks, all at the spot marked by the red circle,",
    (3, 2): "Three previous clicks, at the spots marked by the two red circles,",
    (3, 3): "Three previous clicks, marked by the three red circles,",
}


def listed(items: list[str]) -> str:
    """'a and b', 'a, b and c'."""
    return items[0] if len(items) == 1 else ", ".join(items[:-1]) + " and " + items[-1]


def point_notation(click_format: str, shape: str) -> str:
    """The coordinate part of the model's answer format, as a point (box-output models get the point form)."""
    if shape == "box":
        click_format = "[x, y]" if ", " in click_format else "[x,y]"
    match = re.search(r'\{"x":\s*x,\s*"y":\s*y\}', click_format) or re.search(
        r"[\[(]\s*x\s*,\s*y\s*[\])]", click_format
    )
    if match is None:
        raise ValueError(f"no coordinate pair in the answer format {click_format!r}")
    return match[0]


def write_point(notation: str, native: tuple[float, float]) -> str:
    """Fill a point notation with integer coordinates."""
    values = dict(zip("xy", native, strict=True))
    return _PLACEHOLDER.sub(lambda m: str(int(round(values[m[1]]))), notation)


def grounding_line(points: list[str] | None, clicks: int, circles: int = 0) -> str:
    """`Feedback:` paragraph of a grounding-format call: written points, or (marker) the number of circles drawn."""
    if points is None:
        return "Feedback: " + _MARKED[clicks, circles] + " " + EFFECT + "\n\n"
    if clicks == 1:
        return f"Feedback: A previous click at {points[0]} " + EFFECT + "\n\n"
    return f"Feedback: {COUNT[clicks]} previous clicks, at {listed(points)}, " + EFFECT + "\n\n"


def review_line(points: list[str] | None, clicks: int, circles: int = 0) -> str:
    """History line of a review call, placed right after the proposed click."""
    if points is None:
        if clicks == 1:
            return "Before this, a click at the spot marked by the red circle " + EFFECT
        if circles == 1:
            every = "both" if clicks == 2 else "all"
            return (
                f"Before this, {COUNT[clicks].lower()} clicks, {every} at the spot marked by the red circle, " + EFFECT
            )
        spots = f"at the spots marked by the {COUNT[circles].lower()} red circles"
        return f"Before this, {COUNT[clicks].lower()} clicks, {spots}, " + EFFECT
    if clicks == 1:
        return f"Before this, a click at {points[0]} " + EFFECT
    return f"Before this, {COUNT[clicks].lower()} clicks, at {listed(points)}, " + EFFECT


def convention(frame: str, width: int, height: int) -> str:
    """Coordinate convention added to the reasoning call when it states failed clicks as coordinates."""
    if frame == NORMALIZED:
        scale = "both on a 0-to-1000 scale, with 0 <= x < 1000 and 0 <= y < 1000"
        return "Coordinate convention: x is the horizontal coordinate and y is the vertical coordinate, " + scale + "."
    return (
        "Coordinate convention: x is the horizontal pixel coordinate and y is the vertical pixel coordinate "
        f"in the {width}x{height} image, with 0 <= x < {width} and 0 <= y < {height}."
    )
