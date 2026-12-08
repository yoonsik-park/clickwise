"""Marker feedback (Supp. E.2): failed clicks drawn as red rings on the screenshot instead of written as coordinates.

A ring is a pure red hollow circle with a 1-pixel white border on both sides, no anti-aliasing. Its radius is 1% of
the short side clipped to [8, 16] pixels; the red line is max(2, round(radius / 5)) pixels wide. A click within one
radius of an earlier circle's center shares that circle, so there can be fewer circles than clicks.
"""

from __future__ import annotations

import hashlib
import os
from pathlib import Path

from PIL import Image, ImageDraw

from clickwise.geometry import Point

RED, WHITE = (255, 0, 0), (255, 255, 255)
BORDER = 1


def ring_radius(width: int, height: int) -> int:
    """Ring radius in pixels: 1% of the short side, clipped to [8, 16]."""
    return min(16, max(8, round(0.01 * min(width, height))))


def _center(point: Point, width: int, height: int) -> tuple[int, int]:
    return min(width - 1, max(0, int(round(point[0])))), min(height - 1, max(0, int(round(point[1]))))


def circles(points: list[Point], width: int, height: int) -> list[int]:
    """Circle index of each click in time order: a click joins the earliest circle whose center is within one radius."""
    radius = ring_radius(width, height)
    centers: list[tuple[int, int]] = []
    out = []
    for point in points:
        cx, cy = _center(point, width, height)
        index = next((i for i, (x, y) in enumerate(centers) if (cx - x) ** 2 + (cy - y) ** 2 <= radius * radius), None)
        if index is None:
            centers.append((cx, cy))
            index = len(centers) - 1
        out.append(index)
    return out


def draw_rings(image: Image.Image, points: list[Point]) -> Image.Image:
    """Draw one ring per circle, at the first click of that circle."""
    width, height = image.size
    radius = ring_radius(width, height)
    red = max(2, round(radius / 5))
    marked = image.copy()
    draw = ImageDraw.Draw(marked)
    first = {}
    for point, index in zip(points, circles(points, width, height), strict=True):
        first.setdefault(index, point)
    for point in first.values():
        if not (0 <= point[0] <= width and 0 <= point[1] <= height):  # edges inside, as in the readout
            raise ValueError(f"failed click {point} is outside the {width}x{height} screenshot")
        cx, cy = _center(point, width, height)
        box = (cx - radius, cy - radius, cx + radius, cy + radius)
        draw.ellipse(box, outline=WHITE, width=red + 2 * BORDER)
        inner = (box[0] + BORDER, box[1] + BORDER, box[2] - BORDER, box[3] - BORDER)
        draw.ellipse(inner, outline=RED, width=red)
    return marked


def marked_screenshot(source: Path, points: list[Point], folder: Path) -> tuple[Path, str]:
    """Write the screenshot with rings as a PNG (once) and return its path and content hash."""
    with Image.open(source) as image:
        marked = draw_rings(image.convert("RGB"), points)
    digest = hashlib.sha256(f"{marked.width}x{marked.height}:".encode() + marked.tobytes()).hexdigest()
    path = folder / f"{digest}.png"
    if not path.is_file():
        folder.mkdir(parents=True, exist_ok=True)
        partial = path.with_suffix(f".{os.getpid()}.tmp")
        marked.save(partial, format="PNG")
        partial.replace(path)  # atomic: parallel workers never read a half-written file
    return path, digest
