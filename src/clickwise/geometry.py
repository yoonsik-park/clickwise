"""Image geometry and coordinate frames (Supp. C)."""

from __future__ import annotations

import math
from dataclasses import dataclass

Point = tuple[float, float]
Box = tuple[float, float, float, float]

NORMALIZED = "normalized_1000"
RESIZED = "resized_pixels"
ORIGINAL = "original_pixels"
FRAMES = (NORMALIZED, RESIZED, ORIGINAL)


@dataclass(frozen=True)
class Geometry:
    """Size of the screenshot and of the image the model sees."""

    original_width: int
    original_height: int
    model_width: int
    model_height: int

    @property
    def resized(self) -> bool:
        """True if the model sees the screenshot at another size than the original."""
        return (self.model_width, self.model_height) != (self.original_width, self.original_height)


def smart_resize(height: int, width: int, *, factor: int, min_pixels: int, max_pixels: int) -> tuple[int, int]:
    """Return the (height, width) a Qwen-VL style image processor resizes to."""
    if height < factor or width < factor:
        raise ValueError(f"image {width}x{height} is smaller than the resize factor {factor}")
    if max(height, width) / min(height, width) > 200:
        raise ValueError(f"aspect ratio of {width}x{height} exceeds 200")
    new_height = round(height / factor) * factor
    new_width = round(width / factor) * factor
    if new_height * new_width > max_pixels:
        beta = math.sqrt(height * width / max_pixels)
        new_height = math.floor(height / beta / factor) * factor
        new_width = math.floor(width / beta / factor) * factor
    elif new_height * new_width < min_pixels:
        beta = math.sqrt(min_pixels / (height * width))
        new_height = math.ceil(height * beta / factor) * factor
        new_width = math.ceil(width * beta / factor) * factor
    return new_height, new_width


def _check_frame(frame: str) -> None:
    if frame not in FRAMES:
        raise ValueError(f"unknown coordinate frame {frame!r}; expected one of {', '.join(FRAMES)}")


def to_pixels(point: Point, frame: str, geometry: Geometry) -> Point:
    """Convert a point in the model's frame to original screenshot pixels."""
    _check_frame(frame)
    x, y = point
    if frame == NORMALIZED:
        return x * geometry.original_width / 1000.0, y * geometry.original_height / 1000.0
    if frame == ORIGINAL and not geometry.resized:
        return float(x), float(y)
    return x * geometry.original_width / geometry.model_width, y * geometry.original_height / geometry.model_height


def to_native(point: Point, frame: str, geometry: Geometry) -> Point:
    """Convert a point in original screenshot pixels to the model's frame."""
    _check_frame(frame)
    x, y = point
    if frame == NORMALIZED:
        return x * 1000 / geometry.original_width, y * 1000 / geometry.original_height
    if frame == ORIGINAL and not geometry.resized:
        return float(x), float(y)
    return x * geometry.model_width / geometry.original_width, y * geometry.model_height / geometry.original_height


def on_screen(point: Point, geometry: Geometry) -> bool:
    """True if the point lies on the screenshot; the right and bottom edges count as inside."""
    return 0 <= point[0] <= geometry.original_width and 0 <= point[1] <= geometry.original_height


def in_box(point: Point | None, box: Box | list[float] | None) -> bool:
    """True if the point lies inside the box; edges count as inside."""
    if point is None or box is None:
        return False
    return box[0] <= point[0] <= box[2] and box[1] <= point[1] <= box[3]
