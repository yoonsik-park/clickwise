"""GTA1: (x,y) points in resized pixels with the official locator system prompt."""

from __future__ import annotations

import re
from typing import Any

from ..geometry import Geometry
from ..readout import PAIR
from .base import Model
from .registry import register_model

SYSTEM = (
    "You are an expert UI element locator. Given a GUI image and a user's element description, provide the "
    "coordinates of the specified element as a single (x,y) point. The image resolution is height {height} and "
    "width {width}. For elements with area, return the center point.\n\nOutput the coordinate pair exactly:\n(x,y)"
)


@register_model("gta1")
class GTA1(Model):
    """GTA1 with its official locator system prompt and `(x,y)` answers."""

    def system_prompt(self, geometry: Geometry) -> str | None:
        return SYSTEM.format(height=geometry.model_height, width=geometry.model_width)

    def _native_value(self, body: str) -> Any:
        match = re.fullmatch(PAIR, body)
        if not match:
            raise ValueError("expected one (x,y) point")
        return [float(match[1]), float(match[2])]
