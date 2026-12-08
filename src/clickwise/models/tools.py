"""Tool-call models: Jedi and GUI-Owl answer with a computer_use tool call."""

from __future__ import annotations

import math
import re
from pathlib import Path
from typing import Any

from ..geometry import Geometry
from ..readout import Readout, last_action, load_json, read
from .base import Model
from .registry import register_model

ASSETS = Path(__file__).parent / "assets"
CLICK_ACTIONS = ("left_click", "mouse_move")


class ToolCallModel(Model):
    """One <tool_call> with a click action and a coordinate, or the model's refusal action."""

    refusal_action = ""

    def _native_value(self, body: str) -> Any:
        match = re.fullmatch(r"<tool_call>\s*(.*?)\s*</tool_call>", body, re.S)
        if not match:
            raise ValueError("expected one JSON tool call")
        value = load_json(match[1])
        if value.get("name") != "computer_use":
            raise ValueError("expected the computer_use tool")
        arguments = value["arguments"]
        action = arguments.get("action")
        if action == self.refusal_action:
            self._check_refusal(arguments)
            return [-1, -1]
        if action not in CLICK_ACTIONS:
            raise ValueError("unsupported action: " + str(action))
        return arguments["coordinate"]

    def _check_refusal(self, arguments: dict) -> None:
        """Raise ValueError if the refusal action is malformed."""


@register_model("jedi")
class Jedi(ToolCallModel):
    """Jedi: resized pixels; refuses with the wait action; the last tool action of an output decides."""

    refusal_action = "wait"
    reasoning_tags = ("think", "grounding_think")

    def system_prompt(self, geometry: Geometry) -> str | None:
        template = (ASSETS / "jedi_system.txt").read_text()
        return template.replace("WIDTH_VALUE", str(geometry.model_width)).replace(
            "HEIGHT_VALUE", str(geometry.model_height)
        )

    def stop_strings(self, stage: str) -> tuple[str, ...]:
        return () if stage == "reason" else ("</tool_call>",)

    def _check_refusal(self, arguments: dict) -> None:
        seconds = arguments.get("time", 0)
        if (
            isinstance(seconds, bool)
            or not isinstance(seconds, int | float)
            or not math.isfinite(seconds)
            or seconds < 0
        ):
            raise ValueError("invalid wait duration")

    def readout(self, text: str, geometry: Geometry) -> Readout:
        forced = last_action(text, (*CLICK_ACTIONS, "click", "click_absolute"), self.refusal_action)
        return read(
            text,
            frame=self.spec.frame,
            geometry=geometry,
            strict=self.strict(text),
            prose=self.spec.prose_locations,
            forced=forced,
        )


@register_model("gui_owl")
class GUIOwl(ToolCallModel):
    """GUI-Owl-1.5: [0,1000] frame; refuses with terminate (status failure)."""

    refusal_action = "terminate"

    def system_prompt(self, geometry: Geometry) -> str | None:
        return (ASSETS / "gui_owl_system.txt").read_text()
