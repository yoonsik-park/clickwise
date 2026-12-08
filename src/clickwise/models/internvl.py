"""InternVL3.5: [[x1, y1, x2, y2]] boxes on a [0,1000] scale; the image is not resized by a patch grid."""

from __future__ import annotations

from ..geometry import Geometry
from .base import Model
from .registry import register_model

# Default system prompt of the official conversation template.
SYSTEM = "你是书生·万象，英文名是InternVL，是由上海人工智能实验室、清华大学及多家合作单位联合开发的多模态大语言模型。"


@register_model("internvl")
class InternVL(Model):
    """InternVL3.5 with the default system prompt of its official conversation template."""

    def system_prompt(self, geometry: Geometry) -> str | None:
        return SYSTEM
