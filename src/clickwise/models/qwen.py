"""Qwen-VL style chat models and their fine-tunes that answer with a plain point or box and have no system prompt."""

from __future__ import annotations

from .base import Model
from .registry import register_model


@register_model("qwen")
class QwenVL(Model):
    """Point or box in JSON syntax, no official grounding system prompt."""
