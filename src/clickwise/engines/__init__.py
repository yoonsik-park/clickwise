"""Engines: vLLM and transformers for local checkpoints, provider APIs with live and replay transports."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from ..models.base import Model
from .base import Engine, Request, Response, Turn


def make_engine(
    model: Model, name: str | None = None, *, model_path: str | Path | None = None, **options: Any
) -> Engine:
    """Create the engine of a model: its configured one, or `name` (vllm, hf, api)."""
    name = name or model.spec.engine
    if name == "vllm":
        from .vllm import VLLMEngine

        return VLLMEngine(model, model_path, **options)
    if name == "hf":
        from .hf import HFEngine

        return HFEngine(model, model_path, **options)
    if name == "api":
        from .api import APIEngine

        return APIEngine(model, **options)
    raise KeyError(f"unknown engine {name!r}; expected vllm, hf or api")


__all__ = ["Engine", "Request", "Response", "Turn", "make_engine"]
