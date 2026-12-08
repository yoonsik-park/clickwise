"""Transformers engine with ConflictGuard steering on the calls of the steered stage."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from clickwise.engines.base import Request, Response
from clickwise.engines.hf import HFEngine
from clickwise.models.base import Model

from .method import STEERED
from .steering import Hooks, Steering


class SteeredHFEngine(HFEngine):
    """`HFEngine` whose steered-stage calls run under a steering; other calls are unchanged.

    The gate is decided on the exact model inputs of the call, then generation runs with the injection hooks if it
    opened. The gate record is returned in `Response.extra["steering"]`.
    """

    def __init__(
        self, model: Model, steering: Steering, model_path: str | Path | None = None, device: str = "cuda:0"
    ) -> None:
        super().__init__(model, model_path, device)
        self.use(steering)

    def use(self, steering: Steering) -> None:
        """Steer later calls with another steering (the refit swaps settings without reloading the model)."""
        self.hooks = Hooks(self.network, steering)

    def _one(self, request: Request) -> Response:
        if request.stage != STEERED:
            return super()._one(request)
        generate, record = self.network.generate, {}

        def steered(**kwargs: Any) -> Any:
            inputs = {key: value for key, value in kwargs.items() if hasattr(value, "dim")}  # model inputs are tensors
            with self.hooks.active(inputs) as gate:
                record.update(gate)
                return generate(**kwargs)

        self.network.generate = steered
        try:
            response = super()._one(request)
        finally:
            del self.network.generate
        response.extra["steering"] = record
        return response
