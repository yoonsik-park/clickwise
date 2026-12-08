"""Model registry: the model configs (clickwise/configs/models/*.yaml) bound to their family class."""

from __future__ import annotations

import os
from collections.abc import Callable
from pathlib import Path

import yaml

from .base import Model, ModelSpec

_FAMILIES: dict[str, type[Model]] = {}


def register_model(family: str) -> Callable[[type[Model]], type[Model]]:
    """Class decorator that registers a model family under the name used in the model configs."""

    def decorator(cls: type[Model]) -> type[Model]:
        _FAMILIES[family] = cls
        return cls

    return decorator


def config_dir() -> Path:
    """Directory of the model configs: $CLICKWISE_CONFIGS/models, or the configs/models shipped with the package."""
    root = os.environ.get("CLICKWISE_CONFIGS")
    return (Path(root) if root else Path(__file__).resolve().parents[1] / "configs") / "models"


def list_models() -> list[str]:
    """Names of all configured models."""
    return sorted(path.stem for path in config_dir().glob("*.yaml"))


def load_spec(name: str) -> ModelSpec:
    """Read one model config."""
    path = config_dir() / f"{name}.yaml"
    if not path.is_file():
        raise KeyError(f"unknown model {name!r}; available: {', '.join(list_models())}")
    return ModelSpec(**yaml.safe_load(path.read_text()))


def get_model(name: str) -> Model:
    """Return the model interface for a configured model name."""
    spec = load_spec(name)
    if spec.family not in _FAMILIES:
        raise KeyError(f"model family {spec.family!r} is not registered")
    return _FAMILIES[spec.family](spec)
