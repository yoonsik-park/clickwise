"""Directions and candidate layers of the refit (CPU): pairwise PCA, behavior windows, condition-layer candidates."""

from __future__ import annotations

import math
import re
from pathlib import Path
from typing import Any

import numpy as np
import yaml

from clickwise.geometry import Geometry, to_native
from clickwise.models.base import Model

GRID = yaml.safe_load((Path(__file__).parent / "grid.yaml").read_text())
_PLACEHOLDER = re.compile(r'(?<![A-Za-z_"])(x1|y1|x2|y2|x|y)(?![A-Za-z_"0-9])')


def pairwise_pca(hidden: np.ndarray) -> tuple[np.ndarray, float]:
    """First principal direction of pair-centered hidden states, oriented from negative to positive.

    Same computation as ConflictGuard's `compute_directions(method="pca_pairwise")`.

    Args:
        hidden: [2N, hidden] states of one layer; even rows are positive, odd rows their negative partners.

    Returns:
        (direction as float32, explained variance ratio of the first component).
    """
    center = (hidden[::2] + hidden[1::2]) / 2
    train = hidden.copy()
    train[::2] -= center
    train[1::2] -= center
    x = np.asarray(train, dtype=np.float64)
    x = x - x.mean(axis=0)
    try:
        _, singular, vt = np.linalg.svd(x, full_matrices=False)
    except np.linalg.LinAlgError:
        # Rarely LAPACK does not converge; the SVD of the transpose gives the same component.
        u, singular, _ = np.linalg.svd(x.T, full_matrices=False)
        vt = u.T
    direction = vt[0].astype(np.float32)
    variance = float((singular**2 / (singular**2).sum())[0])
    projected = hidden @ direction
    if np.mean([projected[2 * i] > projected[2 * i + 1] for i in range(len(hidden) // 2)]) < 0.5:
        direction *= -1
    return direction, variance


def directions(hidden: np.ndarray) -> tuple[np.ndarray, list[float]]:
    """Pairwise-PCA direction of every layer of [2N, layers, hidden] states."""
    found = [pairwise_pca(hidden[:, layer]) for layer in range(hidden.shape[1])]
    return np.stack([d for d, _ in found]), [v for _, v in found]


def _released(model: str) -> dict[str, Any] | None:
    name = GRID["models"][model].get("released")
    return GRID["released"][name] if name else None


def alphas(model: str) -> list[float]:
    """Steering strengths of the grid for a model."""
    return [float(a) for a in GRID["models"][model].get("alphas", GRID["alphas"])]


def windows(model: str, depth: int) -> dict[str, list[int]]:
    """Behavior-window candidates: the two released Qwen windows scaled by depth (a, b), plus the released window
    of the model or its base (p) when it differs from both."""
    found = {
        "a": list(range(round(0.55 * depth), depth)),
        "b": list(range(round(0.42 * depth), round(0.89 * depth) + 1)),
    }
    released = _released(model)
    if released is not None:
        if released["depth"] != depth:
            raise ValueError(f"{model} has {depth} layers; its released values are for {released['depth']}")
        first, last = released["behavior_layers"]
        if list(range(first, last + 1)) not in found.values():
            found["p"] = list(range(first, last + 1))
    return found


def condition_candidates(model: str, variance: list[float]) -> list[int]:
    """Top explained-variance layers among L/2 <= l <= L-2, plus the released C2 layer of the model or its base."""
    depth = len(variance)
    top = sorted(range(math.ceil(depth / 2), depth - 1), key=lambda layer: (-variance[layer], layer))
    found = set(top[: GRID["condition_top"]])
    released = _released(model)
    if released is not None:
        found.add(released["condition_layer"])
    return sorted(found)


def behavior_suffixes(model: Model, geometry: Geometry) -> tuple[str, str]:
    """The model's native refusal and a native click at the screen center (the two behavior examples)."""
    x, y = to_native((geometry.original_width / 2, geometry.original_height / 2), model.spec.frame, geometry)
    values = dict(x=x, y=y, x1=x - 10, y1=y - 10, x2=x + 10, y2=y + 10)
    click = _PLACEHOLDER.sub(lambda m: str(int(round(values[m[1]]))), model.spec.click_format)
    return model.spec.refusal_format, click
