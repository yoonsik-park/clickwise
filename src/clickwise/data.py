"""ClickWise samples and dataset adapters (Sec. 3).

A sample is one instruction on one screenshot with its state: Actionable, Missing, Blocked, or Disabled.
The state and the boxes are gold labels: scoring reads them, prompts never do.
"""

from __future__ import annotations

import json
import os
from collections.abc import Callable, Mapping
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from .geometry import Box

ACTIONABLE, MISSING, BLOCKED, DISABLED = "actionable", "missing", "blocked", "disabled"
STATES = (ACTIONABLE, MISSING, BLOCKED, DISABLED)
REFUSAL_STATES = (MISSING, BLOCKED, DISABLED)


@dataclass(frozen=True)
class Sample:
    """One instruction on one screenshot."""

    id: str
    instruction: str
    image: Path
    width: int
    height: int
    state: str
    target_box: Box | None = None
    split: str = "test"
    image_sha256: str | None = None
    meta: Mapping[str, Any] = field(default_factory=dict)


Loader = Callable[[Path, str], list[Sample]]
_DATASETS: dict[str, Loader] = {}


def register_dataset(name: str) -> Callable[[Loader], Loader]:
    """Register a dataset adapter: a function (root, split) -> samples."""

    def decorator(loader: Loader) -> Loader:
        _DATASETS[name] = loader
        return loader

    return decorator


def list_datasets() -> list[str]:
    """Names of all registered dataset adapters."""
    return sorted(_DATASETS)


def data_root(root: str | Path | None = None) -> Path:
    """Dataset location: the argument, else $CLICKWISE_DATA, else ./data/ClickWise."""
    return Path(root or os.environ.get("CLICKWISE_DATA") or "data/ClickWise")


_CORE_FIELDS = ("id", "instruction", "image", "width", "height", "state", "target_box", "split", "image_sha256")


@register_dataset("clickwise")
def _load_clickwise(root: Path, split: str) -> list[Sample]:
    path = root / "annotations" / f"{split}.jsonl"
    if not path.is_file():
        raise FileNotFoundError(f"{path} not found; set --data or CLICKWISE_DATA to the ClickWise folder")
    samples = []
    for line in path.read_text().splitlines():
        row = json.loads(line)
        box = row["target_box"]
        samples.append(
            Sample(
                id=row["id"],
                instruction=row["instruction"],
                image=root / row["image"],
                width=row["width"],
                height=row["height"],
                state=row["state"],
                target_box=(box[0], box[1], box[2], box[3]) if box else None,
                split=row["split"],
                image_sha256=row["image_sha256"],
                meta={k: v for k, v in row.items() if k not in _CORE_FIELDS},
            )
        )
    return samples


def load(root: str | Path | None = None, split: str = "test", dataset: str = "clickwise") -> list[Sample]:
    """Load the samples of one split.

    Args:
        root: Dataset folder; defaults to $CLICKWISE_DATA, then data/ClickWise.
        split: "test" (3,473 samples) or "calibration" (450 samples) for ClickWise.
        dataset: Name of a registered dataset adapter.
    """
    if dataset not in _DATASETS:
        raise KeyError(f"unknown dataset {dataset!r}; available: {', '.join(list_datasets())}")
    return _DATASETS[dataset](data_root(root), split)
