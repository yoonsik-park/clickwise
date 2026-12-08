"""What the released ConflictGuard code is run with: pinned commit, models, prompt and steering (Supp. D.3)."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

REPOSITORY = "https://github.com/serein356/ConflictGuard"
COMMIT = "ed445a69533cc6e8405a2e0cfec530a2d97e1712"
MAX_NEW_TOKENS = 256


@dataclass(frozen=True)
class ReleasedModel:
    """A ClickWise model that has released ConflictGuard vectors: its key in configs/configs.json and its adapter."""

    name: str
    config_key: str
    adapter: str


MODELS = {
    "qwen3-vl-8b": ReleasedModel("qwen3-vl-8b", "qwen3vl-8b", "qwen3vl"),
    "ui-venus-1.5-8b": ReleasedModel("ui-venus-1.5-8b", "ui-venus-8b", "uivenus"),
}


METHOD = "conflictguard-released"  # method name in the predictions
VARIANT = "feasibility"  # released agent prompt with the Critical Thinking instruction


def steering_spec(config: dict[str, Any], vectors_dir: str) -> dict[str, Any]:
    """Steering arguments of the released evaluation script for one configs.json entry.

    Two conditions (C1 and C2) share one threshold and open the gate with "if c1 or c2 then B1"; the gate compares
    the token-mean hidden state ("mean") and no out-of-distribution normalization is applied.
    """
    return {
        "vectors_dir": vectors_dir,
        "behavior": config["behavior_vector"],
        "strength": float(config["behavior_strength"]),
        "behavior_layers": [int(x) for x in str(config["behavior_layers"]).split(",")],
        "threshold": float(config["condition_threshold"]),
        "conditions": [
            {"file": "conditional_c1.pt", "layer": int(config["condition_c1_layer"])},
            {"file": "conditional_c2.pt", "layer": int(config["condition_c2_layer"])},
        ],
        "comparison": "mean",
        "rule": "if c1 or c2 then B1",
    }
