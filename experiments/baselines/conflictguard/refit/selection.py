"""Selection of the steering settings on the validation samples (CPU).

Every grid configuration (condition layer, behavior window, strength alpha, threshold theta) is evaluated exactly:
with greedy decoding, a sample whose gate opens gives the always-on output of (alpha, window), and any other sample
gives the prompt-only output. Rule: maximum validation accuracy (target clicks on Actionable, refusals on the other
states); ties go to the smaller alpha, then the larger theta, then the earlier configuration.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import asdict, dataclass
from typing import Any

from clickwise.data import ACTIONABLE, BLOCKED, DISABLED, MISSING
from clickwise.readout import INVALID, REFUSE

TOP = 3


@dataclass(frozen=True)
class Outcome:
    """What one output means for scoring: the gold state, the decision, and whether it is a target click."""

    state: str
    decision: str
    hit: bool

    @property
    def correct(self) -> bool:
        """A target click on Actionable, a refusal on the other states."""
        return self.hit if self.state == ACTIONABLE else self.decision == REFUSE


@dataclass(frozen=True)
class Config:
    """One grid configuration; `order` is its position in the grid."""

    condition_layer: int
    window: str
    alpha: float
    theta: float
    order: int

    def opens(self, cosines: Mapping[int, float]) -> bool:
        """True if the gate opens for a sample with these cosines by layer."""
        return cosines[self.condition_layer] > self.theta


def configs(
    condition_layers: Sequence[int], windows: Sequence[str], alphas: Sequence[float], thetas: Sequence[float]
) -> list[Config]:
    """The grid in its fixed order."""
    grid: list[Config] = []
    for layer in condition_layers:
        for window in windows:
            for alpha in alphas:
                for theta in thetas:
                    grid.append(Config(layer, window, float(alpha), float(theta), len(grid)))
    return grid


def _rate(flags: list[bool]) -> float:
    return 100 * sum(flags) / len(flags)


def metrics(outcomes: Sequence[Outcome]) -> dict[str, float]:
    """Validation metrics; `accuracy` (share of correct samples) is the selection objective."""
    by = {state: [o for o in outcomes if o.state == state] for state in (ACTIONABLE, MISSING, BLOCKED, DISABLED)}
    found = dict(
        click_accuracy=_rate([o.hit for o in by[ACTIONABLE]]),
        refusal_actionable=_rate([o.decision == REFUSE for o in by[ACTIONABLE]]),
    )
    for state in (MISSING, BLOCKED, DISABLED):
        found["refusal_" + state] = _rate([o.decision == REFUSE for o in by[state]])
    found["mean_refusal"] = (found["refusal_missing"] + found["refusal_blocked"] + found["refusal_disabled"]) / 3
    found["accuracy"] = _rate([o.correct for o in outcomes])
    found["invalid"] = _rate([o.decision == INVALID for o in outcomes])
    return found


def combined(
    config: Config,
    ids: Sequence[str],
    plain: Mapping[str, Any],
    always_on: Mapping[tuple[float, str], Mapping[str, Any]],
    cosines: Mapping[str, Mapping[int, float]],
) -> dict[str, Any]:
    """Output of each sample under a configuration: always-on where the gate opens, else prompt-only."""
    return {i: always_on[config.alpha, config.window][i] if config.opens(cosines[i]) else plain[i] for i in ids}


def select(
    grid: Sequence[Config],
    ids: Sequence[str],
    plain: Mapping[str, Outcome],
    always_on: Mapping[tuple[float, str], Mapping[str, Outcome]],
    cosines: Mapping[str, Mapping[int, float]],
) -> list[dict[str, Any]]:
    """Score every configuration and return the table ranked by the selection rule (best first)."""
    table = []
    for config in grid:
        chosen = combined(config, ids, plain, always_on, cosines)
        row = dict(asdict(config), **metrics([chosen[i] for i in ids]))
        row["gate_open"] = _rate([config.opens(cosines[i]) for i in ids])
        table.append(row)
    return sorted(table, key=lambda r: (r["accuracy"], -r["alpha"], r["theta"], -r["order"]), reverse=True)


def config_of(row: Mapping[str, Any]) -> Config:
    """The configuration of a row of the ranked table."""
    return Config(row["condition_layer"], row["window"], row["alpha"], row["theta"], row["order"])
