"""Results by platform and by collection agent (Supp. D.5, Tab. S14 and Tab. S15).

Platform: click accuracy and refusal rates per state on Ubuntu and Android. Collector: each test sample counts for
the agent that collected its task (Claude Code or Codex). The agent rates of each state are reweighted to the
pooled Ubuntu / Android mix of that state, then the gap is Claude Code minus Codex. Intervals: cluster bootstrap over
tasks (2,000 replicates, one draw shared by all models and methods).
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any

import numpy as np
from experiments.analysis.groups import GENERAL, GUI, OPEN_WEIGHT, PROPRIETARY

from clickwise import scoring
from clickwise.data import STATES, Sample
from clickwise.readout import REFUSE

PLATFORMS = ("ubuntu", "android")
METRICS = ("click", "missing", "blocked", "disabled", "mean_refusal", "overall")
GROUPS = {"proprietary": PROPRIETARY, "general-purpose": GENERAL, "gui-specialized": GUI, "open-weight": OPEN_WEIGHT}
SEED, REPLICATES = 20261117, 2000
Rows = Mapping[str, Mapping[str, Any]]


class Breakdown:
    """Per-sample outcomes of several (model, method) cells on the test set, aligned with one sample order."""

    def __init__(self, samples: Sequence[Sample], cells: Mapping[tuple[str, str], Rows]) -> None:
        self.samples = list(samples)
        self.state = np.array([STATES.index(s.state) for s in self.samples])
        self.platform = np.array([PLATFORMS.index(s.meta["platform"]) for s in self.samples])
        self.codex = np.array([s.meta["collector"] == "codex" for s in self.samples], dtype=int)
        tasks = sorted({s.meta["task_id"] for s in self.samples})
        self.task = np.array([tasks.index(s.meta["task_id"]) for s in self.samples])
        self.n_tasks = len(tasks)
        self.correct = {key: self._correct(rows) for key, rows in cells.items()}
        self.weights = np.zeros((4, 2))
        for s in range(4):
            for p in (0, 1):
                self.weights[s, p] = ((self.state == s) & (self.platform == p)).sum() / (self.state == s).sum()

    def _correct(self, rows: Rows) -> np.ndarray:
        """Hit on Actionable, refusal elsewhere."""
        values = []
        for s in self.samples:
            p = rows[s.id]
            values.append(scoring.target_hit(p, s) if s.state == "actionable" else p["decision"] == REFUSE)
        return np.array(values, dtype=float)

    def platform_rates(self, key: tuple[str, str]) -> dict[str, float]:
        """{'<state>|<platform>': rate in %}."""
        return {
            f"{STATES[s]}|{PLATFORMS[p]}": float(
                100 * self.correct[key][(self.state == s) & (self.platform == p)].mean()
            )
            for s in range(4)
            for p in (0, 1)
        }

    def collector_rates(self, key: tuple[str, str], weight: np.ndarray, standardize: bool = True) -> list[np.ndarray]:
        """[Claude Code, Codex] arrays of the METRICS in %, reweighted to the pooled platform mix of each state."""
        x = self.correct[key]
        cell = (self.codex * 4 + self.state) * 2 + self.platform
        num = np.bincount(cell, weights=weight * x, minlength=16)
        den = np.bincount(cell, weights=weight, minlength=16)
        out = []
        for c in (0, 1):
            values = []
            for s in range(4):
                i = (c * 4 + s) * 2
                ok = [p for p in (0, 1) if den[i + p] > 0]  # a replicate can miss a small stratum
                if not ok:
                    rate = float("nan")
                elif standardize:  # renormalize the platform mix over the strata present
                    weights = [self.weights[s, p] for p in ok]
                    rate = sum(w * num[i + p] / den[i + p] for w, p in zip(weights, ok, strict=True)) / sum(weights)
                else:
                    rate = num[i : i + 2].sum() / den[i : i + 2].sum()
                values.append(100 * rate)
            refusal = np.mean(values[1:])
            out.append(np.array([*values, refusal, (values[0] + refusal) / 2]))
        return out

    def gap(self, key: tuple[str, str], weight: np.ndarray) -> np.ndarray:
        """Claude Code minus Codex, per METRIC."""
        claude, codex = self.collector_rates(key, weight)
        return claude - codex

    def bootstrap_gaps(self) -> dict[tuple[str, str], np.ndarray]:
        """(REPLICATES, 6) gap draws per cell, resampling tasks."""
        rng = np.random.default_rng(SEED)
        draws = {key: np.zeros((REPLICATES, len(METRICS))) for key in self.correct}
        for b in range(REPLICATES):
            pick = rng.integers(0, self.n_tasks, self.n_tasks)
            weight = np.bincount(pick, minlength=self.n_tasks)[self.task].astype(float)
            for key in self.correct:
                draws[key][b] = self.gap(key, weight)
        return draws


def _interval(values: np.ndarray) -> list[float]:
    """95% percentile interval over the draws that have a value; NaN when none has."""
    values = values[~np.isnan(values)]
    if not values.size:
        return [float("nan"), float("nan")]
    return [float(np.percentile(values, 2.5)), float(np.percentile(values, 97.5))]


def _intervals(draws: np.ndarray) -> list[list[float]]:
    return [_interval(draws[:, j]) for j in range(draws.shape[1])]


def platform_table(data: Breakdown, models: Sequence[str], methods: Sequence[str]) -> dict[str, Any]:
    """Per-model and group-mean rates by state and platform, with the sample counts."""
    per_model = {f"{m}|{me}": data.platform_rates((m, me)) for m in models for me in methods}
    group_means = {}
    for group, names in GROUPS.items():
        if group == "open-weight" or not all(f"{n}|{methods[0]}" in per_model for n in names):
            continue
        for me in methods:
            cells = [per_model[f"{n}|{me}"] for n in names]
            group_means[f"{group}|{me}"] = {k: float(np.mean([c[k] for c in cells])) for k in cells[0]}
    counts = {
        f"{STATES[s]}|{PLATFORMS[p]}": int(((data.state == s) & (data.platform == p)).sum())
        for s in range(4)
        for p in (0, 1)
    }
    return {"n": counts, "models": per_model, "group_means": group_means}


def collector_table(data: Breakdown, models: Sequence[str], methods: Sequence[str]) -> dict[str, Any]:
    """Collector gaps per model and group with bootstrap intervals, agent rates, and contrasts with the open models."""
    ones = np.ones(len(data.samples))
    keys = [(m, me) for m in models for me in methods]
    gaps = {key: data.gap(key, ones) for key in keys}
    draws = data.bootstrap_gaps()
    point = {}
    for key in keys:
        standardized, raw = data.collector_rates(key, ones), data.collector_rates(key, ones, standardize=False)
        point["|".join(key)] = {
            "claude_code": standardized[0].tolist(),
            "codex": standardized[1].tolist(),
            "raw_claude_code": raw[0].tolist(),
            "raw_codex": raw[1].tolist(),
        }
    out: dict[str, Any] = {
        "n": {STATES[s]: [int(((data.state == s) & (data.codex == c)).sum()) for c in (0, 1)] for s in range(4)},
        "n_tasks": data.n_tasks,
        "platform_by_collector": {
            f"{('claude_code', 'codex')[c]}|{STATES[s]}": [
                int(((data.codex == c) & (data.state == s) & (data.platform == p)).sum()) for p in (0, 1)
            ]
            for c in (0, 1)
            for s in range(4)
        },
        "rates": point,
        "gaps": {"|".join(k): {"gap": gaps[k].tolist(), "ci": _intervals(draws[k])} for k in keys},
        "groups": {},
        "contrast": {},
    }
    for me in methods:
        for group, names in GROUPS.items():
            if not set(names) <= set(models):
                continue
            g = np.mean([gaps[n, me] for n in names], axis=0)
            gb = np.mean([draws[n, me] for n in names], axis=0)
            out["groups"][f"{group}|{me}"] = {
                "gap": g.tolist(),
                "ci": _intervals(gb),
                "claude_code": np.mean([point[f"{n}|{me}"]["claude_code"] for n in names], axis=0).tolist(),
                "codex": np.mean([point[f"{n}|{me}"]["codex"] for n in names], axis=0).tolist(),
                "gap_min": np.min([gaps[n, me] for n in names], axis=0).tolist(),
                "gap_max": np.max([gaps[n, me] for n in names], axis=0).tolist(),
            }
        if set(PROPRIETARY + OPEN_WEIGHT) <= set(models):
            out["contrast"][me] = _contrast(gaps, draws, models, me)
    return out


def _contrast(gaps: Mapping, draws: Mapping, models: Sequence[str], method: str) -> dict[str, Any]:
    """Gap of each proprietary model (and GLM) minus the mean gap of the 12 open-weight models."""
    open_gap = np.mean([gaps[m, method] for m in OPEN_WEIGHT], axis=0)
    open_draws = np.mean([draws[m, method] for m in OPEN_WEIGHT], axis=0)
    out: dict[str, Any] = {
        "open_weight_mean_gap": open_gap.tolist(),
        "open_weight_gap_ci": _intervals(open_draws),
        "open_weight_gap_min": np.min([gaps[m, method] for m in OPEN_WEIGHT], axis=0).tolist(),
        "open_weight_gap_max": np.max([gaps[m, method] for m in OPEN_WEIGHT], axis=0).tolist(),
    }
    for m in [m for m in models if m not in OPEN_WEIGHT]:
        out[m] = {"diff": (gaps[m, method] - open_gap).tolist(), "ci": _intervals(draws[m, method] - open_draws)}
    claude = [m for m in PROPRIETARY if m.startswith("claude")]
    diff = np.mean([gaps[m, method] - open_gap for m in claude], axis=0)
    diff_draws = np.mean([draws[m, method] - open_draws for m in claude], axis=0)
    out["claude_models_vs_open_weight"] = {"diff": diff.tolist(), "ci": _intervals(diff_draws)}
    gpt = "gpt-6.1-sol"
    out["gpt_vs_open_weight"] = {
        "diff": (-(gaps[gpt, method] - open_gap)).tolist(),
        "ci": _intervals(-(draws[gpt, method] - open_draws)),
    }
    overall = {m: gaps[m, method][5] for m in PROPRIETARY + OPEN_WEIGHT}
    out["overall_gap_rank"] = {m: int(1 + sum(v > overall[m] for v in overall.values())) for m in PROPRIETARY}
    return out
