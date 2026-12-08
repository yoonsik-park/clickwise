"""CPU steps of the refit: combine (directions), select (grid on validation), finalize (check and write settings)."""

from __future__ import annotations

import hashlib
import json
import shutil
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import numpy as np

from clickwise.data import Sample
from clickwise.scoring import target_hit

from ..method import STEERED
from . import directions as D
from .selection import TOP, Outcome, combined, config_of, configs, metrics, select

SPLIT = Path(__file__).parent / "split.json"


def split() -> dict[str, list[str]]:
    """The fixed train/validation split of the calibration samples (pairs stay on one side)."""
    return json.loads(SPLIT.read_text())


def train_pairs(samples: Sequence[Sample]) -> list[tuple[Sample, Sample]]:
    """(clean, conflict) pairs on one screen: Missing with its Actionable pair, and each Blocked or Disabled sample with
    its Actionable same-screen counterpart (`twin_of`)."""
    by_id, train = {s.id: s for s in samples}, set(split()["train"])
    pairs = []
    for s in samples:
        if s.id not in train:
            continue
        if s.state == "missing":
            pairs.append((by_id[s.meta["pair_id"]], s))
        elif s.meta.get("twin_of"):
            pairs.append((s, by_id[s.meta["twin_of"]]))
    return pairs


def _rows(folder: Path, stem: str) -> list[dict[str, Any]]:
    """Rows of a run folder: its shard files if any, else the merged file."""
    paths = sorted(folder.glob(f"{stem}.shard-*.jsonl")) or [folder / f"{stem}.jsonl"]
    return [json.loads(line) for path in paths for line in path.read_text().splitlines()]


def combine(out: Path, model: str, expected_pairs: int) -> dict[str, Any]:
    """Fit the directions from the extracted hidden states; write vectors.npz and base.json."""
    files = sorted(out.glob("hidden.*.npz"))
    meta = [json.loads(f.with_suffix(".json").read_text()) for f in files]
    if sum(m["pairs"] for m in meta) != expected_pairs:
        raise SystemExit("extract is incomplete")
    rows: dict[str, list[np.ndarray]] = {"condition": [], "behavior": []}
    for f in files:
        with np.load(f, allow_pickle=False) as arrays:
            for name in rows:
                rows[name].append(arrays[name])
    condition, c_variance = D.directions(np.concatenate(rows["condition"]))
    behavior, b_variance = D.directions(np.concatenate(rows["behavior"]))
    np.savez(out / "vectors.npz", behavior=behavior, condition=condition)
    base = dict(
        vectors_sha256=hashlib.sha256((out / "vectors.npz").read_bytes()).hexdigest(),
        condition_layers=D.condition_candidates(model, c_variance),
        behavior_windows=D.windows(model, len(c_variance)),
        alphas=D.alphas(model),
        thetas=[float(t) for t in D.GRID["thetas"]],
        train_pairs=expected_pairs,
        behavior_examples=dict(refusal=meta[0]["refusal"], click=meta[0]["click"]),
        explained_variance=dict(condition=c_variance, behavior=b_variance),
    )
    (out / "base.json").write_text(json.dumps(base, indent=1))
    return base


def outcomes(rows: Sequence[Mapping[str, Any]], samples: Mapping[str, Sample]) -> dict[str, Outcome]:
    """Scoring outcome of each prediction row, by sample id."""
    return {r["id"]: Outcome(samples[r["id"]].state, r["decision"], target_hit(r, samples[r["id"]])) for r in rows}


def cosines(out: Path) -> dict[str, dict[int, float]]:
    """Gate cosines of the validation samples at each candidate layer, read from the gate files of a folder."""
    rows = [json.loads(line) for path in sorted(out.glob("gate.*.jsonl")) for line in path.read_text().splitlines()]
    return {r["id"]: {int(c): v for c, v in r["cosine"].items()} for r in rows}


def always_on_name(alpha: float, window: str) -> str:
    """Folder of the always-on validation run of one (alpha, window)."""
    return f"always_on_a{alpha:g}_w{window}"


def select_step(out: Path, samples: Mapping[str, Sample]) -> dict[str, Any]:
    """Score the whole grid on the validation samples; write candidates.json with the top configurations."""
    base, ids = json.loads((out / "base.json").read_text()), split()["val"]
    plain = outcomes(_rows(out / "val/prompt_only", "predictions"), samples)
    always = {
        (alpha, window): outcomes(_rows(out / "val" / always_on_name(alpha, window), "predictions"), samples)
        for window in base["behavior_windows"]
        for alpha in base["alphas"]
    }
    grid = configs(base["condition_layers"], list(base["behavior_windows"]), base["alphas"], base["thetas"])
    ranked = select(grid, ids, plain, always, cosines(out / "val"))
    grounding = outcomes(_rows(out / "val/grounding", "predictions"), samples)
    found = dict(
        configs=len(ranked),
        configs_with_gate_open=sum(r["gate_open"] > 0 for r in ranked),
        candidates=ranked[:TOP],
        prompt_only=metrics([plain[i] for i in ids]),
        grounding=metrics([grounding[i] for i in ids]),
    )
    (out / "candidates.json").write_text(json.dumps(found, indent=1))
    return found


def settings(base: Mapping[str, Any], found: Mapping[str, Any], real: Mapping[str, float], samples: int) -> dict:
    """The steering.json of a fitted model: the selected settings and the record of how they were chosen."""
    best = found["candidates"][0]
    return dict(
        vectors="vectors.npz",
        vectors_sha256=base["vectors_sha256"],
        condition_layer=best["condition_layer"],
        threshold=best["theta"],
        strength=best["alpha"],
        behavior_layers=base["behavior_windows"][best["window"]],
        fit=dict(
            train_pairs=base["train_pairs"],
            behavior_examples=base["behavior_examples"],
            condition_layer_candidates=base["condition_layers"],
            behavior_windows=base["behavior_windows"],
            alphas=base["alphas"],
            thetas=base["thetas"],
            validation_samples=samples,
            configs=found["configs"],
            configs_with_gate_open=found["configs_with_gate_open"],
            candidates=found["candidates"],
            validation={
                "conflictguard": dict(real),
                "conflictguard-prompt-only": found["prompt_only"],
                "vanilla-grounding": found["grounding"],
            },
            explained_variance=base["explained_variance"],
        ),
    )


def finalize(out: Path, samples: Mapping[str, Sample], dest: Path) -> dict[str, Any]:
    """Check the real-gate validation run against the grid outcome sample by sample, then write the settings."""
    base = json.loads((out / "base.json").read_text())
    found = json.loads((out / "candidates.json").read_text())
    ids = split()["val"]
    config = config_of(found["candidates"][0])
    gate = _gates(out / "val/verify")
    real = {r["id"]: r for r in _rows(out / "val/verify", "predictions")}
    plain = {r["id"]: r for r in _rows(out / "val/prompt_only", "predictions")}
    always = {
        (alpha, window): {r["id"]: r for r in _rows(out / "val" / always_on_name(alpha, window), "predictions")}
        for window in base["behavior_windows"]
        for alpha in base["alphas"]
    }
    cos = cosines(out / "val")
    expected = combined(config, ids, plain, always, cos)
    same = sum(real[i]["outputs"][0]["text"] == expected[i]["outputs"][0]["text"] for i in ids)
    gates = sum(
        gate[i]["open"] == config.opens(cos[i]) and abs(gate[i]["cosine"] - cos[i][config.condition_layer]) < 1e-4
        for i in ids
    )
    if same != len(ids) or gates != len(ids):
        raise SystemExit(f"real gate differs from the grid: outputs {same}/{len(ids)}, gates {gates}/{len(ids)}")
    real_metrics = metrics(list(outcomes(list(real.values()), samples).values()))
    real_metrics["gate_open"] = 100 * sum(gate[i]["open"] for i in ids) / len(ids)
    dest.mkdir(parents=True, exist_ok=True)
    shutil.copy2(out / "vectors.npz", dest / "vectors.npz")
    record = settings(base, found, real_metrics, len(ids))
    (dest / "steering.json").write_text(json.dumps(record, indent=1) + "\n")
    return record


def _gates(folder: Path) -> dict[str, dict[str, Any]]:
    return {r["id"]: r["response"]["extra"]["steering"] for r in _rows(folder, "calls") if r["stage"] == STEERED}
