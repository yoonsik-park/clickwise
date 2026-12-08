"""Refit ConflictGuard on the ClickWise calibration split, one model at a time (Supp. C.4).

    python -m experiments.baselines.conflictguard.refit extract  --model M --out OUT --chunk k/n   # GPU, per chunk
    python -m experiments.baselines.conflictguard.refit combine  --model M --out OUT
    python -m experiments.baselines.conflictguard.refit val      --model M --out OUT --chunk k/n   # GPU, per chunk
    python -m experiments.baselines.conflictguard.refit select   --model M --out OUT
    python -m experiments.baselines.conflictguard.refit verify   --model M --out OUT --chunk k/n   # GPU, per chunk
    python -m experiments.baselines.conflictguard.refit finalize --model M --out OUT [--dest DIR]

extract: hidden states of the 132 train pairs (condition: last prompt token of the ConflictGuard prompt, conflict vs
clean; behavior: the clean prompt continued by the native refusal vs a native click). combine: pairwise PCA per layer,
condition-layer candidates and behavior windows. val: gate cosines, prompt-only, vanilla grounding and
always-on outputs on the 186 validation samples. select: every grid configuration scored exactly. verify: the
selected configuration with the real gate. finalize: verify must equal the grid outcome sample by sample; writes
steering.json and vectors.npz (the shipped settings were made this way).
"""

from __future__ import annotations

import argparse
import json
import sys
from collections.abc import Sequence
from pathlib import Path

import numpy as np

from clickwise import data
from clickwise.cli import shard
from clickwise.engines.hf import HFEngine
from clickwise.models import get_model

from ..engine import SteeredHFEngine
from ..steering import Steering
from . import collect, fit

STEPS = ("extract", "combine", "val", "select", "verify", "finalize")


def parser() -> argparse.ArgumentParser:
    """Argument parser of the refit steps."""
    p = argparse.ArgumentParser(
        prog="python -m experiments.baselines.conflictguard.refit",
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    p.add_argument("step", choices=STEPS)
    p.add_argument("--model", required=True, help="model config name")
    p.add_argument("--out", required=True, help="refit folder of this model")
    p.add_argument("--chunk", default="0/1", type=shard, help="k/n: the part of the samples this GPU process runs")
    p.add_argument("--dest", help="finalize: settings folder to write (default: OUT/settings)")
    p.add_argument("--data", help="ClickWise folder (default: $CLICKWISE_DATA or data/ClickWise)")
    p.add_argument("--model-path", help="local checkpoint folder (default: Hugging Face cache)")
    return p


def steering_from(out: Path, condition_layer: int, threshold: float, strength: float, window: str) -> Steering:
    """A steering on the refit's own vectors."""
    base = json.loads((out / "base.json").read_text())
    with np.load(out / "vectors.npz", allow_pickle=False) as arrays:
        condition, behavior = arrays["condition"], arrays["behavior"]
    layers = tuple(base["behavior_windows"][window])
    return Steering(condition_layer, threshold, strength, layers, condition, behavior, base["vectors_sha256"])


def main(argv: Sequence[str] | None = None) -> int:
    """Run one refit step; returns the exit status."""
    args = parser().parse_args(argv)
    out, model = Path(args.out), get_model(args.model)
    out.mkdir(parents=True, exist_ok=True)
    samples = data.load(args.data, "calibration")
    by_id = {s.id: s for s in samples}
    val = [by_id[i] for i in fit.split()["val"]]
    k, n = (int(v) for v in args.chunk.split("/"))
    if args.step == "extract":
        engine = HFEngine(model, args.model_path)
        collect.extract(engine, fit.train_pairs(samples)[k::n], out / f"hidden.{k}")
    elif args.step == "combine":
        fit.combine(out, args.model, len(fit.train_pairs(samples)))
    elif args.step == "val":
        base = json.loads((out / "base.json").read_text())
        first = next(iter(base["behavior_windows"]))
        steering = steering_from(out, base["condition_layers"][0], -1.0, base["alphas"][0], first)
        collect.validation(SteeredHFEngine(model, steering, args.model_path), val, out / "val", (k, n), steering, base)
    elif args.step == "select":
        fit.select_step(out, by_id)
    elif args.step == "verify":
        best = json.loads((out / "candidates.json").read_text())["candidates"][0]
        steering = steering_from(out, best["condition_layer"], best["theta"], best["alpha"], best["window"])
        engine = SteeredHFEngine(model, steering, args.model_path)
        collect.generate(engine, "conflictguard", val, out / "val/verify", (k, n), steering)
    else:
        fit.finalize(out, by_id, Path(args.dest) if args.dest else out / "settings")
    return 0


if __name__ == "__main__":
    sys.exit(main())
