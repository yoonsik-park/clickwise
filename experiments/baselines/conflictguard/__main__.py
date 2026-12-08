"""Run ConflictGuard on ClickWise with the shipped steering (Fig. 6, Supp. D.3).

    python -m experiments.baselines.conflictguard --model qwen3-vl-8b --out runs/conflictguard/qwen3-vl-8b --gpus 0,1

Writes predictions.jsonl, calls.jsonl, run.json and metrics.json (with gate open rates) to --out.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from collections.abc import Sequence
from pathlib import Path

from clickwise import data, runner, scoring
from clickwise.cli import shard
from clickwise.methods import get_method
from clickwise.models import get_model

from . import steering
from .engine import SteeredHFEngine
from .summarize import summarize

METHODS = ("conflictguard",)


def parser() -> argparse.ArgumentParser:
    """Argument parser of the ConflictGuard run."""
    p = argparse.ArgumentParser(
        prog="python -m experiments.baselines.conflictguard",
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    p.add_argument("--model", required=True, help="model config name, e.g. qwen3-vl-8b")
    p.add_argument("--out", required=True, help="run folder")
    p.add_argument("--steering", help="steering folder (default: the shipped settings of the model)")
    p.add_argument(
        "--methods",
        default=",".join(METHODS),
        help="comma-separated methods; conflictguard-prompt-only runs the prompt without steering",
    )
    p.add_argument("--data", help="ClickWise folder (default: $CLICKWISE_DATA or data/ClickWise)")
    p.add_argument("--split", default="test")
    p.add_argument("--model-path", help="local checkpoint folder (default: Hugging Face cache)")
    p.add_argument("--gpus", help="comma-separated GPU ids; one worker per GPU")
    p.add_argument("--shard", type=shard, help="i/n: run the i-th of n parts of the samples")
    p.add_argument("--limit", type=int, help="run only the first N samples by id")
    p.add_argument("--batch-size", type=int, default=16)
    return p


def _pin_steering(out: Path, chosen: steering.Steering) -> None:
    """Record the steering of a run folder; calls cached under another steering must not be reused."""
    out.mkdir(parents=True, exist_ok=True)
    path, record = out / "steering.json", chosen.describe()
    if path.is_file():
        if json.loads(path.read_text()) != record:
            raise SystemExit(f"{out} holds calls of another steering; use a new --out")
        return
    partial = path.with_suffix(f".{os.getpid()}.tmp")
    partial.write_text(json.dumps(record, indent=2) + "\n")
    partial.replace(path)  # atomic: parallel workers never read a half-written file


def main(argv: Sequence[str] | None = None) -> int:
    """Run ConflictGuard for one model and write its metrics; returns the exit status."""
    raw = list(sys.argv[1:] if argv is None else argv)
    args = parser().parse_args(raw)
    out, methods = Path(args.out), args.methods.split(",")
    samples = sorted(data.load(args.data, args.split), key=lambda s: s.id)[: args.limit]
    chosen = steering.load(args.steering or steering.settings_dir(args.model))
    model, info = get_model(args.model), runner.dataset_info(data.data_root(args.data), args.split, "clickwise")
    runner.check_run_folder(out, model, SteeredHFEngine.name)
    _pin_steering(out, chosen)
    if args.gpus and not args.shard:
        shards = runner.run_parallel("experiments.baselines.conflictguard", raw, args.gpus.split(","))
        runner.finalize(out, model, [get_method(m) for m in methods], samples, "hf", info, shards)
    else:
        index, count = (int(v) for v in (args.shard or "0/1").split("/"))
        engine = SteeredHFEngine(model, chosen, args.model_path)
        try:
            runner.run(
                args.model,
                methods,
                samples,
                out,
                engine=engine,
                shard=(index, count),
                batch_size=args.batch_size,
                dataset=info,
            )
        finally:
            engine.close()
        if count > 1:
            return 0
    metrics = summarize(out, {s.id: s for s in samples})
    (out / "metrics.json").write_text(json.dumps(scoring.finite(metrics), indent=2, allow_nan=False) + "\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
