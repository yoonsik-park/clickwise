"""Run a feedback setting for one model.

Example: python -m experiments.feedback --model qwen3-vl-8b --setting feedback --out runs/feedback
"""

from __future__ import annotations

import argparse
import json
import sys
from collections.abc import Sequence
from pathlib import Path

from clickwise import runner, scoring
from clickwise.cli import shard
from clickwise.data import data_root, load
from clickwise.engines import make_engine
from clickwise.methods import get_method
from clickwise.models import get_model

from .rounds import Setting, feedback_rounds, first_clicks, load_setting
from .summary import by_state, near_miss_metrics


def run(args: argparse.Namespace, setting: Setting) -> Path:
    """Run one shard (or all samples) and write its predictions and run cache."""
    model = get_model(args.model)
    index, count = (int(v) for v in (args.shard or "0/1").split("/"))
    samples = sorted(load(args.data, "test"), key=lambda s: s.id)
    first = first_clicks(setting, samples)
    mine = [s for s in samples if s.id in first][index::count]
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    runner.check_run_folder(out, model, args.engine or model.spec.engine)
    store = runner.call_store(out, index, count)
    engine = make_engine(model, args.engine, model_path=args.model_path)
    rows = []
    try:
        for name in setting.methods:
            method = get_method(name)
            for number, sample, decision, shown in feedback_rounds(
                model,
                method,
                mine,
                first,
                engine,
                store,
                rounds=setting.rounds,
                marker=setting.marker,
                marker_folder=out / "markers",
                batch_size=args.batch_size,
            ):
                row = runner.prediction_row(model, method, sample, decision)
                rows.append(
                    row | dict(setting=setting.name, round=number, failed_clicks=[list(p) for p in shown.points])
                )
    finally:
        engine.close()
    path = out / f"predictions{runner.shard_suffix(index, count)}.jsonl"
    path.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows))
    return path


def finalize(args: argparse.Namespace, setting: Setting, shards: int = 1) -> None:
    """Merge the shards of this run, then write run.json and metrics.json."""
    out = Path(args.out)
    rows = runner.merge_shards(out, shards)
    samples = {s.id: s for s in load(args.data, "test")}
    metrics = {}
    for name in setting.methods:
        own = [r for r in rows if r["method"] == name]
        metrics[name] = (
            near_miss_metrics(own, samples) if setting.rounds == 1 else by_state(own, samples, setting.rounds)
        )
    model = get_model(args.model)
    info = runner.run_info(
        model,
        [get_method(m) for m in setting.methods],
        args.engine or model.spec.engine,
        runner.dataset_info(data_root(args.data), "test", "clickwise"),
    )
    (out / "run.json").write_text(json.dumps(info | dict(setting=setting.name), indent=2) + "\n")
    (out / "metrics.json").write_text(json.dumps(scoring.finite(metrics), indent=2, allow_nan=False) + "\n")


def main(argv: Sequence[str] | None = None) -> int:
    """Command line of the feedback settings; returns the exit status."""
    raw = list(sys.argv[1:] if argv is None else argv)
    parser = argparse.ArgumentParser(
        prog="python -m experiments.feedback", description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--model", required=True)
    parser.add_argument("--setting", required=True, help="feedback, marker, near_miss, or a YAML file")
    parser.add_argument("--out", required=True, help="run folder")
    parser.add_argument("--data", help="ClickWise folder (default: $CLICKWISE_DATA or data/ClickWise)")
    parser.add_argument("--engine", choices=("vllm", "hf", "api"))
    parser.add_argument("--model-path", help="local checkpoint folder")
    parser.add_argument("--gpus", help="comma-separated GPU ids; one worker per GPU group")
    parser.add_argument("--shard", type=shard, help="i/n: run the i-th of n parts of the cohort")
    parser.add_argument("--batch-size", type=int, default=64)
    args = parser.parse_args(raw)
    setting = load_setting(args.setting)
    shards = 1
    if args.gpus and not args.shard:
        per_worker = runner.gpus_per_worker(get_model(args.model))
        shards = runner.run_parallel("experiments.feedback", raw, args.gpus.split(","), per_worker)
    else:
        run(args, setting)
    if not args.shard or args.shard.endswith("/1"):
        finalize(args, setting, shards)
    return 0


if __name__ == "__main__":
    sys.exit(main())
