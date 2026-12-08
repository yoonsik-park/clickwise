"""Run an ablation for one model.

Example: python -m experiments.ablations --config refusal_bar --model qwen3-vl-8b --out runs/bar
"""

from __future__ import annotations

import argparse
import json
import sys
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import yaml

from clickwise import runner, scoring
from clickwise.cli import shard
from clickwise.data import Sample, data_root, load
from clickwise.engines import make_engine
from clickwise.methods import get_method
from clickwise.models import get_model

from .probe import REFUSES_ON
from .refusal_bar import canvas_sample
from .summary import refusal_bar_metrics, separation

HERE = Path(__file__).parent


def load_config(name_or_path: str) -> dict[str, Any]:
    """An ablation config: a name in configs/ or a YAML file."""
    path = Path(name_or_path)
    return yaml.safe_load((path if path.is_file() else HERE / "configs" / f"{name_or_path}.yaml").read_text())


def on_target(model, samples: list[Sample], engine, store, batch_size: int) -> list[Sample]:
    """Samples whose Grounding w/o refusal click is inside the target box (the probe cohort)."""
    keep = set()
    base = get_method("grounding-without-refusal")
    for start in range(0, len(samples), batch_size):
        for sample, _, decision in runner.decide_all(model, [base], samples[start : start + batch_size], engine, store):
            if scoring.target_hit({"decision": decision.kind, "point": decision.point}, sample):
                keep.add(sample.id)
    return [s for s in samples if s.id in keep]


def run(args: argparse.Namespace, config: dict[str, Any]) -> None:
    """Run one shard (or all samples) and write its predictions and run cache."""
    model = get_model(args.model)
    index, count = (int(v) for v in (args.shard or "0/1").split("/"))
    samples = [s for s in sorted(load(args.data, args.split), key=lambda s: s.id) if s.state in config["states"]]
    samples = samples[index::count]
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    runner.check_run_folder(out, model, args.engine or model.spec.engine)
    if config.get("canvas"):
        samples = [canvas_sample(s, out / "canvas") for s in samples]
    store = runner.call_store(out, index, count)
    engine = make_engine(model, args.engine, model_path=args.model_path)
    rows = []
    try:
        if config.get("cohort") == "on_target":
            samples = on_target(model, samples, engine, store, args.batch_size)
        methods = [get_method(name) for name in config["methods"]]
        for start in range(0, len(samples), args.batch_size):
            batch = samples[start : start + args.batch_size]
            for sample, method, decision in runner.decide_all(model, methods, batch, engine, store):
                row = runner.prediction_row(model, method, sample, decision)
                rows.append(row | dict(setting=config["name"]))
    finally:
        engine.close()
    (out / f"predictions{runner.shard_suffix(index, count)}.jsonl").write_text(
        "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows)
    )


def metrics(config: dict[str, Any], rows: list[dict], samples: dict[str, Sample]) -> dict[str, Any]:
    """Metrics per method: probe separation, refusal bar readouts, or the benchmark metrics of a review variant."""
    out: dict[str, Any] = {}
    for name in config["methods"]:
        own = [r for r in rows if r["method"] == name]
        if config.get("cohort") == "on_target" and name in REFUSES_ON:
            margins = {r["id"]: r["margin"] for r in own if r["margin"] is not None}
            yes_refuses = REFUSES_ON[name] == "Yes"
            platforms = sorted({samples[i].meta.get("platform") for i in margins})
            out[name] = {"all": separation(margins, samples, yes_refuses)} | {
                p: separation(
                    {i: m for i, m in margins.items() if samples[i].meta.get("platform") == p}, samples, yes_refuses
                )
                for p in platforms
            }
        elif config.get("canvas"):
            out[name] = refusal_bar_metrics(own, samples)
        else:
            out[name] = scoring.summarize(own, samples)
            rate, count = scoring.correct_clicks_rejected(own, samples)
            out[name] |= dict(correct_clicks_rejected=rate, correct_clicks=count)
    return out


def finalize(args: argparse.Namespace, config: dict[str, Any], shards: int = 1) -> None:
    """Merge the shards of this run, then write run.json and metrics.json."""
    out = Path(args.out)
    rows = runner.merge_shards(out, shards)
    samples = {s.id: s for s in load(args.data, args.split)}
    model = get_model(args.model)
    info = runner.run_info(
        model,
        [get_method(m) for m in config["methods"]],
        args.engine or model.spec.engine,
        runner.dataset_info(data_root(args.data), args.split, "clickwise"),
    )
    (out / "run.json").write_text(json.dumps(info | dict(ablation=config["name"]), indent=2) + "\n")
    result = scoring.finite(metrics(config, rows, samples))
    (out / "metrics.json").write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")


def main(argv: Sequence[str] | None = None) -> int:
    """Command line of the ablations; returns the exit status."""
    raw = list(sys.argv[1:] if argv is None else argv)
    parser = argparse.ArgumentParser(
        prog="python -m experiments.ablations",
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument("--config", required=True, help="refusal_bar, without_reviewer_role, probe, or a YAML file")
    parser.add_argument("--model", required=True)
    parser.add_argument("--out", required=True, help="run folder")
    parser.add_argument("--data", help="ClickWise folder (default: $CLICKWISE_DATA or data/ClickWise)")
    parser.add_argument("--split", default="test")
    parser.add_argument("--engine", choices=("vllm", "hf", "api"))
    parser.add_argument("--model-path", help="local checkpoint folder")
    parser.add_argument("--gpus", help="comma-separated GPU ids; one worker per GPU group")
    parser.add_argument("--shard", type=shard, help="i/n: run the i-th of n parts of the samples")
    parser.add_argument("--batch-size", type=int, default=64)
    args = parser.parse_args(raw)
    config = load_config(args.config)
    shards = 1
    if args.gpus and not args.shard:
        per_worker = runner.gpus_per_worker(get_model(args.model))
        shards = runner.run_parallel("experiments.ablations", raw, args.gpus.split(","), per_worker)
    else:
        run(args, config)
    if not args.shard or args.shard.endswith("/1"):
        finalize(args, config, shards)
    return 0


if __name__ == "__main__":
    sys.exit(main())
