"""Run methods on the external benchmarks, or summarize their predictions (Sec. 5.3, Supp. D.3, E.4).

    python -m experiments.external run --model qwen3-vl-8b --root data/external --out runs/external/qwen3-vl-8b
    python -m experiments.external summarize --root data/external \
        --predictions runs/external/*/*/predictions.jsonl --out results/external
"""

from __future__ import annotations

import argparse
import csv
import sys
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import yaml
from experiments.analysis import groups, predictions
from experiments.external import summary
from experiments.external.datasets import BENCHMARKS, FOLDERS

from clickwise import runner
from clickwise.cli import shard
from clickwise.data import Sample, load
from clickwise.engines import make_engine
from clickwise.methods import get_method
from clickwise.models import Model, get_model

ENGINE_CONFIG = Path(__file__).with_name("engine.yaml")


def samples(root: str | Path, benchmark: str) -> list[Sample]:
    """Samples of one benchmark under the common root (one folder per benchmark, see FOLDERS)."""
    return load(Path(root) / FOLDERS[benchmark], "test", benchmark)


def engine_options(model: Model, benchmark: str) -> dict[str, Any]:
    """vLLM overrides of engine.yaml for one model and benchmark."""
    config = yaml.safe_load(ENGINE_CONFIG.read_text())[benchmark]
    options = {**config.get("default", {}), **config.get("models", {}).get(model.name, {})}
    if "profile_image" in options:
        width, height = options.pop("profile_image")
        options["limit_mm_per_prompt"] = {"image": {"count": 1, "width": width, "height": height}}
    return options


def _worker_arguments(args: argparse.Namespace, benchmark: str) -> list[str]:
    arguments = ["run", "--model", args.model, "--methods", args.methods]
    arguments += ["--root", args.root, "--out", args.out, "--benchmarks", benchmark]
    arguments += ["--batch-size", str(args.batch_size)]
    for flag, value in (("--engine", args.engine), ("--model-path", args.model_path), ("--limit", args.limit)):
        if value is not None:
            arguments += [flag, str(value)]
    return arguments


def run_benchmark(args: argparse.Namespace, benchmark: str) -> None:
    """Run the methods on one benchmark into its subfolder of `--out`."""
    model, methods = get_model(args.model), args.methods.split(",")
    todo = samples(args.root, benchmark)
    if args.limit:
        todo = sorted(todo, key=lambda s: s.id)[: args.limit]
    out, engine_name = Path(args.out) / benchmark, args.engine or model.spec.engine
    info = {"name": benchmark, "split": "test", "samples": len(todo)}
    if args.gpus and not args.shard:
        gpus, per_worker = args.gpus.split(","), runner.gpus_per_worker(model)
        shards = runner.run_parallel("experiments.external", _worker_arguments(args, benchmark), gpus, per_worker)
        runner.finalize(out, model, [get_method(m) for m in methods], todo, engine_name, info, shards)
        return
    index, count = (int(v) for v in (args.shard or "0/1").split("/"))
    runner.check_run_folder(out, model, engine_name)
    options = engine_options(model, benchmark) if engine_name == "vllm" else {}
    engine = make_engine(model, engine_name, model_path=args.model_path, **options)
    try:
        runner.run(
            model.name,
            methods,
            todo,
            out,
            engine=engine,
            shard=(index, count),
            batch_size=args.batch_size,
            dataset=info,
        )
    finally:
        engine.close()


def _write_csv(path: Path, rows: Sequence[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def summarize(args: argparse.Namespace) -> None:
    """Write the per-model table and the ten-model means of the given predictions."""
    by_id = {s.id: s for b in BENCHMARKS for s in samples(args.root, b)}
    rows = predictions.read(args.predictions)
    present = list(dict.fromkeys(r["model"] for r in rows))
    known = (*groups.MAIN, groups.GLM)
    order = [m for m in known if m in present] + [m for m in present if m not in known]
    per_model = summary.table(rows, by_id, order)
    if not per_model:
        raise SystemExit(
            "python -m experiments.external summarize: the predictions hold no row of the external benchmarks"
        )
    means = summary.group_means(per_model, groups.TEN)
    rejected = summary.rejected_clicks(rows, by_id, order, pooled=groups.TEN)
    out = Path(args.out)
    _write_csv(out / "external.csv", per_model)
    if means:
        _write_csv(out / "external_mean_ten_models.csv", means)
    if rejected:
        _write_csv(out / "external_rejected_clicks.csv", rejected)
    print(f"wrote {len(per_model)} model x method rows to {out / 'external.csv'}")


def parser() -> argparse.ArgumentParser:
    """Argument parser of the `run` and `summarize` commands."""
    root = argparse.ArgumentParser(prog="python -m experiments.external", description=__doc__.splitlines()[0])
    commands = root.add_subparsers(dest="command", required=True)
    run = commands.add_parser("run", help="run methods of one model on the external benchmarks")
    run.add_argument("--model", required=True)
    run.add_argument("--methods", default=",".join(summary.METHODS), help="comma-separated method names")
    run.add_argument("--benchmarks", default=",".join(BENCHMARKS), help="comma-separated: " + ", ".join(BENCHMARKS))
    run.add_argument("--root", required=True, help="folder holding the downloaded benchmarks (README.md)")
    run.add_argument("--out", required=True, help="run folder; one subfolder per benchmark")
    run.add_argument("--engine", choices=("vllm", "hf", "api"))
    run.add_argument("--model-path", help="local checkpoint folder (default: Hugging Face cache)")
    run.add_argument("--gpus", help="comma-separated GPU ids; one data-parallel worker per GPU group")
    run.add_argument("--shard", type=shard, help="i/n: run the i-th of n parts of the samples")
    run.add_argument("--batch-size", type=int, default=64)
    run.add_argument("--limit", type=int, help="run only the first N samples by id of each benchmark")
    score = commands.add_parser(
        "summarize", help="tables of Tab. S12 and Tab. S20 (external columns), rejected clicks on ScreenSpot-Pro"
    )
    score.add_argument("--root", required=True, help="folder holding the downloaded benchmarks")
    score.add_argument("--predictions", nargs="+", required=True, help="predictions.jsonl files")
    score.add_argument("--out", required=True, help="output folder")
    return root


def main(argv: Sequence[str] | None = None) -> int:
    """Command line of the external benchmarks; returns the exit status."""
    args = parser().parse_args(argv)
    if args.command == "summarize":
        summarize(args)
        return 0
    for benchmark in args.benchmarks.split(","):
        run_benchmark(args, benchmark)
    return 0


if __name__ == "__main__":
    sys.exit(main())
