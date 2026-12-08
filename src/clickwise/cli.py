"""Command line: clickwise run | score | render-prompt | list."""

from __future__ import annotations

import argparse
import importlib
import json
import os
import sys
from collections.abc import Sequence
from pathlib import Path

from . import prompts, runner, scoring
from .data import Sample, data_root, list_datasets, load
from .methods import get_method, list_methods
from .models import get_model, list_models, load_spec


def _add_data(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--data", help="dataset folder (default: $CLICKWISE_DATA or data/ClickWise)")
    parser.add_argument("--dataset", default="clickwise", help="dataset adapter")
    parser.add_argument("--split", default="test", help="test or calibration")


def shard(value: str) -> str:
    """Argument type of `--shard`: `i/n` with 0 <= i < n, kept as text."""
    try:
        index, count = (int(v) for v in value.split("/"))
    except ValueError:
        raise argparse.ArgumentTypeError(f"expected i/n, got {value!r}") from None
    if not 0 <= index < count:
        raise argparse.ArgumentTypeError(f"expected i/n with 0 <= i < n, got {value!r}")
    return value


def _point(value: str) -> tuple[float, float]:
    try:
        x, y = (float(v) for v in value.split(","))
    except ValueError:
        raise argparse.ArgumentTypeError(f"expected x,y, got {value!r}") from None
    return x, y


def select_samples(args: argparse.Namespace) -> list[Sample]:
    """Samples of `--data`/`--split`/`--dataset`, narrowed by `--ids` and `--limit` when given."""
    samples = load(args.data, args.split, args.dataset)
    if getattr(args, "ids", None):
        keep = set(Path(args.ids).read_text().split())
        samples = [s for s in samples if s.id in keep]
    if getattr(args, "limit", None):
        samples = sorted(samples, key=lambda s: s.id)[: args.limit]
    return samples


def _run(args: argparse.Namespace, raw: Sequence[str]) -> int:
    model = get_model(args.model)
    samples = select_samples(args)
    methods = list(dict.fromkeys(args.methods.split(",")))
    info = runner.dataset_info(data_root(args.data), args.split, args.dataset)
    if args.gpus and not args.shard:
        per_worker = runner.gpus_per_worker(model)
        # The workers get the methods spelled out, so a driver's default set reaches them.
        arguments = ["run", *raw, "--methods", args.methods]
        shards = runner.run_parallel("clickwise.cli", arguments, args.gpus.split(","), per_worker)
        engine_name = args.engine or model.spec.engine
        runner.finalize(Path(args.out), model, [get_method(m) for m in methods], samples, engine_name, info, shards)
        return 0
    index, count = (int(v) for v in (args.shard or "0/1").split("/"))
    runner.run(
        args.model,
        methods,
        samples,
        args.out,
        engine_name=args.engine,
        model_path=args.model_path,
        shard=(index, count),
        batch_size=args.batch_size,
        dataset=info,
    )
    return 0


def _score(args: argparse.Namespace) -> int:
    samples = {s.id: s for s in select_samples(args)}
    rows = [json.loads(line) for line in Path(args.predictions).read_text().splitlines() if line.strip()]
    result = {}
    for method in sorted({r["method"] for r in rows}):
        own = [r for r in rows if r["method"] == method]
        try:
            missing = scoring.coverage(own, samples)
        except ValueError as error:
            raise SystemExit(f"clickwise score: {method}: {error}") from None
        if missing:
            print(
                f"{method}: no prediction for {len(missing)} of {len(samples)} samples, e.g. {missing[0]}",
                file=sys.stderr,
            )
        result[method] = scoring.summarize(own, samples) | {"missing": len(missing)}
        rate, count = scoring.correct_clicks_rejected(own, samples)
        if count and any(r.get("proposed_point") for r in own):
            result[method]["correct_clicks_rejected"] = rate
    print(json.dumps(scoring.finite(result), indent=2, allow_nan=False))
    return 0


def _render(args: argparse.Namespace) -> int:
    model, method = get_model(args.model), get_method(args.method)
    if args.id:
        found = [s for s in select_samples(args) if s.id == args.id]
        if not found:
            raise SystemExit(f"clickwise render-prompt: no sample {args.id!r} in the {args.split} split")
        sample = found[0]
    else:
        sample = Sample("example", args.instruction, Path("screenshot.png"), args.width, args.height, "actionable")
    try:
        prompt = prompts.render(model, method, sample, args.stage, proposed=args.proposed)
    except ValueError as error:
        raise SystemExit(f"clickwise render-prompt: {error}") from None
    for name, text in (("system", prompt.system), ("user", prompt.user), ("prefill", prompt.prefill)):
        print(f"--- {name} ---\n{text if text is not None else '(none)'}")
    return 0


def _list(args: argparse.Namespace) -> int:
    if args.what == "models":
        for name in list_models():
            spec = load_spec(name)  # the config alone: a model of a family that is not imported is still listed
            source = spec.checkpoint or spec.api.get("model_id")
            print(f"{name:20s} {spec.display:18s} {spec.engine:5s} {spec.frame:16s} {source}")
    elif args.what == "methods":
        for name in list_methods():
            print(f"{name:42s} {get_method(name).paper_name}")
    else:
        print("\n".join(list_datasets()))
    return 0


def parser(run_prog: str | None = None, default_methods: str | None = None) -> argparse.ArgumentParser:
    """Argument parser of the `clickwise` command.

    Args:
        run_prog: Name of the `run` command in help and errors, for a driver that wraps it.
        default_methods: Methods of `run` when `--methods` is omitted; without it `--methods` is required.
    """
    root = argparse.ArgumentParser(
        prog="clickwise", description="ClickWise: not only where to click but also when not to click."
    )
    commands = root.add_subparsers(dest="command", required=True)
    common = argparse.ArgumentParser(add_help=False)
    common.add_argument(
        "--import",
        dest="imports",
        action="append",
        default=[],
        metavar="MODULE",
        help="import a module that registers models, methods or datasets, e.g. experiments.recovery (repeatable)",
    )

    run = commands.add_parser(
        "run", parents=[common], help="run methods of one model and write predictions", prog=run_prog
    )
    run.add_argument("--model", required=True)
    if default_methods:
        run.add_argument(
            "--methods", default=default_methods, help=f"comma-separated method names (default: {default_methods})"
        )
    else:
        run.add_argument("--methods", required=True, help="comma-separated method names")
    run.add_argument("--out", required=True, help="run folder")
    run.add_argument("--engine", choices=("vllm", "hf", "api"), help="default: the model's configured engine")
    run.add_argument("--model-path", help="local checkpoint folder (default: Hugging Face cache)")
    run.add_argument("--gpus", help="comma-separated GPU ids; one data-parallel worker per GPU group")
    run.add_argument("--shard", type=shard, help="i/n: run the i-th of n parts of the samples")
    run.add_argument("--batch-size", type=int, default=64)
    run.add_argument("--limit", type=int, help="run only the first N samples by id")
    run.add_argument("--ids", help="file with sample ids to run")
    _add_data(run)

    score = commands.add_parser("score", parents=[common], help="score a predictions file")
    score.add_argument("--predictions", required=True)
    _add_data(score)

    render = commands.add_parser("render-prompt", parents=[common], help="print one call as the model reads it")
    render.add_argument("--model", required=True)
    render.add_argument("--method", required=True)
    render.add_argument("--stage", required=True, choices=prompts.STAGES)
    render.add_argument("--id", help="sample id; otherwise give --instruction")
    render.add_argument("--instruction", default="Open the File menu.")
    render.add_argument("--width", type=int, default=1920)
    render.add_argument("--height", type=int, default=1080)
    render.add_argument("--proposed", type=_point, help="x,y of a proposed click in screenshot pixels")
    _add_data(render)

    listing = commands.add_parser("list", parents=[common], help="list models, methods or datasets")
    listing.add_argument("what", choices=("models", "methods", "datasets"))
    return root


def main(argv: Sequence[str] | None = None, run_prog: str | None = None, default_methods: str | None = None) -> int:
    """Entry point of the `clickwise` command; returns the exit status. The other arguments are those of `parser`."""
    raw = list(sys.argv[1:] if argv is None else argv)
    args = parser(run_prog, default_methods).parse_args(raw)
    if args.imports and os.getcwd() not in sys.path:
        sys.path.insert(0, os.getcwd())  # an installed entry point does not see the repository's experiments/ otherwise
    for module in args.imports:
        importlib.import_module(module)
    if args.command == "run":
        return _run(args, raw[1:])
    return {"score": _score, "render-prompt": _render, "list": _list}[args.command](args)


if __name__ == "__main__":
    sys.exit(main())
