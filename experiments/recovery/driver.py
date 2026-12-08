"""Shared driver of the recovery experiments: `clickwise run` with the experiment's methods imported, then the
experiment summary added to metrics.json."""

from __future__ import annotations

import json
import sys
from collections.abc import Callable, Mapping, Sequence
from pathlib import Path
from typing import Any

from clickwise import cli, scoring
from clickwise.data import Sample

Summary = Callable[[list[dict[str, Any]], Mapping[str, Sample]], dict[str, Any]]


def add_summary(out: Path, samples: Sequence[Sample], summary: Summary, key: str) -> None:
    """Add the experiment summary of the run's predictions to its metrics.json under `key`."""
    rows = [json.loads(line) for line in (out / "predictions.jsonl").read_text().splitlines()]
    metrics_path = out / "metrics.json"
    metrics = json.loads(metrics_path.read_text()) if metrics_path.is_file() else {}
    metrics[key] = summary(rows, {s.id: s for s in samples})
    metrics_path.write_text(json.dumps(scoring.finite(metrics), indent=2, allow_nan=False) + "\n")


def main(module: str, methods: Sequence[str], summary: Summary, key: str, argv: Sequence[str] | None = None) -> int:
    """Command line of an experiment package: `python -m <module> --model ... --out ... [--gpus ...]`.

    Takes the options of `clickwise run`; `--methods` defaults to every method of the experiment.
    """
    raw = list(sys.argv[1:] if argv is None else argv)
    command, default = ["run", "--import", module, *raw], ",".join(methods)
    status = cli.main(command, run_prog=f"python -m {module}", default_methods=default)
    args = cli.parser(default_methods=default).parse_args(command)
    if status == 0 and (not args.shard or args.shard.endswith("/1")):
        add_summary(Path(args.out), cli.select_samples(args), summary, key)
    return status
