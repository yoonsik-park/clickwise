"""Run ConflictGuard as released on ClickWise (Supp. D.3).

python -m experiments.baselines.conflictguard_released --model qwen3-vl-8b --gpus 0,1 --out runs/conflictguard_released
"""

from __future__ import annotations

import argparse
import json
import sys
from collections.abc import Sequence
from pathlib import Path

from clickwise import data, runner, scoring
from clickwise.cli import shard

from .released import COMMIT, MAX_NEW_TOKENS, METHOD, MODELS
from .summary import summarize


def parser() -> argparse.ArgumentParser:
    """Argument parser of the released-ConflictGuard run."""
    p = argparse.ArgumentParser(
        prog="python -m experiments.baselines.conflictguard_released",
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    p.add_argument("--model", required=True, choices=sorted(MODELS))
    p.add_argument("--data", help="ClickWise folder (default: $CLICKWISE_DATA or data/ClickWise)")
    p.add_argument("--split", default="test")
    p.add_argument("--out", type=Path, default=Path("runs/conflictguard_released"))
    p.add_argument("--upstream", help="ConflictGuard clone at the pinned commit (default: $CONFLICTGUARD_ROOT)")
    p.add_argument("--model-path", help="local checkpoint folder (default: Hugging Face cache)")
    p.add_argument("--gpus", help="comma-separated GPU ids; one data-parallel worker per GPU")
    p.add_argument("--shard", type=shard, help="i/n: run the i-th of n parts of the samples")
    return p


def run_shard(args: argparse.Namespace, samples: Sequence[data.Sample], index: int, count: int) -> None:
    """Generate the missing rows of one shard; finished samples are skipped."""
    from .runner import ReleasedRunner, template
    from .upstream import Upstream

    mine = [s for i, s in enumerate(sorted(samples, key=lambda s: s.id)) if i % count == index]
    path = args.out / f"predictions{runner.shard_suffix(index, count)}.jsonl"
    done = {row["id"] for row in runner.read_jsonl(path)}
    upstream = Upstream(args.upstream)
    released = ReleasedRunner(args.model, upstream, args.model_path)
    prompt = template(upstream, args.model)
    with path.open("a") as handle:
        for sample in mine:
            if sample.id not in done:
                handle.write(json.dumps(released.respond(sample, prompt), ensure_ascii=False) + "\n")
                handle.flush()


def finalize(args: argparse.Namespace, samples: Sequence[data.Sample], shards: int = 1) -> None:
    """Merge the shard files of this run, then write run.json and metrics.json."""
    rows = runner.merge_shards(args.out, shards)
    by_id = {s.id: s for s in samples}
    metrics = {METHOD: summarize(rows, by_id)}
    info = {
        "model": args.model,
        "upstream": {"commit": COMMIT, "config": MODELS[args.model].config_key},
        "method": METHOD,
        "max_new_tokens": MAX_NEW_TOKENS,
        "dataset": {"split": args.split, "n": len(samples)},
    }
    (args.out / "run.json").write_text(json.dumps(info, indent=2) + "\n")
    (args.out / "metrics.json").write_text(json.dumps(scoring.finite(metrics), indent=2, allow_nan=False) + "\n")


def main(argv: Sequence[str] | None = None) -> int:
    """Run ConflictGuard as released for one model; returns the exit status."""
    raw = list(sys.argv[1:] if argv is None else argv)
    args = parser().parse_args(raw)
    args.out = args.out / args.model
    args.out.mkdir(parents=True, exist_ok=True)
    samples = data.load(args.data, args.split)
    if args.gpus and not args.shard:
        shards = runner.run_parallel("experiments.baselines.conflictguard_released", raw, args.gpus.split(","))
        finalize(args, samples, shards)
        return 0
    index, count = (int(v) for v in (args.shard or "0/1").split("/"))
    run_shard(args, samples, index, count)
    if count == 1:
        finalize(args, samples)
    return 0


if __name__ == "__main__":
    sys.exit(main())
