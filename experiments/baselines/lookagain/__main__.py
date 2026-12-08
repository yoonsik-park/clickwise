"""python -m experiments.baselines.lookagain: LookAgain-8B on ClickWise with the release's own harness."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from clickwise import runner
from clickwise.data import data_root, load

from . import harness, server, upstream


def main() -> int:
    """Run LookAgain-8B through its released harness; returns the exit status."""
    parser = argparse.ArgumentParser(prog="python -m experiments.baselines.lookagain", description=__doc__)
    parser.add_argument("--model", default=harness.MODEL, choices=[harness.MODEL])
    parser.add_argument("--upstream", help="clone of the LookAgain release at the pinned commit (or $LOOKAGAIN_ROOT)")
    parser.add_argument("--data", help="ClickWise folder (default: $CLICKWISE_DATA or data/ClickWise)")
    parser.add_argument("--split", default="test", help="test or calibration")
    parser.add_argument("--out", required=True, help="run folder")
    parser.add_argument("--limit", type=int, help="first N samples by id (smoke runs)")
    parser.add_argument("--workers", type=int, help="client threads per server (default: the release's value)")
    serving = parser.add_argument_group("serving (omit when --api-base points at running servers)")
    serving.add_argument("--gpus", help="comma-separated GPU ids; one tensor-parallel server per pair")
    serving.add_argument("--venv", help="environment made by the release's scripts/install_uv_env.sh")
    serving.add_argument("--model-path", help=f"local snapshot of {upstream.CHECKPOINT}@{upstream.REVISION}")
    parser.add_argument("--api-base", action="append", default=[], help="running server(s), repeatable")
    args = parser.parse_args()
    bases = list(args.api_base)
    if not bases and not (args.gpus and args.venv and args.model_path):
        parser.error("give --api-base, or --gpus with --venv and --model-path")

    clone = upstream.root(args.upstream)
    upstream.verify(clone)
    samples = sorted(load(args.data, args.split), key=lambda s: s.id)[: args.limit]
    out = Path(args.out)
    processes = []
    if not bases:
        tensor_parallel = int(upstream.server_settings(clone)["tp_size"])
        groups = runner.gpu_groups(args.gpus.split(","), tensor_parallel)
        launched = server.launch(clone, args.venv, args.model_path, groups, out)
        processes = [process for process, _ in launched]
        bases = [base for _, base in launched]
    try:
        for base in bases:
            print(json.dumps(server.wait_ready(clone, base)))
        pending = harness.run(clone, samples, out, bases, args.workers)
    finally:
        for process in processes:
            process.terminate()
    if pending:
        print(f"{pending} samples failed on server errors; run the same command again to finish them")
        return 1
    dataset = runner.dataset_info(data_root(args.data), args.split, "clickwise")
    metrics = harness.finalize(clone, out, samples, dataset)
    print(json.dumps(metrics, indent=2, allow_nan=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
