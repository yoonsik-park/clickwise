"""Run LookAgain-8B on ClickWise samples through the upstream agent and write ClickWise predictions.

Outputs of a run folder: `predictions.jsonl` (one row per sample), `trajectories.jsonl` (the recorded calls and the
upstream result of each sample), `run.json` and `metrics.json`. A rerun skips samples that are already written.
"""

from __future__ import annotations

import hashlib
import json
import tempfile
from collections.abc import Sequence
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any

from clickwise import runner, scoring
from clickwise.data import Sample

from . import upstream
from .agent import agent_class, replay_responder
from .readout import Outcome, decide

MODEL, METHOD = "lookagain-8b", "lookagain"


def last_locate(clone: Path) -> Any:
    """The release's grounding fallback: boxes of the last `locate` when a trajectory has no `confirm`."""
    released = upstream.load(clone).runner
    return lambda turns: None if released._has_confirm_turn(turns) else released._last_locate_pred_bboxes(turns)


def trajectory(
    clone: Path, settings: dict[str, Any], sample: Sample, calls: list[dict[str, Any]] | None = None
) -> dict[str, Any]:
    """Run the upstream agent on one sample. With `calls`, the recorded responses answer the model calls.

    Raises:
        RuntimeError: on a server error (the sample is not written and runs again on resume).
    """
    respond, seen = replay_responder(calls) if calls is not None else (None, [])
    arguments = {k: v for k, v in settings.items() if k != "workers"}
    with tempfile.TemporaryDirectory() as scratch:
        agent = agent_class(clone)(**arguments, temp_dir=Path(scratch), respond=respond)
        agent.verbose = False
        result = agent.run(instruction=sample.instruction, image_path=str(sample.image), task_id=sample.id)
    if agent.errors:
        raise RuntimeError("; ".join(agent.errors))
    sent = agent.calls[0]["request"]["messages"][1]["content"][0]["image_url"]
    if sample.image_sha256 and sent["bytes_sha256"] != sample.image_sha256:
        raise RuntimeError(f"{sample.id}: the screenshot sent differs from the dataset file")
    for turn in result.get("turns") or []:
        if turn.get("crop_image_path"):
            turn["crop_image_path"] = Path(turn["crop_image_path"]).name
    usage = [c["response"].get("usage") or {} for c in agent.calls]
    finish = [c["response"]["choices"][0].get("finish_reason") for c in agent.calls]
    return {
        "id": sample.id,
        "result": result,
        "calls": agent.calls,
        "finish_reasons": finish,
        "cap": any(f == "length" for f in finish),
        "tokens_in": sum(u.get("prompt_tokens") or 0 for u in usage),
        "tokens_out": sum(u.get("completion_tokens") or 0 for u in usage),
    } | ({"replayed": seen} if calls is not None else {})


def outcome(clone: Path, record: dict[str, Any], sample: Sample) -> Outcome:
    """ClickWise decision of one recorded trajectory."""
    return decide(record["result"], sample.width, sample.height, last_locate(clone))


def prediction_row(record: dict[str, Any], sample: Sample, decision: Outcome) -> dict[str, Any]:
    """One line of predictions.jsonl, in the fields of the ClickWise runner."""
    return {
        "id": sample.id,
        "model": MODEL,
        "method": METHOD,
        "decision": decision.kind,
        "point": list(decision.point) if decision.point else None,
        "proposed_point": None,
        "judge": None,
        "margin": None,
        "p_yes": None,
        "calls": len(record["calls"]),
        "tokens": record["tokens_in"] + record["tokens_out"],
        "tokens_in": record["tokens_in"],
        "tokens_out": record["tokens_out"],
        "cap": record["cap"],
        "strict": decision.strict,
        "reason": decision.reason,
        "source": decision.source,
        "turns": decision.turns,
    }


def _done(path: Path) -> set[str]:
    return {row["id"] for row in runner.read_jsonl(path)}


def run(clone: Path, samples: Sequence[Sample], out: Path, api_bases: Sequence[str], workers: int | None = None) -> int:
    """Run every pending sample; sample i talks to server i mod len(api_bases). Returns the number left pending."""
    out.mkdir(parents=True, exist_ok=True)
    settings = upstream.agent_settings(clone)
    per_server = workers or settings["workers"]
    done = _done(out / "predictions.jsonl")
    todo = [s for s in sorted(samples, key=lambda s: s.id) if s.id not in done]
    failed = 0
    with (
        ThreadPoolExecutor(per_server * len(api_bases)) as pool,
        (out / "predictions.jsonl").open("a") as predictions,
        (out / "trajectories.jsonl").open("a") as trajectories,
    ):
        jobs = {
            pool.submit(trajectory, clone, dict(settings, api_base=api_bases[i % len(api_bases)]), s): s
            for i, s in enumerate(todo)
        }
        for job in as_completed(jobs):
            sample = jobs[job]
            try:
                record = job.result()
            except RuntimeError as error:
                failed += 1
                print(f"{sample.id}: {error}")
                continue
            row = prediction_row(record, sample, outcome(clone, record, sample))
            trajectories.write(json.dumps(record, ensure_ascii=False) + "\n")
            predictions.write(json.dumps(row, ensure_ascii=False) + "\n")
            trajectories.flush()
            predictions.flush()
    return failed


def finalize(clone: Path, out: Path, samples: Sequence[Sample], dataset: dict[str, Any]) -> dict[str, Any]:
    """Write run.json and metrics.json of a finished run folder."""
    rows = runner.read_jsonl(out / "predictions.jsonl")
    metrics = scoring.summarize(rows, {s.id: s for s in samples})
    settings = upstream.agent_settings(clone)
    info = {
        "model": MODEL,
        "method": METHOD,
        "checkpoint": upstream.CHECKPOINT,
        "revision": upstream.REVISION,
        "engine": "official_harness",
        "upstream": upstream.verify(clone),
        "agent": {k: v for k, v in settings.items() if k != "api_base"},
        "server": upstream.server_settings(clone),
        "dataset": dataset,
        "settings_sha256": hashlib.sha256(json.dumps(settings, sort_keys=True).encode()).hexdigest(),
    }
    (out / "run.json").write_text(json.dumps(info, indent=2) + "\n")
    metrics = scoring.finite(metrics)
    (out / "metrics.json").write_text(json.dumps({METHOD: metrics}, indent=2, allow_nan=False) + "\n")
    return metrics
