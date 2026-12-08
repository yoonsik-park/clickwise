"""Runner: one model, any number of methods, one predictions.jsonl (plus run.json and metrics.json).

A run folder also holds calls.jsonl, the run cache: every generated response, keyed by the content of its request and
appended as it arrives. Methods share identical calls through it, and a rerun into the same folder resumes from it.
"""

from __future__ import annotations

import hashlib
import json
import math
import os
import subprocess
import sys
from collections.abc import Iterable, Sequence
from importlib import metadata
from pathlib import Path
from typing import Any

from . import scoring
from .data import Sample
from .engines import Engine, Request, Response, make_engine
from .methods import Decision, Method, Pending, Session, get_method
from .models import Model, get_model
from .prompts import templates


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    """Read the complete records of an append-only JSONL file.

    A run killed while writing leaves a partial last line; it is cut off so the next append starts on a clean line.
    """
    if not path.is_file():
        return []
    text = path.read_text()
    if text and not text.endswith("\n"):
        text = text[: text.rfind("\n") + 1]
        with path.open("r+") as handle:
            handle.truncate(len(text.encode()))
    return [json.loads(line) for line in text.splitlines() if line.strip()]


def prediction_row(model: Model, method: Method, sample: Sample, decision: Decision) -> dict[str, Any]:
    """One line of predictions.jsonl; the decision's `info` fields (e.g. a named cause) come last."""
    margin = decision.margin
    last = next((c.readout for c in reversed(decision.calls) if c.readout is not None), None)
    return {
        "id": sample.id,
        "model": model.name,
        "method": method.name,
        "decision": decision.kind,
        "point": list(decision.point) if decision.point else None,
        "proposed_point": list(decision.proposed) if decision.proposed else None,
        "judge": decision.judge,
        "margin": margin,
        "p_yes": None if margin is None else 1.0 / (1.0 + math.exp(-max(min(margin, 700.0), -700.0))),
        "calls": len(decision.calls),
        "tokens": sum(c.response.input_tokens + c.response.output_tokens for c in decision.calls),
        "tokens_in": sum(c.response.input_tokens for c in decision.calls),
        "tokens_out": sum(c.response.output_tokens for c in decision.calls),
        "cap": any(c.response.cap for c in decision.calls),
        "strict": last.strict if last else None,
        "outputs": [{"stage": c.request.stage, "text": c.response.text} for c in decision.calls],
        **decision.info,
    }


class CallStore:
    """The run cache: responses by request key, appended to calls.jsonl as they are generated.

    Args:
        path: File that new responses are appended to.
        cache: Further call files that are only read, such as the run's calls.jsonl for a shard.
    """

    def __init__(self, path: Path, cache: Sequence[Path] = ()) -> None:
        self.path = path
        self.responses: dict[str, Response] = {}
        for source in (*cache, path):
            for record in read_jsonl(source):
                self.responses[record["key"]] = Response.from_json(record["response"])

    def add(self, key: str, stage: str, sample_id: str, response: Response) -> None:
        """Keep a generated response and append it to the call file."""
        self.responses[key] = response
        record = {"key": key, "stage": stage, "id": sample_id, "response": response.to_json()}
        with self.path.open("a") as handle:
            handle.write(json.dumps(record, ensure_ascii=False, default=str) + "\n")


def decide_all(
    model: Model,
    methods: Sequence[Method],
    samples: Sequence[Sample],
    engine: Engine,
    store: CallStore,
    **session_options: Any,
) -> Iterable[tuple[Sample, Method, Decision]]:
    """Run every method on every sample; missing calls of all of them are generated together, batch by batch."""
    todo = [(sample, method) for sample in samples for method in methods]
    while todo:
        waiting: list[tuple[Sample, Method]] = []
        requests: dict[str, Request] = {}
        for sample, method in todo:
            try:
                yield sample, method, method(Session(model, sample, store.responses, **session_options))
            except Pending as pending:
                requests.setdefault(pending.request.key(model.name), pending.request)
                waiting.append((sample, method))
        for (key, request), response in zip(requests.items(), engine.generate(list(requests.values())), strict=True):
            store.add(key, request.stage, request.sample_id, response)
        todo = waiting


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def prompt_hash() -> str:
    """Hash of every prompt template."""
    text = json.dumps(
        {k: v for k, v in vars(templates).items() if k.isupper() and isinstance(v, str | tuple)}, sort_keys=True
    )
    return hashlib.sha256(text.encode()).hexdigest()


def run_info(model: Model, methods: Sequence[Method], engine_name: str, dataset: dict[str, Any]) -> dict[str, Any]:
    """Contents of run.json: what produced the predictions."""
    try:
        version = metadata.version("clickwise")
    except metadata.PackageNotFoundError:
        version = "source"
    return {
        "clickwise": version,
        "model": model.name,
        "checkpoint": model.spec.checkpoint or model.spec.api.get("model_id"),
        "revision": model.spec.revision,
        "engine": engine_name,
        "methods": [m.name for m in methods],
        "dataset": dataset,
        "prompt_hash": prompt_hash(),
    }


def check_run_folder(out: Path, model: Model, engine_name: str) -> None:
    """Refuse to continue a run folder that another checkpoint or engine wrote.

    The run cache keys a call by its content and the model name, so its responses are only valid for the checkpoint
    revision and engine recorded in the folder's run.json.

    Raises:
        ValueError: run.json names another model, checkpoint, revision or engine.
    """
    path = out / "run.json"
    if not path.is_file():
        return
    earlier = json.loads(path.read_text())
    current = {
        "model": model.name,
        "checkpoint": model.spec.checkpoint or model.spec.api.get("model_id"),
        "revision": model.spec.revision,
        "engine": engine_name,
    }
    changed = [key for key, value in current.items() if key in earlier and earlier[key] != value]
    if changed:
        was = ", ".join(f"{key} {earlier[key]}" for key in changed)
        raise ValueError(f"{out} holds a run with {was}; its cached calls do not apply here, use a new --out")


def shard_suffix(index: int, count: int) -> str:
    """File-name suffix of shard `index` of `count`; empty for a run in one piece."""
    return "" if count == 1 else f".shard-{index}-of-{count}"


def call_store(out: Path, index: int, count: int) -> CallStore:
    """Run cache of one shard: it appends to its own file and reads every call file of earlier runs in the folder.

    The shard files of this run's other workers are left out: they are being written while this worker starts.
    """
    own = out / f"calls{shard_suffix(index, count)}.jsonl"
    earlier = [out / "calls.jsonl", *sorted(out.glob("calls.shard-*.jsonl"))]
    return CallStore(own, [p for p in earlier if p != own and not p.name.endswith(f"-of-{count}.jsonl")])


def _row_key(row: dict[str, Any]) -> tuple[Any, ...]:
    return row["id"], row["method"], row.get("round")


def merge_shards(out: Path, count: int) -> list[dict[str, Any]]:
    """Merge the shards of a run split `count` ways into predictions.jsonl and calls.jsonl; return the rows.

    predictions.jsonl becomes exactly the rows of these shards, so shard files that an earlier run with another number
    of workers left in the folder are not counted twice. Calls missing from calls.jsonl are appended to it, so any later
    run reuses them.

    Raises:
        FileNotFoundError: A shard of this run wrote no predictions file.
        ValueError: Two rows share their (id, method), or (id, method, round) for feedback rows.
    """
    target = out / "predictions.jsonl"
    if count == 1:
        lines = target.read_text().splitlines(keepends=True)
    else:
        lines = []
        for index in range(count):
            lines += (out / f"predictions{shard_suffix(index, count)}.jsonl").read_text().splitlines(keepends=True)
    rows = [json.loads(line) for line in lines if line.strip()]
    seen: set[tuple[Any, ...]] = set()
    for row in rows:
        if _row_key(row) in seen:
            raise ValueError(f"two predictions for {_row_key(row)} in {out}")
        seen.add(_row_key(row))
    if count > 1:
        target.write_text("".join(line for line in lines if line.strip()))
        _merge_calls(out, count)
    return rows


def _merge_calls(out: Path, count: int) -> None:
    shards = [out / f"calls{shard_suffix(index, count)}.jsonl" for index in range(count)]
    if not any(shard.is_file() for shard in shards):
        return
    merged = out / "calls.jsonl"
    known = {record["key"] for record in read_jsonl(merged)}
    with merged.open("a") as handle:
        for shard in shards:
            for record in read_jsonl(shard):
                if record["key"] not in known:
                    known.add(record["key"])
                    handle.write(json.dumps(record, ensure_ascii=False) + "\n")


def run(
    model_name: str,
    method_names: Sequence[str],
    samples: Sequence[Sample],
    out_dir: str | Path,
    *,
    engine: Engine | None = None,
    engine_name: str | None = None,
    model_path: str | Path | None = None,
    shard: tuple[int, int] = (0, 1),
    batch_size: int = 64,
    dataset: dict[str, Any] | None = None,
    session_options: dict[str, Any] | None = None,
) -> Path:
    """Run methods of one model on samples and write predictions.

    Args:
        model_name: Name of a model config.
        method_names: Registered method names; a name given twice runs once.
        samples: Samples to run (all shards; this call takes its own part).
        out_dir: Run folder. Finished (id, method) pairs of this shard are skipped; calls of any earlier run in the
            folder are reused.
        engine: Engine to use; created from the model config when omitted.
        engine_name: Engine override when `engine` is omitted (vllm, hf, api).
        model_path: Local checkpoint folder; defaults to the Hugging Face cache.
        shard: (index, count): this call runs samples whose position modulo count equals index.
        batch_size: Samples whose calls are generated together.
        dataset: Dataset description for run.json.
        session_options: Hooks passed to every `Session` (`slots`, `edit_request`).

    Returns:
        Path of the predictions file of this shard.
    """
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    model, methods = get_model(model_name), [get_method(name) for name in dict.fromkeys(method_names)]
    check_run_folder(out, model, engine.name if engine else engine_name or model.spec.engine)
    mine = [s for i, s in enumerate(sorted(samples, key=lambda s: s.id)) if i % shard[1] == shard[0]]
    path = out / f"predictions{shard_suffix(*shard)}.jsonl"
    done = {(row["id"], row["method"]) for row in read_jsonl(path)}
    store = call_store(out, *shard)
    owned = engine is None
    engine = engine or make_engine(model, engine_name, model_path=model_path)
    try:
        with path.open("a") as handle:
            for start in range(0, len(mine), batch_size):
                batch = mine[start : start + batch_size]
                pending = [m for m in methods if any((s.id, m.name) not in done for s in batch)]
                for sample, method, decision in decide_all(
                    model, pending, batch, engine, store, **(session_options or {})
                ):
                    if (sample.id, method.name) not in done:
                        handle.write(
                            json.dumps(prediction_row(model, method, sample, decision), ensure_ascii=False) + "\n"
                        )
                        done.add((sample.id, method.name))
                handle.flush()
    finally:
        if owned:
            engine.close()
    if shard[1] == 1:
        finalize(out, model, methods, samples, engine.name, dataset or {})
    return path


def finalize(
    out: Path,
    model: Model,
    methods: Sequence[Method],
    samples: Sequence[Sample],
    engine_name: str,
    dataset: dict[str, Any],
    shards: int = 1,
) -> None:
    """Merge the `shards` shard files of this run (`merge_shards`), then write run.json and metrics.json."""
    rows = merge_shards(out, shards)
    by_id = {s.id: s for s in samples}
    methods = list(dict.fromkeys(methods))
    metrics = {}
    for method in methods:
        own = [r for r in rows if r["method"] == method.name]
        metrics[method.name] = scoring.summarize(own, by_id)
        rate, count = scoring.correct_clicks_rejected(own, by_id)
        if count and any(r["proposed_point"] for r in own):
            metrics[method.name]["correct_clicks_rejected"] = rate
    (out / "run.json").write_text(json.dumps(run_info(model, methods, engine_name, dataset), indent=2) + "\n")
    (out / "metrics.json").write_text(json.dumps(scoring.finite(metrics), indent=2, allow_nan=False) + "\n")


def gpus_per_worker(model: Model) -> int:
    """GPUs one worker of a model takes: its vLLM tensor parallel size."""
    return int(model.spec.vllm.get("tensor_parallel_size", 1))


def gpu_groups(gpus: Sequence[str], per_worker: int) -> list[list[str]]:
    """Split GPU ids into one group per worker; a model with tensor parallelism takes several GPUs per worker."""
    if len(gpus) % per_worker:
        raise ValueError(f"{len(gpus)} GPUs cannot be split into groups of {per_worker}")
    return [list(gpus[i : i + per_worker]) for i in range(0, len(gpus), per_worker)]


def without_gpus(arguments: Sequence[str]) -> list[str]:
    """Command-line arguments without `--gpus X` or `--gpus=X`."""
    kept: list[str] = []
    skip = False
    for argument in arguments:
        if skip:
            skip = False
        elif argument == "--gpus":
            skip = True
        elif not argument.startswith("--gpus="):
            kept.append(argument)
    return kept


def run_parallel(module: str, arguments: Sequence[str], gpus: Sequence[str], per_worker: int = 1) -> int:
    """Data-parallel run: `python -m <module> <arguments> --shard i/n`, one process per GPU group.

    Args:
        module: Module whose command line runs one shard, e.g. `clickwise.cli` with `run ...` as arguments, or an
            experiment driver such as `experiments.feedback`.
        arguments: Its arguments; a `--gpus` flag among them is dropped.
        gpus: GPU ids.
        per_worker: GPUs of one worker (the model's tensor parallel size).

    Returns:
        The number of workers n, which is the shard count to merge.

    Raises:
        RuntimeError: A worker exited with an error.
    """
    groups = gpu_groups(gpus, per_worker)
    forwarded = without_gpus(arguments)
    workers = []
    for index, group in enumerate(groups):
        environment = dict(os.environ, CUDA_VISIBLE_DEVICES=",".join(group))
        command = [sys.executable, "-m", module, *forwarded, "--shard", f"{index}/{len(groups)}"]
        workers.append(subprocess.Popen(command, env=environment))
    failed = [w.args for w in workers if w.wait() != 0]
    if failed:
        raise RuntimeError(f"{len(failed)} of {len(workers)} workers failed")
    return len(workers)


def dataset_info(root: Path, split: str, name: str) -> dict[str, Any]:
    """Dataset name, split and the hash of its annotation file, for run.json."""
    annotations = root / "annotations" / f"{split}.jsonl"
    return {"name": name, "split": split, "sha256": _sha256(annotations) if annotations.is_file() else None}
