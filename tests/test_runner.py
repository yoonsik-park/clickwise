"""Runner and CLI end to end with a scripted engine (no model)."""

import json

import pytest

from clickwise import cli, load, runner
from clickwise.engines.base import Response
from clickwise.methods import Decision, Session, get_method, list_methods, steps
from clickwise.models import get_model, list_models
from clickwise.prompts import Prompt, Slots
from conftest import ScriptedEngine

METHODS = [
    "grounding-without-refusal",
    "ground-then-judge",
    "ground-then-reground",
    "judge-then-ground",
    "reason-then-ground",
]


def scripted() -> ScriptedEngine:
    return ScriptedEngine(
        {
            "propose": Response("[78,139]", input_tokens=10, output_tokens=5),  # (149.76, 150.12) on a 1920x1080 screen
            "ground": Response("[-1,-1]", input_tokens=10, output_tokens=5),
            "judge_click": Response('No"}', input_tokens=12, output_tokens=3, label="No", margin=-2.0),
            "judge_instruction": Response('Yes"}', input_tokens=12, output_tokens=3, label="Yes", margin=3.0),
            "reground": Response("[-1,-1]", input_tokens=12, output_tokens=5),
            "reason": Response("1. Visible. 2. Reachable. 3. Enabled.", input_tokens=12, output_tokens=256, cap=True),
            "ground_after_reason": Response("no answer", input_tokens=30, output_tokens=2),
        }
    )


def test_run_writes_predictions_run_info_and_metrics(dataset, tmp_path):
    samples, engine, out = load(dataset), scripted(), tmp_path / "run"
    runner.run("qwen3-vl-8b", METHODS, samples, out, engine=engine, dataset={"name": "clickwise", "split": "test"})
    rows = [json.loads(line) for line in (out / "predictions.jsonl").read_text().splitlines()]
    assert len(rows) == len(samples) * len(METHODS)
    by = {(r["id"], r["method"]): r for r in rows}
    first = samples[0].id
    assert (
        by[first, "grounding-without-refusal"]["decision"] == "click"
        and by[first, "grounding-without-refusal"]["calls"] == 1
    )
    judged = by[first, "ground-then-judge"]
    assert (judged["decision"], judged["judge"], judged["calls"], judged["tokens"]) == ("refuse", "No", 2, 30)
    assert judged["proposed_point"] == [149.76, 150.12] and 0 < judged["p_yes"] < 0.5
    assert (
        by[first, "judge-then-ground"]["decision"] == "click"
        and by[first, "ground-then-reground"]["decision"] == "refuse"
    )
    reasoned = by[first, "reason-then-ground"]
    assert (reasoned["decision"], reasoned["cap"], reasoned["strict"]) == ("invalid", True, "invalid")
    assert [o["stage"] for o in reasoned["outputs"]] == ["reason", "ground_after_reason"]
    # The proposed click is one call shared by four methods: one request per sample.
    assert sum(r.stage == "propose" for r in engine.requests) == len(samples)
    metrics = json.loads((out / "metrics.json").read_text())
    assert (
        metrics["grounding-without-refusal"]["click_accuracy"] == 100.0
        and metrics["grounding-without-refusal"]["overall"] == 50.0
    )
    assert metrics["ground-then-judge"]["correct_clicks_rejected"] == 100.0
    info = json.loads((out / "run.json").read_text())
    assert info["model"] == "qwen3-vl-8b" and info["revision"] and len(info["prompt_hash"]) == 64


def test_run_resumes_without_new_calls(dataset, tmp_path):
    samples, out = load(dataset), tmp_path / "run"
    runner.run("qwen3-vl-8b", METHODS, samples, out, engine=scripted())
    again = scripted()
    runner.run("qwen3-vl-8b", METHODS, samples, out, engine=again)
    assert again.requests == [] and len((out / "predictions.jsonl").read_text().splitlines()) == len(samples) * len(
        METHODS
    )


def test_run_resumes_after_a_partial_last_line(dataset, tmp_path):
    samples, out = load(dataset), tmp_path / "run"
    runner.run("qwen3-vl-8b", METHODS, samples, out, engine=scripted())
    for name in ("predictions.jsonl", "calls.jsonl"):
        path = out / name
        lines = path.read_text().splitlines(keepends=True)
        path.write_text("".join(lines[:-1]) + lines[-1][:20])
    again = scripted()
    runner.run("qwen3-vl-8b", METHODS, samples, out, engine=again)
    rows = [json.loads(line) for line in (out / "predictions.jsonl").read_text().splitlines()]
    assert len(again.requests) == 1 and len({(r["id"], r["method"]) for r in rows}) == len(rows) == len(samples) * len(
        METHODS
    )


def _sharded_run(samples, out, count: int) -> list[ScriptedEngine]:
    """Run every shard of a `count`-way split one after the other, then merge them; return the engines."""
    engines = []
    for index in range(count):
        engines.append(ScriptedEngine({"propose": Response("(5,5)")}))
        runner.run("gta1-7b", ["grounding-without-refusal"], samples, out, engine=engines[-1], shard=(index, count))
    method = get_method("grounding-without-refusal")
    runner.finalize(out, get_model("gta1-7b"), [method], samples, "scripted", {}, shards=count)
    return engines


def test_shards_cover_the_samples_once(dataset, tmp_path):
    samples, out = load(dataset), tmp_path / "run"
    _sharded_run(samples, out, 2)
    ids = [json.loads(line)["id"] for line in (out / "predictions.jsonl").read_text().splitlines()]
    assert sorted(ids) == sorted(s.id for s in samples)
    assert len((out / "calls.jsonl").read_text().splitlines()) == len(samples)
    assert runner.gpu_groups(["0", "1", "2", "3"], 2) == [["0", "1"], ["2", "3"]]


def test_rerun_with_another_shard_count_reuses_calls_and_keeps_one_row_each(dataset, tmp_path):
    samples, out = load(dataset), tmp_path / "run"
    _sharded_run(samples, out, 2)
    engines = _sharded_run(samples, out, 3)
    assert all(engine.requests == [] for engine in engines)
    rows = [json.loads(line) for line in (out / "predictions.jsonl").read_text().splitlines()]
    assert sorted(r["id"] for r in rows) == sorted(s.id for s in samples)
    again = ScriptedEngine({"propose": Response("(5,5)")})
    runner.run("gta1-7b", ["grounding-without-refusal"], samples, out, engine=again)
    assert again.requests == [] and len((out / "predictions.jsonl").read_text().splitlines()) == len(samples)


def test_merge_refuses_duplicate_rows(dataset, tmp_path):
    samples, out = load(dataset), tmp_path / "run"
    _sharded_run(samples, out, 2)
    first = (out / "predictions.shard-0-of-2.jsonl").read_text().splitlines()[0]
    with (out / "predictions.shard-1-of-2.jsonl").open("a") as handle:
        handle.write(first + "\n")
    with pytest.raises(ValueError, match="two predictions"):
        runner.merge_shards(out, 2)


CORE_METHODS = {
    "grounding-with-conditions",
    "vanilla-grounding",
    "grounding-without-refusal",
    "reason-then-ground",
    "ground-then-reground",
    "ground-then-judge",
    "ground-then-judge-without-conditions",
    "judge-then-ground",
}


def test_cli_lists_scores_and_renders(dataset, tmp_path, capsys):
    assert cli.main(["list", "methods"]) == 0 and "ground-then-judge" in capsys.readouterr().out
    assert len(list_models()) == 16 and set(list_methods()) >= CORE_METHODS
    out = tmp_path / "run"
    runner.run("qwen3-vl-8b", ["grounding-without-refusal"], load(dataset), out, engine=scripted())
    assert cli.main(["score", "--predictions", str(out / "predictions.jsonl"), "--data", str(dataset)]) == 0
    assert json.loads(capsys.readouterr().out)["grounding-without-refusal"]["overall"] == 50.0
    render = ["render-prompt", "--model", "jedi-7b", "--method", "grounding-with-conditions", "--stage", "ground"]
    assert cli.main(render) == 0
    printed = capsys.readouterr().out
    assert (
        "The screen's resolution is 1932x1092." in printed
        and "Output only the final answer, without any explanation." in printed
    )


def test_score_reports_missing_samples_and_stops_on_duplicates(dataset, tmp_path, capsys):
    path = tmp_path / "predictions.jsonl"
    rows = [{"id": "cw-0000000000000000", "method": "m", "decision": "click", "point": [150, 150]}]
    path.write_text("".join(json.dumps(r) + "\n" for r in rows))
    assert cli.main(["score", "--predictions", str(path), "--data", str(dataset)]) == 0
    captured = capsys.readouterr()
    result = json.loads(captured.out)["m"]
    assert result["missing"] == 3 and result["click_accuracy"] == 100.0 and result["refusal_missing"] is None
    assert "no prediction for 3 of 4 samples" in captured.err
    path.write_text("".join(json.dumps(r) + "\n" for r in rows * 2))
    with pytest.raises(SystemExit, match="more than one prediction"):
        cli.main(["score", "--predictions", str(path), "--data", str(dataset)])


def test_import_registers_experiment_methods(capsys):
    assert cli.main(["list", "methods", "--import", "experiments.recovery"]) == 0
    assert "recovery-after-ground-then-judge" in capsys.readouterr().out


def test_parallel_workers_get_one_shard_and_gpu_group_each(monkeypatch):
    launched = []

    class Worker:
        def __init__(self, command, env):
            launched.append((command[1:], env["CUDA_VISIBLE_DEVICES"]))
            self.args = command

        def wait(self):
            return 0

    monkeypatch.setattr(runner.subprocess, "Popen", Worker)
    arguments = ["run", "--import", "experiments.recovery", "--gpus", "0,1,2,3", "--out", "o", "--gpus=9"]
    runner.run_parallel("clickwise.cli", arguments, ["0", "1", "2", "3"], per_worker=2)
    forwarded = ["-m", "clickwise.cli", "run", "--import", "experiments.recovery", "--out", "o"]
    assert launched == [([*forwarded, "--shard", "0/2"], "0,1"), ([*forwarded, "--shard", "1/2"], "2,3")]


def test_prediction_rows_carry_the_decision_info(dataset):
    model, method, sample = get_model("qwen3-vl-8b"), get_method("grounding-with-conditions"), load(dataset)[0]
    decision = Decision("refuse", info={"cause": "B", "base_refused": True})
    row = runner.prediction_row(model, method, sample, decision)
    assert list(row)[-2:] == ["cause", "base_refused"] and row["cause"] == "B"


def test_session_hooks_reach_every_call(dataset, tmp_path):
    engine = scripted()
    hooks = dict(slots=lambda session, stage: Slots(before=f"[{session.sample.id}] ") if stage == "ground" else Slots())
    runner.run(
        "qwen3-vl-8b",
        ["grounding-with-conditions", "grounding-without-refusal"],
        load(dataset)[:1],
        tmp_path / "run",
        engine=engine,
        session_options=hooks,
    )
    texts = {r.stage: r.turns[-1].text for r in engine.requests}
    assert texts["ground"].startswith("[cw-0000000000000000] Output the center point") and texts["propose"].startswith(
        "Output"
    )


def test_a_later_turn_continues_the_conversation_with_the_full_answer(dataset):
    model, sample = get_model("qwen3-vl-8b"), load(dataset)[0]
    first = steps.request(
        Session(model, sample, {}), "judge_click", Prompt("Reviewer.", "Can it?", '{"answer":"'), labels=("Yes", "No")
    )
    session = Session(model, sample, {first.key(model.name): Response('No"}', label="No")})
    verdict = steps.judge(session, "judge_click", Prompt("Reviewer.", "Can it?", '{"answer":"'))
    follow = steps.request(
        session, "cause", Prompt(None, "Why not?", '{"answer":"'), previous=verdict.call, labels=("A", "B", "C")
    )
    assert [(t.role, t.text) for t in follow.turns] == [
        ("user", "Can it?"),
        ("assistant", '{"answer":"No"}'),
        ("user", "Why not?"),
    ]
    assert follow.system == "Reviewer." and follow.labels == ("A", "B", "C") and follow.max_new_tokens == 32


def test_a_method_named_twice_runs_once(dataset, tmp_path):
    samples, out = load(dataset), tmp_path / "run"
    names = ["grounding-without-refusal", "grounding-without-refusal"]
    runner.run("qwen3-vl-8b", names, samples, out, engine=scripted())
    rows = [json.loads(line) for line in (out / "predictions.jsonl").read_text().splitlines()]
    assert len(rows) == len(samples) and json.loads((out / "run.json").read_text())["methods"] == names[:1]


def test_a_run_folder_of_another_engine_or_revision_is_refused(dataset, tmp_path):
    samples, out = load(dataset), tmp_path / "run"
    runner.run("qwen3-vl-8b", ["grounding-without-refusal"], samples, out, engine=scripted())
    other = scripted()
    other.name = "hf"
    with pytest.raises(ValueError, match="holds a run with engine scripted"):
        runner.run("qwen3-vl-8b", ["grounding-without-refusal"], samples, out, engine=other)
    info = json.loads((out / "run.json").read_text())
    (out / "run.json").write_text(json.dumps(info | {"revision": "0" * 40}))
    with pytest.raises(ValueError, match="revision 0000"):
        runner.run("qwen3-vl-8b", ["grounding-without-refusal"], samples, out, engine=scripted())
    assert other.requests == []


def test_list_models_reads_configs_of_families_that_are_not_imported(tmp_path, monkeypatch, capsys):
    folder = tmp_path / "configs/models"
    folder.mkdir(parents=True)
    shipped = (runner.Path(cli.__file__).parent / "configs/models/qwen3-vl-8b.yaml").read_text()
    custom = shipped.replace("name: qwen3-vl-8b", "name: my-model").replace("family: qwen", "family: my_family")
    (folder / "my-model.yaml").write_text(custom)
    monkeypatch.setenv("CLICKWISE_CONFIGS", str(tmp_path / "configs"))
    assert cli.main(["list", "models"]) == 0 and capsys.readouterr().out.startswith("my-model ")
    with pytest.raises(KeyError, match="my_family"):
        get_model("my-model")


def test_command_line_rejects_bad_shards_points_and_ids(dataset, capsys):
    assert cli.shard("1/4") == "1/4"
    run = ["run", "--model", "qwen3-vl-8b", "--methods", "vanilla-grounding", "--out", "o"]
    for value in ("0/0", "2/2", "-1/2", "1", "a/b"):
        with pytest.raises(SystemExit):
            cli.main([*run, f"--shard={value}"])
        assert "expected i/n" in capsys.readouterr().err
    render = ["render-prompt", "--model", "qwen3-vl-8b", "--method", "ground-then-judge", "--stage", "judge_click"]
    with pytest.raises(SystemExit):
        cli.main([*render, "--proposed", "960;540"])
    assert "expected x,y" in capsys.readouterr().err
    with pytest.raises(SystemExit, match="reviews a proposed click"):
        cli.main(render)
    with pytest.raises(SystemExit, match="no sample 'cw-none' in the test split"):
        cli.main([*render, "--proposed", "960,540", "--data", str(dataset), "--id", "cw-none"])


def test_default_methods_make_the_methods_flag_optional(capsys):
    assert cli.parser(default_methods="a,b").parse_args(["run", "--model", "m", "--out", "o"]).methods == "a,b"
    with pytest.raises(SystemExit):
        cli.parser().parse_args(["run", "--model", "m", "--out", "o"])
    capsys.readouterr()
    with pytest.raises(SystemExit):
        cli.main(["run", "--help"], run_prog="python -m experiments.recovery", default_methods="dismiss,enable")
    usage = capsys.readouterr().out
    assert "[--methods METHODS]" in usage and "(default: dismiss,enable)" in usage


def test_parallel_workers_of_a_driver_get_its_default_methods(dataset, tmp_path, monkeypatch):
    launched = []
    monkeypatch.setattr(
        runner, "run_parallel", lambda module, arguments, gpus, per_worker=1: launched.append(arguments)
    )
    monkeypatch.setattr(runner, "finalize", lambda *args: None)
    raw = ["run", "--model", "qwen3-vl-8b", "--out", str(tmp_path), "--data", str(dataset), "--gpus", "0,1"]
    assert cli.main(raw, default_methods="vanilla-grounding,ground-then-judge") == 0
    assert launched == [[*raw, "--methods", "vanilla-grounding,ground-then-judge"]]
