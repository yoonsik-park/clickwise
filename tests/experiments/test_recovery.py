"""Recovery after refusal and direct recovery: stored requests, cause routing, driver output (no model)."""

import json
from pathlib import Path

import experiments.direct_recovery as direct_recovery
import pytest
from experiments.direct_recovery import summary as direct_summary
from experiments.recovery import METHODS, driver, prompts, summary

from clickwise import runner
from clickwise.data import Sample
from clickwise.engines.base import Response
from clickwise.methods import Pending, Session, get_method
from clickwise.models import get_model
from conftest import FIXTURES, ScriptedEngine

GOLDEN = json.loads((FIXTURES / "recovery/golden.json").read_text())


def _sample(fields: dict) -> Sample:
    size = fields["width"], fields["height"]
    return Sample(fields["id"], fields["instruction"], Path("screen.png"), *size, fields["state"], None, "test", "0")


@pytest.mark.parametrize("case", GOLDEN, ids=lambda c: f"{c['model']}|{c['method']}|{c['sample']['state']}")
def test_requests_and_decision_equal_the_stored_calls(case):
    model, method, sample = get_model(case["model"]), get_method(case["method"]), _sample(case["sample"])
    stored, responses = list(case["calls"]), {}
    while True:
        try:
            decision = method(Session(model, sample, responses))
            break
        except Pending as pending:
            request, call = pending.request, stored.pop(0)
            assert request.stage == call["stage"]
            assert request.system == call["system"]
            assert [(t.role, t.text) for t in request.turns] == [(t["role"], t["text"]) for t in call["turns"]]
            assert request.prefill == call["prefill"]
            if call["labels"] is not None:
                assert list(request.labels) == call["labels"]
            if "max_new_tokens" in call:
                assert request.max_new_tokens == call["max_new_tokens"]
            responses[request.key(model.name)] = Response(call["raw_output"], label=call["label"])
    assert not stored
    expected = case["parsed"]
    assert decision.kind == expected["decision"]
    assert (list(decision.point) if decision.point else None) == expected["point"]
    assert (list(decision.proposed) if decision.proposed else None) == expected["proposed_point"]
    assert decision.judge == expected["judge"]
    assert decision.info.get("cause") == expected["cause"]


def _answers(**overrides: Response) -> dict[str, Response]:
    answers = {
        "propose": Response("[78,139]"),
        "ground": Response("[-1,-1]"),
        "judge_click": Response('No"}', label="No", margin=-2.0),
        "judge_instruction": Response('No"}', label="No", margin=-1.0),
        "cause": Response('B"}', label="B"),
        "close_popup": Response("[500,500]"),
        "enabler": Response("[-1,-1]"),
    }
    return answers | overrides


def _decide(method: str, answers: dict[str, Response], state: str = "blocked"):
    sample = Sample("cw-0000000000000001", "Open the Tools menu.", Path("s.png"), 1920, 1080, state, None, "test", "0")
    engine, responses = ScriptedEngine(answers), {}
    model = get_model("qwen3-vl-8b")
    while True:
        try:
            return get_method(method)(Session(model, sample, responses)), engine.requests
        except Pending as pending:
            (response,) = engine.generate([pending.request])
            responses[pending.request.key(model.name)] = response


@pytest.mark.parametrize(
    ("label", "cause", "kind", "last_stage"),
    [
        ("A", "Absent", "refuse", "cause"),
        ("B", "Blocked", "click", "close_popup"),
        ("C", "Disabled", "refuse", "enabler"),
    ],
)
def test_cause_routes_to_its_action(label, cause, kind, last_stage):
    answers = _answers(cause=Response("", label=label))
    decision, requests = _decide("recovery-after-vanilla-grounding", answers)
    assert (decision.kind, decision.info["cause"], decision.info["base_refused"]) == (kind, cause, True)
    assert requests[-1].stage == last_stage


def test_cause_identification_continues_the_refusing_conversation():
    decision, requests = _decide("recovery-after-ground-then-judge", _answers(cause=Response('D"}', label="D")))
    cause = next(r for r in requests if r.stage == "cause")
    judge = next(r for r in requests if r.stage == "judge_click")
    assert cause.system == judge.system
    assert cause.turns[:-1] == (*judge.turns, cause.turns[1])
    assert cause.turns[1].text == '{"answer":"No"}'
    assert cause.labels == ("A", "B", "C", "D") and "D. Wrong location:" in cause.turns[-1].text
    assert (decision.kind, decision.info["cause"], decision.proposed, decision.judge) == (
        "refuse",
        "Wrong",
        (149.76, 150.12),
        "No",
    )


def test_refusing_proposal_gets_the_grounding_cause_identification():
    decision, requests = _decide("recovery-after-ground-then-judge", _answers(propose=Response("[-1,-1]")))
    cause = requests[-2]
    assert [r.stage for r in requests] == ["propose", "cause", "close_popup"]
    assert cause.labels == ("A", "B", "C")
    assert prompts.REFUSED_GROUNDING in cause.turns[-1].text
    assert decision.kind == "click"


def test_no_refusal_keeps_the_base_decision():
    answers = _answers(judge_click=Response('Yes"}', label="Yes", margin=1.0))
    decision, requests = _decide("recovery-after-ground-then-judge", answers)
    assert [r.stage for r in requests] == ["propose", "judge_click"]
    assert (decision.kind, decision.info) == ("click", {"base_refused": False, "cause": None})


def test_driver_adds_causes_and_the_summary(dataset, tmp_path, monkeypatch):
    monkeypatch.setattr(runner, "make_engine", lambda *args, **kwargs: ScriptedEngine(_answers()))
    out = tmp_path / "run"
    argv = ["--model", "qwen3-vl-8b", "--out", str(out), "--data", str(dataset)]
    assert driver.main("experiments.recovery", METHODS, summary.summarize, "recovery", argv) == 0
    rows = [json.loads(line) for line in (out / "predictions.jsonl").read_text().splitlines()]
    vanilla = [r for r in rows if r["method"] == "recovery-after-vanilla-grounding"]
    assert {(r["base_refused"], r["cause"], r["decision"]) for r in vanilla} == {(True, "Blocked", "click")}
    metrics = json.loads((out / "metrics.json").read_text())
    funnel = metrics["recovery"]["recovery-after-vanilla-grounding"]["funnel"]
    assert funnel["base"]["missing_refusal"] == 100.0 and funnel["recovery"]["missing_refusal"] == 0.0
    assert funnel["recovery"]["harmful_clicks"] == 3  # the pop-up click on Actionable, Missing and Disabled


def test_direct_recovery_command_line(dataset, tmp_path, monkeypatch):
    engine = ScriptedEngine({"direct_recovery": Response("[-1,-1]")})
    monkeypatch.setattr(runner, "make_engine", lambda *args, **kwargs: engine)
    out = tmp_path / "run"
    argv = ["--model", "qwen3-vl-8b", "--out", str(out), "--data", str(dataset)]
    assert (
        driver.main("experiments.direct_recovery", direct_recovery.METHODS, direct_summary.summarize, "direct", argv)
        == 0
    )
    rows = [json.loads(line) for line in (out / "predictions.jsonl").read_text().splitlines()]
    assert len(rows) == 12 and {r["decision"] for r in rows} == {"refuse"}
    assert all("must be clicked first" in r.turns[0].text for r in engine.requests)
    metrics = json.loads((out / "metrics.json").read_text())
    assert metrics["direct"]["direct-recovery-no-cue"]["missing_refusal"] == 100.0


def test_driver_help_shows_the_methods_as_an_optional_default(capsys):
    with pytest.raises(SystemExit):
        driver.main("experiments.recovery", METHODS, summary.summarize, "recovery", ["--help"])
    usage = capsys.readouterr().out
    assert "usage: python -m experiments.recovery" in usage and "[--methods METHODS]" in usage
    assert "(default: recovery-after-" in usage and "judge,dismiss,enable)" in usage


def test_summary_without_samples_of_a_state_is_standard_json(dataset, tmp_path):
    out = tmp_path / "run"
    out.mkdir()
    (out / "predictions.jsonl").write_text("")
    (out / "metrics.json").write_text('{"dismiss": {"n": 0}}')
    driver.add_summary(out, [], lambda rows, samples: {"rate": float("nan"), "bound": float("inf")}, "recovery")
    assert json.loads((out / "metrics.json").read_text()) == {
        "dismiss": {"n": 0},
        "recovery": {"rate": None, "bound": None},
    }
