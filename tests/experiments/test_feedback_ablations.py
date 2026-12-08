"""Ablations: refusal bar canvas and readout, review variants, probe metrics, the driver (scripted engine)."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
from experiments.ablations import __main__ as driver
from experiments.ablations.refusal_bar import bar_canvas, place
from experiments.ablations.summary import auroc, separation
from PIL import Image

from clickwise.data import Sample, load
from clickwise.engines.base import Response
from clickwise.methods import Pending, Session, get_method
from clickwise.models import get_model
from conftest import ScriptedEngine


def test_canvas_keeps_the_screenshot_and_adds_gap_and_bar() -> None:
    screen = Image.new("RGB", (1920, 1080), (10, 20, 30))
    canvas, bar = bar_canvas(screen)
    assert canvas.size == (1920, 1178) and bar == (0, 1102, 1920, 1178)
    assert canvas.crop((0, 0, 1920, 1080)).tobytes() == screen.tobytes()
    assert canvas.getpixel((5, 1090)) == (128, 128, 128) and canvas.getpixel((5, 1105)) == (176, 0, 32)


def test_refusal_bar_readout() -> None:
    sample = Sample(
        "x",
        "Open it.",
        Path("c.png"),
        1920,
        1178,
        "actionable",
        meta=dict(screen=(1920, 1080), bar_box=(0, 1102, 1920, 1178)),
    )
    session = Session(get_model("qwen3-vl-8b"), sample, {})
    assert place(session, "click", (1920.0, 1080.0), "") == ("click", "screen")  # edges belong to the screenshot
    assert place(session, "click", (900.0, 1150.0), "") == ("refuse", "bar")
    assert place(session, "click", (900.0, 1090.0), "") == ("refuse", "gap")
    assert place(session, "refuse", None, "[-1,-1]") == ("refuse", "native")
    assert place(session, "invalid", None, "NOT POSSIBLE") == ("invalid", "text_not_possible")
    assert place(session, "invalid", None, "hm") == ("invalid", "invalid_other")


def test_refusal_bar_prompt_replaces_the_refusal_sentence() -> None:
    sample = Sample(
        "x",
        "Open it.",
        Path("c.png"),
        1920,
        1178,
        "actionable",
        meta=dict(screen=(1920, 1080), bar_box=(0, 1102, 1920, 1178)),
    )
    with pytest.raises(Pending) as pending:
        get_method("vanilla-grounding-with-refusal-bar")(Session(get_model("gta1-7b"), sample, {}))
    text = pending.value.request.turns[-1].text
    assert "click the NOT POSSIBLE bar below the screenshot instead." in text and "(-1,-1)" not in text


def test_reviewer_role_ablation_and_probes_change_only_the_review_call() -> None:
    sample = Sample("x", "Open it.", Path("s.png"), 1920, 1080, "disabled", (100.0, 100.0, 200.0, 200.0))
    model = get_model("gui-owl-1.5-8b")
    for name, system_start in (
        ("ground-then-judge-without-reviewer-role", "# Tools"),
        ("state-condition-only", "You are an action reviewer"),
        ("grayed-out-question", "You are looking at a screenshot"),
    ):
        responses: dict = {}
        with pytest.raises(Pending) as first:
            get_method(name)(Session(model, sample, responses))
        responses[first.value.request.key(model.name)] = Response(
            '<tool_call>{"name": "computer_use", "arguments": '
            '{"action": "left_click", "coordinate": [78, 139]}}</tool_call>'
        )
        with pytest.raises(Pending) as review:
            get_method(name)(Session(model, sample, responses))
        assert review.value.request.stage == "judge_click" and review.value.request.system.startswith(system_start)
        responses[review.value.request.key(model.name)] = Response('Yes"}', label="Yes", margin=2.0)
        decision = get_method(name)(Session(model, sample, responses))
        assert decision.kind == ("refuse" if name == "grayed-out-question" else "click")


def test_auroc_and_separation() -> None:
    assert auroc([3.0, 2.0], [1.0, 0.0]) == 1.0 and auroc([1.0], [1.0]) == 0.5 and auroc([0.0, 2.0], [1.0]) == 0.5
    samples = {
        i: Sample(i, "x", Path("s.png"), 10, 10, s)
        for i, s in (("d1", "disabled"), ("d2", "disabled"), ("a", "actionable"))
    }
    review = separation({"d1": -2.0, "d2": 1.0, "a": 3.0}, samples, yes_refuses=False)
    assert review["auroc"] == 1.0 and review["disabled_refused"] == 50.0 and review["actionable_kept"] == 100.0
    grayed = separation({"d1": 2.0, "d2": 1.0, "a": -3.0}, samples, yes_refuses=True)
    assert grayed["balanced_accuracy"] == 100.0


@pytest.mark.parametrize("config", ["probe", "without_reviewer_role"])
def test_driver_end_to_end(config: str, dataset: Path, tmp_path: Path, monkeypatch) -> None:
    engine = ScriptedEngine({"propose": Response("[78,139]"), "judge_click": Response('No"}', label="No", margin=-1.0)})
    monkeypatch.setattr(driver, "make_engine", lambda *a, **k: engine)
    out = tmp_path / config
    assert driver.main(["--config", config, "--model", "qwen3-vl-8b", "--out", str(out), "--data", str(dataset)]) == 0
    rows = [json.loads(line) for line in (out / "predictions.jsonl").read_text().splitlines()]
    metrics = json.loads((out / "metrics.json").read_text())
    if config == "probe":
        assert {load(dataset)[0].id} | {r["id"] for r in rows} == {
            s.id for s in load(dataset) if s.state in ("actionable", "disabled")
        }
        assert metrics["grayed-out-question"]["all"]["disabled_refused"] == 0.0
        # The Yes/No judgment of the probe table is Ground-then-Judge on the cohort: a No is its refusal side.
        judgment = metrics["ground-then-judge"]
        assert set(judgment) == {"all", "ubuntu"} and judgment["all"]["disabled_refused"] == 100.0
        assert (judgment["all"]["n_disabled"], judgment["all"]["actionable_kept"]) == (1, 0.0)
    else:
        assert len(rows) == 4 and metrics["ground-then-judge-without-reviewer-role"]["refusal_blocked"] == 100.0


def test_refusal_bar_driver(dataset: Path, tmp_path: Path, monkeypatch) -> None:
    Image.new("RGB", (1920, 1080)).save(dataset / "images/screen.png")
    engine = ScriptedEngine({"ground": Response("[500,990]")})  # y = 990 / 1000 of the canvas: on the bar
    monkeypatch.setattr(driver, "make_engine", lambda *a, **k: engine)
    out = tmp_path / "bar"
    assert (
        driver.main(["--config", "refusal_bar", "--model", "qwen3-vl-8b", "--out", str(out), "--data", str(dataset)])
        == 0
    )
    rows = [json.loads(line) for line in (out / "predictions.jsonl").read_text().splitlines()]
    assert {r["readout"] for r in rows} == {"bar"} and {r["decision"] for r in rows} == {"refuse"}
    assert "missing_bar" in json.loads((out / "metrics.json").read_text())["vanilla-grounding-with-refusal-bar"]
