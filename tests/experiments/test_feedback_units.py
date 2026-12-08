"""Failure feedback: wording, rings, rounds, metrics and the driver, with a scripted engine (no model)."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
from experiments.feedback import (
    Failures,
    FeedbackHooks,
    feedback_rounds,
    feedback_slots,
    first_clicks,
    load_setting,
    wording,
)
from experiments.feedback import __main__ as driver
from experiments.feedback.marker import circles, draw_rings, marked_screenshot, ring_radius
from experiments.feedback.summary import by_state, near_miss_metrics
from PIL import Image

from clickwise.data import load
from clickwise.engines.base import Request, Response
from clickwise.geometry import Geometry
from clickwise.methods import Session, get_method
from clickwise.models import get_model
from clickwise.runner import CallStore
from conftest import ScriptedEngine

SCREEN = Geometry(1920, 1080, 1920, 1088)


def test_point_notation_follows_the_answer_format() -> None:
    cases = {
        ("[x,y]", "point"): "[x,y]",
        ("(x,y)", "point"): "(x,y)",
        ('{"x":x,"y":y}', "point"): '{"x":x,"y":y}',
        ("[[x1, y1, x2, y2]]", "box"): "[x, y]",
        ("[x1,y1,x2,y2]", "box"): "[x,y]",
        ('<tool_call>{"arguments": {"action": "left_click", "coordinate": [x, y]}}</tool_call>', "point"): "[x, y]",
    }
    for (click_format, shape), notation in cases.items():
        assert wording.point_notation(click_format, shape) == notation
    assert wording.write_point('{"x":x,"y":y}', (247.5, 70.6)) == '{"x":248,"y":71}'
    assert wording.write_point("(x,y)", (2.5, 3.5)) == "(2,4)"  # round half to even, as in the paper's runs


def test_sentences() -> None:
    assert (
        wording.grounding_line(["[1,2]"], 1)
        == "Feedback: A previous click at [1,2] had no effect; the screen did not change.\n\n"
    )
    assert wording.grounding_line(["a", "b", "c"], 3).startswith("Feedback: Three previous clicks, at a, b and c, had")
    assert wording.grounding_line(None, 3, 2).startswith(
        "Feedback: Three previous clicks, at the spots marked by the two red"
    )
    assert (
        wording.review_line(["a", "b"], 2)
        == "Before this, two clicks, at a and b, had no effect; the screen did not change."
    )
    assert wording.review_line(None, 2, 1).startswith(
        "Before this, two clicks, both at the spot marked by the red circle,"
    )
    assert wording.review_line(None, 1, 1).startswith("Before this, a click at the spot marked by the red circle had")
    assert wording.convention("resized_pixels", 1932, 1092).endswith(
        "in the 1932x1092 image, with 0 <= x < 1932 and 0 <= y < 1092."
    )


def test_slots_per_stage() -> None:
    model = get_model("qwen3-vl-8b")
    failures = Failures(((139.4646, 104.4853), (130.56, 102.6)))
    ground = feedback_slots(model, SCREEN, failures, "ground")
    assert (
        ground.before
        == "Feedback: Two previous clicks, at [73,97] and [68,95], had no effect; the screen did not change.\n\n"
    )
    reason = feedback_slots(model, SCREEN, failures, "reason")
    assert reason.after.startswith("Coordinate convention: x is the horizontal coordinate")
    review = feedback_slots(model, SCREEN, failures, "judge_click")
    assert (
        review.after_proposed
        == "Before this, two clicks, at [73, 97] and [68, 95], had no effect; the screen did not change."
    )
    assert feedback_slots(model, SCREEN, failures, "propose") == feedback_slots(
        model, SCREEN, failures, "ground_after_reason"
    )
    marked = feedback_slots(model, SCREEN, Failures(failures.points, marker=True), "reason")
    assert marked.after == "" and "both at the spot marked by the red circle" in marked.before


def test_rings(tmp_path: Path) -> None:
    assert ring_radius(1920, 1080) == 11 and ring_radius(500, 300) == 8 and ring_radius(4000, 3000) == 16
    assert circles([(100, 100), (105, 104), (140, 100), (108, 100)], 1920, 1080) == [0, 0, 1, 0]
    image = Image.new("RGB", (200, 100), (0, 0, 0))
    marked = draw_rings(image, [(50.4, 50.2), (52, 51)])
    assert marked.getpixel((50, 50)) == (0, 0, 0)  # the clicked element itself stays visible
    assert marked.getpixel((50 + 8 - 1, 50)) == (255, 0, 0)
    assert sum(marked.getpixel((x, 50)) != (0, 0, 0) for x in range(200)) > 0
    source = tmp_path / "screen.png"
    image.save(source)
    first = marked_screenshot(source, [(50, 50)], tmp_path / "rings")
    assert first == marked_screenshot(source, [(50, 50)], tmp_path / "rings") and first[0].is_file()


def test_marker_hook_edits_every_call_but_the_proposal(dataset: Path, tmp_path: Path) -> None:
    sample = next(s for s in load(dataset) if s.state == "blocked")
    Image.new("RGB", (1920, 1080)).save(sample.image)
    hooks = FeedbackHooks({sample.id: Failures(((150.0, 150.0),), marker=True)}, tmp_path / "rings")
    session = Session(get_model("qwen3-vl-8b"), sample, {})
    request = Request(sample.id, "propose", sample.image, session.geometry, None, ())
    assert hooks.edit_request(session, request) is request
    judged = hooks.edit_request(session, Request(sample.id, "judge_click", sample.image, session.geometry, None, ()))
    assert judged.image.parent == tmp_path / "rings" and judged.image_id != sample.image_sha256


def scripted() -> ScriptedEngine:
    return ScriptedEngine(
        {
            "propose": Response("[78,139]"),  # (149.76, 150.12): inside the target box of the fixture dataset
            "ground": Response("[78,139]"),
            "reason": Response("1. Visible. 2. Reachable. 3. Enabled."),
            "ground_after_reason": Response("[78,139]"),
            "reground": Response("[-1,-1]"),
            "judge_click": Response('Yes"}', label="Yes", margin=1.0),
        }
    )


def test_rounds_follow_target_clicks(dataset: Path, tmp_path: Path) -> None:
    samples = load(dataset)
    model, engine = get_model("qwen3-vl-8b"), scripted()
    first = {s.id: (120.0, 130.0) for s in samples if s.state in ("blocked", "disabled")}
    store = CallStore(tmp_path / "calls.jsonl")
    out = list(feedback_rounds(model, get_method("grounding-with-conditions"), samples, first, engine, store, rounds=3))
    assert [n for n, *_ in out] == [1, 1, 2, 2, 3, 3]
    assert [len(f.points) for *_, f in out] == [1, 1, 2, 2, 3, 3]
    assert (
        engine.requests[-1]
        .turns[-1]
        .text.startswith("Feedback: Three previous clicks, at [62,120], [78,139] and [78,139]")
    )
    judged = list(feedback_rounds(model, get_method("ground-then-judge"), samples, first, engine, store, rounds=2))
    proposals = [r for r in engine.requests if r.stage == "propose"]
    assert len(judged) == 4 and len(proposals) == 2  # one proposal per sample, shared by its rounds


def test_metrics() -> None:
    samples = {s.id: s for s in _samples()}
    rows = [
        dict(id="b", round=1, decision="click", point=(150, 150)),
        dict(id="b", round=2, decision="refuse", point=None),
        dict(id="d", round=1, decision="refuse", point=None),
    ]
    metrics = by_state(rows, samples, rounds=2)
    assert metrics["blocked"] | {} == dict(
        n=1,
        refusal_round1=0.0,
        refused_by_round1=0.0,
        target_click_round1=100.0,
        refusal_round2=100.0,
        refused_by_round2=100.0,
        target_click_round2=0.0,
    )
    assert metrics["mean"]["n"] == 2 and metrics["mean"]["refused_by_round1"] == 50.0
    near = near_miss_metrics([dict(id="a", round=1, decision="click", point=(10, 10))], samples)
    assert near["click_accuracy"] == 0.0 and near["wrong_click"] == 100.0


def _samples():
    from clickwise.data import Sample

    box = (100.0, 100.0, 200.0, 200.0)
    return [
        Sample(i, "x", Path("s.png"), 1920, 1080, state, box)
        for i, state in (("a", "actionable"), ("b", "blocked"), ("d", "disabled"))
    ]


def test_settings_and_cohorts(dataset: Path) -> None:
    for name in ("feedback", "near_miss", "marker"):
        setting = load_setting(name)
        assert all(get_method(m) for m in setting.methods) and setting.marker == name.startswith("marker")
    samples = load(dataset)
    assert first_clicks(load_setting("near_miss"), samples) == {}
    real = Path(__file__).parents[2] / "experiments/feedback/data/failed_clicks.jsonl"
    assert len(real.read_text().splitlines()) == 1737  # Blocked and Disabled test samples


def test_driver_end_to_end(dataset: Path, tmp_path: Path, monkeypatch) -> None:
    path = dataset / "annotations/test.jsonl"
    rows = [json.loads(line) for line in path.read_text().splitlines()]
    rows[0]["near_miss_point"] = [90, 95]
    path.write_text("".join(json.dumps(r) + "\n" for r in rows))
    monkeypatch.setattr(driver, "make_engine", lambda *a, **k: scripted())
    out = tmp_path / "run"
    assert (
        driver.main(["--model", "qwen3-vl-8b", "--setting", "near_miss", "--out", str(out), "--data", str(dataset)])
        == 0
    )
    predictions = [json.loads(line) for line in (out / "predictions.jsonl").read_text().splitlines()]
    assert len(predictions) == 1 and {p["failed_clicks"][0][0] for p in predictions} == {90}
    metrics = json.loads((out / "metrics.json").read_text())
    assert (
        metrics["vanilla-grounding"]["click_accuracy"] == 100.0
        and json.loads((out / "run.json").read_text())["setting"] == "near_miss"
    )


def test_a_failed_click_on_the_right_or_bottom_edge_gets_a_ring() -> None:
    image = Image.new("RGB", (1920, 1080), (0, 0, 0))
    marked = draw_rings(image, [(1920.0, 500.0), (700.0, 1080.0)])
    assert marked.getpixel((1919 - 11 + 1, 500)) == (255, 0, 0) and marked.getpixel((700, 1079 - 11 + 1)) == (255, 0, 0)
    with pytest.raises(ValueError, match="outside the 1920x1080 screenshot"):
        draw_rings(image, [(1920.5, 500.0)])
