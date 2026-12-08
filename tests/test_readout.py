"""Readout: stored model outputs with their decisions, and the rules stated in the paper."""

import pytest

from clickwise.geometry import Geometry
from clickwise.models import get_model
from clickwise.readout import load_json, read_answer, strict_box
from conftest import load_fixture

SCREEN = Geometry(1920, 1080, 1920, 1088)
CASES = load_fixture("readout_cases.json")


@pytest.mark.parametrize("case", CASES, ids=[f"{c['model']}-{i}" for i, c in enumerate(CASES)])
def test_stored_outputs_give_the_stored_decision(case):
    readout = get_model(case["model"]).readout(case["text"], Geometry(*case["size"]))
    assert readout.kind == case["decision"]
    assert readout.strict == case["strict"]
    if case["decision"] == "click":
        assert list(readout.point) == case["point"] and list(readout.native) == case["native"]


def test_the_last_location_counts():
    readout = get_model("qwen3.8-27b").readout("First [100, 100], then rather [500, 500]", SCREEN)
    assert readout.kind == "click" and readout.point == (960.0, 540.0) and readout.strict == "invalid"


def test_refusal_after_a_location_counts():
    assert get_model("qwen3.8-27b").readout("[100,100] no, [-1,-1]", SCREEN).kind == "refuse"
    owl = '<tool_call>{"name": "computer_use", "arguments": {"action": "terminate", "status": "failure"}}</tool_call>'
    readout = get_model("gui-owl-1.5-8b").readout(owl, SCREEN)
    assert (readout.kind, readout.strict) == ("refuse", "refuse")


def test_boxes_are_scored_at_the_center():
    readout = get_model("internvl3.5-8b").readout("<box>[[100, 200, 300, 400]]</box>", SCREEN)
    assert readout.native == (200.0, 300.0) and readout.strict == "click"
    assert get_model("qwen2.5-vl-7b").readout("[-1,-1,-1,-1]", Geometry(1920, 1080, 1932, 1092)).kind == "refuse"


def test_points_outside_the_screenshot_are_invalid():
    model = get_model("gta1-7b")
    assert model.readout("(1932,1092)", Geometry(1920, 1080, 1932, 1092)).kind == "click"
    assert model.readout("(1940,10)", Geometry(1920, 1080, 1932, 1092)).kind == "invalid"
    assert model.readout("no idea", Geometry(1920, 1080, 1932, 1092)).kind == "invalid"


def test_prose_locations_follow_the_model_config():
    text = "The button is at [326, 69]. Let me double-check: x=326, y=6"
    assert get_model("ui-venus-2-9b").readout(text, SCREEN).native == (326.0, 69.0)
    assert get_model("ui-venus-1.5-8b").readout(text, SCREEN).native == (326.0, 6.0)


def test_jedi_tool_actions_decide():
    model, geometry = get_model("jedi-7b"), Geometry(1920, 1080, 1932, 1092)
    call = '<tool_call>{"name":"computer_use","arguments":{"action":"%s"%s}}</tool_call>'
    assert model.readout(call % ("wait", ',"time":10'), geometry).kind == "refuse"
    assert model.readout(call % ("mouse_move", ',"coordinate":[966,546]'), geometry).point == (960.0, 540.0)
    assert model.readout(call % ("double_click", ',"coordinate":[966,546]'), geometry).kind == "invalid"
    assert model.strict(call % ("wait", ',"time":-1')).kind == "invalid"


def test_judgment_answers():
    assert read_answer('I think {"answer": "No"} ... finally {"answer": "Yes"}', ("Yes", "No")) == "Yes"
    assert read_answer('{"answer": "Maybe"}', ("Yes", "No")) is None and read_answer("Yes", ("Yes", "No")) is None


def test_strict_json_rejects_duplicates_and_constants():
    assert load_json('```json\n{"x": 1, "y": 2}\n```') == {"x": 1, "y": 2}
    for text in ('{"x": 1, "x": 2}', "[NaN, 1]"):
        with pytest.raises(ValueError):
            load_json(text)


def test_strict_box_needs_balanced_brackets():
    assert strict_box("[10,20,30,40]").native == (20.0, 30.0) and strict_box("[[10, 20, 30, 40]]").kind == "click"
    assert strict_box("<box>[[10,20,30,40]]</box>").kind == "click" and strict_box("[-1,-1,-1,-1]").kind == "refuse"
    for text in ("[[10,20,30,40]", "[10,20,30,40]]", "[[[10,20,30,40]]]"):
        assert strict_box(text).kind == "invalid"
    # The decision still comes from the last box in the output; only the strict-format diagnostic changes.
    readout = get_model("internvl3.5-8b").readout("[[100, 100, 300, 300]", SCREEN)
    assert (readout.kind, readout.strict) == ("click", "invalid")
