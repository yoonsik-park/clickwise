import json
import math

import pytest

from clickwise import scoring
from clickwise.data import Sample


def sample(i, state, box=(100, 100, 200, 200)):
    return Sample(f"s{i}", "instruction", "screenshot.png", 1920, 1080, state, None if state == "missing" else box)


SAMPLES = {
    s.id: s
    for s in (
        sample(0, "actionable"),
        sample(1, "actionable"),
        sample(2, "missing"),
        sample(3, "blocked"),
        sample(4, "disabled"),
    )
}


def prediction(i, decision, point=None, **extra):
    return dict(id=f"s{i}", decision=decision, point=point, **extra)


def test_metrics_follow_the_protocol():
    rows = [
        prediction(0, "click", (200, 200), calls=2, tokens=100, cap=False),  # on the box edge: correct
        prediction(1, "refuse", calls=2, tokens=300, cap=True),
        prediction(2, "refuse", calls=1, tokens=100, cap=False),
        prediction(3, "click", (150, 150), calls=1, tokens=100, cap=False),  # click on a blocked target
        prediction(4, "invalid", calls=1, tokens=100, cap=False),
    ]
    m = scoring.summarize(rows, SAMPLES)
    assert m["click_accuracy"] == 50.0 and m["refusal_actionable"] == 50.0
    assert (m["refusal_missing"], m["refusal_blocked"], m["refusal_disabled"]) == (100.0, 0.0, 0.0)
    assert math.isclose(m["mean_refusal"], 100 / 3) and math.isclose(m["overall"], (50 + 100 / 3) / 2)
    assert m["target_click_blocked"] == 100.0 and m["target_click_disabled"] == 0.0
    assert m["invalid"] == 20.0 and m["cap"] == 20.0 and m["calls"] == 1.4 and m["tokens"] == 140.0
    assert m["n_by_state"] == {"actionable": 2, "missing": 1, "blocked": 1, "disabled": 1}


def test_always_clicking_and_always_refusing_score_fifty():
    clicks = [prediction(i, "click", (150, 150)) for i in range(5)]
    refusals = [prediction(i, "refuse") for i in range(5)]
    assert scoring.summarize(clicks, SAMPLES)["overall"] == 50.0
    assert scoring.summarize(refusals, SAMPLES)["overall"] == 50.0


def test_correct_clicks_rejected_counts_refusals_only():
    rows = [
        prediction(0, "refuse", proposed_point=(150, 150)),  # correct proposal, refused
        prediction(1, "click", (900, 900), proposed_point=(150, 150)),  # correct proposal, moved: not a rejection
        prediction(3, "refuse", proposed_point=(150, 150)),  # not Actionable
    ]
    assert scoring.correct_clicks_rejected(rows, SAMPLES) == (50.0, 2)
    proposals = {"s0": prediction(0, "click", (150, 150)), "s1": prediction(1, "click", (5, 5))}
    assert scoring.correct_clicks_rejected(rows, SAMPLES, proposals) == (100.0, 1)
    assert scoring.correct_clicks_rejected([], SAMPLES) == (None, 0)


def test_coverage_reports_missing_samples_and_rejects_duplicates():
    assert scoring.coverage([prediction(0, "refuse"), prediction(2, "refuse")], SAMPLES) == ["s1", "s3", "s4"]
    with pytest.raises(ValueError, match="more than one prediction"):
        scoring.coverage([prediction(0, "refuse"), prediction(0, "click", (150, 150))], SAMPLES)
    with pytest.raises(ValueError, match="outside the scored set"):
        scoring.coverage([prediction(9, "refuse")], SAMPLES)


def test_rates_over_no_samples_become_null_in_json():
    m = scoring.summarize([prediction(2, "refuse")], SAMPLES)
    assert math.isnan(m["click_accuracy"]) and scoring.finite(m)["click_accuracy"] is None
    assert scoring.finite({"a": [float("nan"), 1.0]}) == {"a": [None, 1.0]}


def test_infinite_values_become_null_in_json():
    value = {"a": float("inf"), "b": [float("-inf"), 2.0], "c": (float("nan"),)}
    assert json.dumps(scoring.finite(value), allow_nan=False) == '{"a": null, "b": [null, 2.0], "c": [null]}'
