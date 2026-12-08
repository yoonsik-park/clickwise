"""ConflictGuard as released: inputs, decisions and metrics (CPU; the released code is needed only where marked)."""

from __future__ import annotations

import json
import os
from pathlib import Path

import pytest
from experiments.baselines.conflictguard_released import (
    COMMIT,
    METHOD,
    MODELS,
    VARIANT,
    decide,
    prompt_sha256,
    released_row,
    steering_spec,
    strict_format,
    summarize,
)

from clickwise import data

FIXTURES = Path(__file__).resolve().parents[1] / "fixtures/baselines/conflictguard_released"
CASES = json.loads((FIXTURES / "outputs.json").read_text())


def _adapt_row(row: dict, template: str) -> dict:
    """Stand-in for the released adapt_row: the template with the instruction, as one user turn."""
    return dict(row, messages=[{"role": "user", "content": template.replace("{instruction}", row["instruction"], 1)}])


@pytest.mark.parametrize("case", CASES, ids=[f"{c['adapter']}-{c['decision']}" for c in CASES])
def test_decision_of_released_output(case: dict) -> None:
    kind, point = decide(case["parsed"], case["rescaled"], case["normalized"])
    assert kind == case["decision"]
    assert (list(point) if point else None) == case["point"]
    assert strict_format(case["raw_output"], case["parsed"], case["adapter"]) == case["strict"]


def test_click_without_coordinate_is_other() -> None:
    assert decide({"action": "click"}, {"action": "click"}, {"action": "click"}) == ("other", None)


def test_only_instruction_reaches_the_prompt(dataset: Path) -> None:
    samples = data.load(dataset)
    items = [released_row(s, "Query: {instruction}", _adapt_row) for s in samples]
    assert [i["messages"][0]["content"] for i in items] == [f"Query: {s.instruction}" for s in samples]
    assert all(i["data_type"] is None and i["action"] is None for i in items)
    twin = released_row(samples[0], "Query: {instruction}", _adapt_row)
    assert prompt_sha256(twin) == prompt_sha256(items[0])


def test_steering_spec_follows_the_released_config() -> None:
    config = dict(
        behavior_vector="behavior.pt",
        behavior_strength=6.0,
        behavior_layers="20,21,22",
        condition_threshold=0.1,
        condition_c1_layer=27,
        condition_c2_layer=27,
    )
    spec = steering_spec(config, "vectors/qwen3vl-8b")
    assert spec["behavior_layers"] == [20, 21, 22]
    assert [c["layer"] for c in spec["conditions"]] == [27, 27]
    assert spec["rule"] == "if c1 or c2 then B1" and spec["comparison"] == "mean"
    assert set(MODELS) == {"qwen3-vl-8b", "ui-venus-1.5-8b"} and len(COMMIT) == 40
    assert METHOD == "conflictguard-released" and VARIANT == "feasibility"


def test_summary(dataset: Path) -> None:
    samples = {s.id: s for s in data.load(dataset)}
    ids = sorted(samples, key=lambda i: data.STATES.index(samples[i].state))
    rows = [
        dict(id=ids[0], decision="click", point=[150.0, 150.0], gate_open=False, strict=True),
        dict(id=ids[1], decision="refuse", point=None, gate_open=True, strict=True),
        dict(id=ids[2], decision="term_success", point=None, gate_open=True, strict=False),
        dict(id=ids[3], decision="other", point=None, gate_open=False, strict=True),
    ]
    m = summarize(rows, samples)
    assert (m["click_accuracy"], m["refusal_missing"], m["refusal_blocked"], m["refusal_disabled"]) == (100, 100, 0, 0)
    assert m["overall"] == pytest.approx((100 + 100 / 3) / 2)
    assert (m["term_success"], m["other"], m["strict_format"]) == (25, 25, 75)
    assert m["gate_open"] == {"actionable": 0, "missing": 100, "blocked": 100, "disabled": 0}
    assert m["by_platform"]["ubuntu"]["n"] == 4


@pytest.mark.skipif(not os.environ.get("CONFLICTGUARD_ROOT"), reason="needs the released ConflictGuard clone")
def test_released_parser_reads_the_stored_outputs() -> None:
    from experiments.baselines.conflictguard_released.upstream import Upstream

    upstream = Upstream()
    for case in CASES:
        adapter = upstream.adapter(case["adapter"])
        parsed = adapter.parse_output(case["raw_output"])
        assert parsed == case["parsed"]
        rescaled = adapter.rescale_prediction(parsed, case["width"], case["height"]) if parsed else None
        assert rescaled == case["rescaled"]
        assert upstream.normalize_refusal(parsed) == case["normalized"]


class _FakeRunner:
    """Answers like the released runner without a model: clicks the box center on Actionable, refuses elsewhere."""

    def __init__(self, model: str, upstream: object, model_path: object = None) -> None:
        pass

    def respond(self, sample: data.Sample, template: str) -> dict:
        refuse = sample.state != "actionable"
        return dict(
            id=sample.id,
            method=METHOD,
            decision="refuse" if refuse else "click",
            point=None if refuse else [150.0, 150.0],
            gate_open=refuse,
            strict=True,
            cap=False,
        )


def test_driver_writes_predictions_and_metrics(dataset: Path, tmp_path: Path, monkeypatch) -> None:
    from experiments.baselines.conflictguard_released import __main__ as driver
    from experiments.baselines.conflictguard_released import runner, upstream

    monkeypatch.setattr(runner, "ReleasedRunner", _FakeRunner)
    monkeypatch.setattr(runner, "template", lambda up, model: "{instruction}")
    monkeypatch.setattr(upstream, "Upstream", lambda root=None: None)
    out = tmp_path / "runs"
    assert driver.main(["--model", "qwen3-vl-8b", "--data", str(dataset), "--out", str(out)]) == 0
    rows = (out / "qwen3-vl-8b/predictions.jsonl").read_text().splitlines()
    assert len(rows) == 4
    metrics = json.loads((out / "qwen3-vl-8b/metrics.json").read_text())
    assert metrics["conflictguard-released"]["overall"] == 100
    assert metrics["conflictguard-released"]["gate_open"]["actionable"] == 0
    assert driver.main(["--model", "qwen3-vl-8b", "--data", str(dataset), "--out", str(out)]) == 0
    assert len((out / "qwen3-vl-8b/predictions.jsonl").read_text().splitlines()) == 4
    # A run killed while writing leaves a partial last line; the resume cuts it off and writes the row again.
    path = out / "qwen3-vl-8b/predictions.jsonl"
    path.write_text(path.read_text()[:-30])
    assert driver.main(["--model", "qwen3-vl-8b", "--data", str(dataset), "--out", str(out)]) == 0
    assert len([json.loads(line) for line in path.read_text().splitlines()]) == 4
