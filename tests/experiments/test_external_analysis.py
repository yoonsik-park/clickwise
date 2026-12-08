"""Scoring-only analyses on a small dataset: pairs, platform and collector breakdown, cost, refusals on Actionable."""

import json
import math
from pathlib import Path

import pytest
from experiments.analysis import actionable, cost, pairs, predictions

from clickwise.data import load
from conftest import write_png

BOXES = {"actionable": [0, 0, 10, 10], "disabled": [20, 20, 30, 30], "blocked": [40, 40, 50, 50], "missing": None}
PLATFORMS, COLLECTORS = ("ubuntu", "android"), ("claude_code", "codex")


def sid(state, platform, collector):
    return f"cw-{state[:2]}-{platform}-{collector}"


@pytest.fixture
def data(tmp_path: Path) -> Path:
    """One screenshot per (platform, collector) holding one sample of each state; a twin and a pair for calibration."""
    root = tmp_path / "data"
    (root / "annotations").mkdir(parents=True)
    rows = []
    for platform in PLATFORMS:
        for collector in COLLECTORS:
            image = write_png(root / f"{platform}_{collector}.png")
            for state, box in BOXES.items():
                rows.append(
                    dict(
                        id=sid(state, platform, collector),
                        split="test",
                        state=state,
                        instruction=f"{state} item",
                        image=image.name,
                        image_sha256=f"{platform}-{collector}",
                        width=100,
                        height=100,
                        platform=platform,
                        task_id=f"task-{platform}-{collector}",
                        collector=collector,
                        target_box=box,
                        twin_of=None,
                        pair_id=sid("actionable", platform, collector) if state == "missing" else None,
                    )
                )
    (root / "annotations/test.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
    calibration = [
        dict(id="cw-c-disabled", state="disabled", target_box=BOXES["disabled"], twin_of=None, pair_id=None),
        dict(id="cw-c-twin", state="actionable", target_box=BOXES["actionable"], twin_of="cw-c-disabled", pair_id=None),
        dict(id="cw-c-missing", state="missing", target_box=None, twin_of=None, pair_id="cw-c-actionable"),
        dict(id="cw-c-actionable", state="actionable", target_box=BOXES["actionable"], twin_of=None, pair_id=None),
    ]
    common = dict(
        split="calibration",
        instruction="item",
        image="ubuntu_claude_code.png",
        image_sha256="c",
        width=100,
        height=100,
        platform="ubuntu",
        task_id="task-c",
        collector="claude_code",
    )
    (root / "annotations/calibration.jsonl").write_text(
        "".join(json.dumps({**common, **r}) + "\n" for r in calibration)
    )
    return root


def decide(sample, collector_hits=True):
    """Hit on Actionable for Claude Code samples (a far click for Codex), refuse everything else."""
    if sample.state == "actionable":
        hit = sample.meta["collector"] == "claude_code" or not collector_hits
        return dict(decision="click", point=(5, 5) if hit else (90, 90))
    return dict(decision="refuse", point=None)


def rows_for(samples, model="m", method="ground-then-judge", **kw):
    out = {}
    for s in samples:
        out[s.id] = dict(
            id=s.id, model=model, method=method, calls=2, tokens=30, tokens_in=24, tokens_out=6, **decide(s, **kw)
        )
    return out


def test_pairs(data):
    test = {s.id: s for s in load(data, "test")}
    rows = rows_for(test.values())
    missing = pairs.missing_pairs(test)
    assert len(missing) == 4 and missing[0] == (
        sid("missing", "android", "claude_code"),
        sid("actionable", "android", "claude_code"),
    )
    assert pairs.missing_pair_rates(rows, test, missing) == dict(
        pair=50.0, both_refused=0.0, neither_refused=0.0, refusal=100.0, click=50.0
    )
    screens = pairs.screen_pairs(test, "disabled")
    assert len(screens) == 4 and all(len(p) == 1 for p in screens.values())
    weights, chosen = pairs.select(screens, "screen", test)
    assert weights == [1.0] * 4 and pairs.rates(rows, test, chosen, weights)["pair"] == 50.0
    assert pairs.select(screens, "near", test)[1] == chosen

    calibration = {s.id: s for s in load(data, "calibration")}
    by_state = pairs.calibration_pairs(calibration)
    assert by_state == {"disabled": [("cw-c-disabled", "cw-c-twin")], "missing": [("cw-c-missing", "cw-c-actionable")]}
    cal_rows = rows_for(calibration.values())
    assert pairs.rates(cal_rows, calibration, by_state["disabled"]) == dict(
        click=100.0, refusal=100.0, pair=100.0, a_refused=0.0, both_refused=0.0
    )
    assert pairs.calibration_intervals([cal_rows], calibration, by_state["missing"])["pair"] == (100.0, 100.0)


def test_breakdown_by_platform_and_collector(data):
    pytest.importorskip("numpy")
    from experiments.analysis import breakdown

    test = load(data, "test")
    cells = {("m", "ground-then-judge"): rows_for(test)}
    table = breakdown.Breakdown(test, cells)
    rates = table.platform_rates(("m", "ground-then-judge"))
    assert rates["actionable|ubuntu"] == 50.0 and rates["disabled|android"] == 100.0
    gap = table.gap(("m", "ground-then-judge"), [1.0] * len(test))
    assert list(gap) == [100.0, 0.0, 0.0, 0.0, 0.0, 50.0]  # click, M, B, D, mean refusal, overall
    out = breakdown.collector_table(table, ["m"], ["ground-then-judge"])
    assert out["n"]["actionable"] == [2, 2] and out["n_tasks"] == 4
    assert out["gaps"]["m|ground-then-judge"]["gap"][0] == 100.0 and len(out["gaps"]["m|ground-then-judge"]["ci"]) == 6


def test_cost_and_refusals_on_actionable(data):
    test = load(data, "test")
    rows = rows_for(test)
    assert cost.cost(list(rows.values())) == dict(n=16, calls=2.0, input=24.0, output=6.0, tokens=30.0)
    own = rows_for(test, collector_hits=False)  # the own grounding click is always correct
    result = actionable.refusals_on_actionable(own, rows, [s for s in test if s.state == "actionable"])
    assert result["own_click_correct"] == 100.0 and result["click"] == 50.0 and result["precision"] == 50.0
    assert result["correct_refused"] == 0.0 and math.isnan(result["wrong_refused"])
    assert result["refusals_on_wrong_clicks"] == 0.0


def test_predictions_and_driver(data, tmp_path):
    pytest.importorskip("numpy")
    from experiments.analysis import __main__ as driver

    test, calibration = load(data, "test"), load(data, "calibration")
    path = tmp_path / "predictions.jsonl"
    lines = []
    for method in ("grounding-without-refusal", "vanilla-grounding", "ground-then-judge"):
        for s in test + calibration:
            row = rows_for([s], method=method, collector_hits=method != "ground-then-judge")[s.id]
            lines.append(json.dumps({**row, "point": list(row["point"]) if row["point"] else None}))
    path.write_text("\n".join(lines) + "\n")
    rows = predictions.read([path])
    assert rows[0]["point"] in (None, (5.0, 5.0), (90.0, 90.0)) and len(rows) == 3 * 20
    assert driver.main(["--data", str(data), "--predictions", str(path), "--out", str(tmp_path / "out")]) == 0
    written = sorted(p.name for p in (tmp_path / "out").iterdir())
    assert written == [
        "actionable_refusals.csv",
        "collector.json",
        "cost.csv",
        "pairs_calibration.csv",
        "pairs_intervals.json",
        "pairs_test_missing.csv",
        "pairs_test_screen.csv",
        "platform.json",
    ]


def _strict_json(path: Path):
    def constant(name: str):
        raise ValueError(f"{path.name} holds the non-standard constant {name}")

    return json.loads(path.read_text(), parse_constant=constant)


def test_driver_skips_models_without_a_complete_test_run_and_writes_standard_json(data, tmp_path):
    pytest.importorskip("numpy")
    from experiments.analysis import __main__ as driver

    test, calibration = load(data, "test"), load(data, "calibration")
    rows = []
    for method in ("grounding-without-refusal", "vanilla-grounding", "ground-then-judge"):
        rows += rows_for(test + calibration, method=method).values()
        rows += rows_for(calibration, model="calibration-only", method=method).values()
        rows += rows_for(test[:3], model="partial", method=method).values()
    out = tmp_path / "out"
    driver.analyses(str(data), rows, out)
    platform, collector = _strict_json(out / "platform.json"), _strict_json(out / "collector.json")
    assert set(platform["models"]) == {"m|vanilla-grounding", "m|ground-then-judge"}
    assert set(collector["gaps"]) == set(platform["models"])
    # With four tasks a bootstrap draw can miss every sample of an agent; such draws carry no gap.
    assert collector["gaps"]["m|ground-then-judge"]["ci"][0] == [100.0, 100.0]
    _strict_json(out / "pairs_intervals.json")
    with open(out / "cost.csv") as handle:
        assert {line.split(",")[0] for line in handle.read().splitlines()[1:]} == {"m"}


def test_bootstrap_interval_ignores_draws_without_a_value():
    np = pytest.importorskip("numpy")
    from experiments.analysis import breakdown

    assert breakdown._interval(np.array([0.0, 1.0, 2.0, 3.0, 4.0])) == [0.1, 3.9]
    assert breakdown._interval(np.array([0.0, np.nan, 2.0, 4.0])) == breakdown._interval(np.array([0.0, 2.0, 4.0]))
    assert all(math.isnan(v) for v in breakdown._interval(np.array([np.nan, np.nan])))
