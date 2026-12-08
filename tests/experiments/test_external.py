"""External benchmarks: adapters on the official layouts, the summary table, and the driver with a scripted engine."""

import csv
import hashlib
import json
import shutil
from pathlib import Path

import experiments.external  # noqa: F401  (registers the adapters)
import pytest
from experiments.external import __main__ as driver
from experiments.external import summary
from experiments.external.datasets import BENCHMARKS, FOLDERS
from PIL import Image

from clickwise.data import ACTIONABLE, MISSING, load
from clickwise.engines.base import Response
from clickwise.models import get_model
from conftest import ScriptedEngine

FIXTURES = Path(__file__).parents[1] / "fixtures/external"
IMAGES = {
    "ScreenSpot-Pro/images": ["vscode_mac/screen_a.png"],
    "ScreenSpot-v2/screenspotv2_image": ["desktop_screen.png", "mobile_screen.png", "web_screen.png"],
    "VenusBench-GD/images": ["mobile/weather/screen_b.png", "web/shop/screen_c.png"],
    "OSWorld-G/benchmark/images": ["abc.png", "def.png"],
}


@pytest.fixture
def root(tmp_path: Path) -> Path:
    """The four benchmarks in their release layouts, with 100x100 screenshots."""
    out = tmp_path / "external"
    shutil.copytree(FIXTURES, out)
    for folder, names in IMAGES.items():
        for name in names:
            path = out / folder / name
            path.parent.mkdir(parents=True, exist_ok=True)
            Image.new("RGB", (100, 100), (255, 255, 255)).save(path)
    return out


def all_samples(root: Path) -> dict:
    return {s.id: s for b in BENCHMARKS for s in driver.samples(root, b)}


def key(name: str, instruction: str) -> str:
    return hashlib.sha256(f"{name}\n{instruction}".encode()).hexdigest()[:12]


def test_adapters_follow_the_release_layouts(root):
    ssp = load(root / FOLDERS["screenspot-pro"], "test", "screenspot-pro")
    assert [s.id for s in ssp] == ["ssp-vscode_macos_0", "ssp-vscode_macos_1"]
    assert ssp[0].target_box == (40, 40, 60, 60) and ssp[0].state == ACTIONABLE
    assert (ssp[0].width, ssp[0].height, ssp[0].meta) == (
        100,
        100,
        {"benchmark": "screenspot-pro", "platform": "macos"},
    )
    assert ssp[0].image_sha256 == hashlib.sha256(ssp[0].image.read_bytes()).hexdigest()

    ssv2 = driver.samples(root, "screenspot-v2")
    assert [s.id for s in ssv2][0] == "ssv2-desktop-0000-" + key("desktop_screen.png", "open the desktop menu")
    assert ssv2[0].target_box == (5, 6, 15, 26)  # [x, y, width, height] -> [x1, y1, x2, y2]
    assert [s.meta["platform"] for s in ssv2] == ["desktop", "mobile", "web"]

    venus = driver.samples(root, "venusbench-gd-refusal")
    assert [s.id for s in venus][1] == "vbgd-0001-" + key("web/shop/screen_c.png", "Click the gift card link.")
    assert all(s.state == MISSING and s.target_box is None for s in venus)
    assert [s.meta["platform"] for s in venus] == ["mobile", "web"]

    osworld = driver.samples(root, "osworld-g-infeasible")
    assert [s.id for s in osworld] == ["osg-abc-1", "osg-def-1"]  # box_type "refusal" only

    with pytest.raises(ValueError):
        load(root / FOLDERS["osworld-g-infeasible"], "calibration", "osworld-g-infeasible")


def prediction(sample_id, decision, point=None, model="m", method="grounding-with-conditions"):
    return dict(id=sample_id, model=model, method=method, decision=decision, point=point)


def test_summary_scores_each_benchmark(root):
    samples = all_samples(root)
    rows = [
        prediction("ssp-vscode_macos_0", "click", (50, 50)),  # hit
        prediction("ssp-vscode_macos_1", "refuse"),
        *[prediction(s.id, "click", (10, 10)) for s in samples.values() if s.meta["benchmark"] == "screenspot-v2"],
        *[prediction(s.id, "refuse") for s in samples.values() if s.meta["benchmark"] == "venusbench-gd-refusal"],
        prediction("osg-abc-1", "refuse"),
        prediction("osg-def-1", "invalid"),
    ]
    (row,) = summary.table(rows, samples, ["m"], ["grounding-with-conditions"])
    assert (row["click_screenspot_pro"], row["refused_screenspot_pro"], row["click_screenspot_v2"]) == (
        50.0,
        50.0,
        100.0,
    )
    assert (row["refusal_venusbench_gd"], row["refusal_osworld_g"]) == (100.0, 50.0)
    assert (row["click_mean"], row["refusal_mean"], row["combined"]) == (75.0, 75.0, 75.0)
    assert row["n"] == 9 and row["invalid"] == 100 / 9
    assert not row["complete"]  # the fixtures are not the full benchmarks
    (mean,) = summary.group_means([{**row, "model": "a"}, {**row, "model": "b", "combined": 25.0}], ["a", "b"])
    assert mean["combined"] == 50.0


def test_engine_options_raise_the_context_for_large_screens():
    options = driver.engine_options(get_model("qwen3-vl-8b"), "screenspot-pro")
    assert options["max_model_len"] == 17920 and options["max_num_seqs"] == 1
    assert options["limit_mm_per_prompt"] == {"image": {"count": 1, "width": 6016, "height": 3384}}
    assert driver.engine_options(get_model("gta1-7b"), "osworld-g-infeasible") == {
        "limit_mm_per_prompt": {"image": {"count": 1, "width": 2880, "height": 1800}}
    }


def test_run_and_summarize_with_a_scripted_engine(root, tmp_path, monkeypatch):
    engine = ScriptedEngine(
        {
            "ground": Response("[500,500]", input_tokens=10, output_tokens=4),  # (50, 50) on a 100x100 screen
            "propose": Response("[500,500]", input_tokens=10, output_tokens=4),
            "judge_click": Response('No"}', input_tokens=12, output_tokens=1, label="No", margin=-1.0),
        }
    )
    created = []

    def fake_engine(model, name, *, model_path=None, **options):
        created.append(options)
        return engine

    monkeypatch.setattr(driver, "make_engine", fake_engine)
    out = tmp_path / "run"
    methods = "vanilla-grounding,ground-then-judge"
    common = ["--model", "qwen3-vl-8b", "--methods", methods, "--root", str(root), "--out", str(out)]
    assert driver.main(["run", *common, "--benchmarks", "screenspot-pro,osworld-g-infeasible"]) == 0
    assert created[0]["max_model_len"] == 17920 and "max_model_len" not in created[1]
    rows = [json.loads(line) for line in (out / "screenspot-pro/predictions.jsonl").read_text().splitlines()]
    assert {(r["id"], r["method"], r["decision"]) for r in rows} == {
        ("ssp-vscode_macos_0", "vanilla-grounding", "click"),
        ("ssp-vscode_macos_1", "vanilla-grounding", "click"),
        ("ssp-vscode_macos_0", "ground-then-judge", "refuse"),
        ("ssp-vscode_macos_1", "ground-then-judge", "refuse"),
    }
    assert json.loads((out / "screenspot-pro/run.json").read_text())["dataset"]["name"] == "screenspot-pro"

    files = [str(p) for p in sorted(out.glob("*/predictions.jsonl"))]
    assert driver.main(["summarize", "--root", str(root), "--predictions", *files, "--out", str(tmp_path / "s")]) == 0
    with open(tmp_path / "s/external.csv") as handle:
        table = {r["method"]: r for r in csv.DictReader(handle)}
    assert float(table["vanilla-grounding"]["click_screenspot_pro"]) == 50.0
    assert float(table["ground-then-judge"]["refusal_osworld_g"]) == 100.0
    with open(tmp_path / "s/external_rejected_clicks.csv") as handle:
        (rejected,) = csv.DictReader(handle)  # the proposed click (50, 50) hits the first box and misses the second
    assert (rejected["method"], rejected["refused"], rejected["on_target"]) == ("ground-then-judge", "2", "50.0")


def test_rejected_clicks_split_refusals_by_the_proposed_click(root):
    samples = all_samples(root)

    def row(sample_id, method, decision, proposed=None, model="a"):
        return dict(id=sample_id, model=model, method=method, decision=decision, point=None, proposed_point=proposed)

    first, second = "ssp-vscode_macos_0", "ssp-vscode_macos_1"  # the box of the first is (40, 40, 60, 60)
    rows = [
        row(first, "ground-then-judge", "refuse", (50, 50)),  # the rejected click was on the target
        row(second, "ground-then-judge", "refuse", (9, 9)),
        row(first, "judge-then-ground", "refuse"),  # judged before any click: the proposal is that of Ground-then-Judge
        row(second, "judge-then-ground", "click"),
        row(first, "ground-then-judge", "refuse", (9, 9), model="b"),
        row(second, "ground-then-judge", "click", (9, 9), model="b"),
        row("osg-abc-1", "ground-then-judge", "refuse", (50, 50)),  # another benchmark
        row(first, "judge-then-ground", "refuse", model="c"),  # no Ground-then-Judge row: no proposed click
    ]
    table = {(r["model"], r["method"]): r for r in summary.rejected_clicks(rows, samples, ["a", "b", "c"], ["a", "b"])}
    assert set(table) == {
        ("a", "ground-then-judge"),
        ("a", "judge-then-ground"),
        ("b", "ground-then-judge"),
        ("pooled", "ground-then-judge"),
    }
    own = table["a", "ground-then-judge"]
    assert (own["refused"], own["proposed_on_target"], own["on_target"], own["off_target"]) == (2, 1, 50.0, 50.0)
    assert table["a", "judge-then-ground"]["on_target"] == 100.0
    pooled = table["pooled", "ground-then-judge"]
    assert (pooled["refused"], pooled["proposed_on_target"]) == (3, 1) and pooled["on_target"] == 100 / 3


def test_summarize_stops_without_rows_of_the_benchmarks(root, tmp_path):
    path = tmp_path / "predictions.jsonl"
    path.write_text(json.dumps(prediction("cw-0000000000000000", "refuse")) + "\n")
    with pytest.raises(SystemExit, match="no row of the external benchmarks"):
        driver.main(["summarize", "--root", str(root), "--predictions", str(path), "--out", str(tmp_path / "s")])
