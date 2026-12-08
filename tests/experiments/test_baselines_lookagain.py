"""LookAgain baseline: readout of upstream trajectories, request records, server script, prediction rows."""

from __future__ import annotations

import base64
import io
import json
import os
from pathlib import Path

import pytest
from experiments.baselines.lookagain import agent, harness, server, upstream
from experiments.baselines.lookagain.readout import decide, reason

from clickwise import scoring
from clickwise.data import load

FIXTURES = Path(__file__).resolve().parents[1] / "fixtures/baselines/lookagain"
CASES = json.loads((FIXTURES / "trajectories.json").read_text())


def last_locate(turns: list[dict]) -> list[dict] | None:
    """Stand-in for the release's fallback: boxes of the last locate of a trajectory without confirm."""
    if any(t.get("tool_name") == "confirm" for t in turns):
        return None
    for turn in reversed(turns):
        if turn.get("tool_name") == "locate":
            args = turn["tool_args"]
            return [{"bbox_2d": [float(args[k]) for k in ("x1", "y1", "x2", "y2")]}]
    return None


@pytest.mark.parametrize("case", CASES, ids=[c["expected"]["reason"] + "-" + c["id"][-4:] for c in CASES])
def test_stored_trajectories_give_stored_decisions(case: dict) -> None:
    outcome = decide(case["result"], case["width"], case["height"], last_locate)
    expected = case["expected"]
    assert outcome.kind == expected["decision"]
    assert (list(outcome.point) if outcome.point else None) == expected["point"]
    assert (outcome.strict, outcome.reason, outcome.turns) == tuple(expected[k] for k in ("strict", "reason", "turns"))


def test_center_outside_the_screenshot_is_invalid() -> None:
    result = {"status": "success", "pred_bboxes": [{"bbox_2d": [990.0, 10.0, 1030.0, 20.0]}], "turns": []}
    result["turns"] = [{"tool_name": "confirm", "tool_args": {"status": "success"}, "error": None}]
    outcome = decide(result, 100, 100, last_locate)
    assert (outcome.kind, outcome.strict, outcome.point) == ("invalid", "invalid", None)


def test_server_errors_are_not_decisions() -> None:
    result = {"status": "failed", "feedback": "Model API error: timeout", "turns": [{"error": "APITimeoutError"}]}
    assert reason(result) == "api_error"
    with pytest.raises(ValueError):
        decide(result, 100, 100, last_locate)


def _png_url(color: tuple[int, int, int]) -> str:
    from PIL import Image

    buffer = io.BytesIO()
    Image.new("RGB", (4, 3), color).save(buffer, format="PNG")
    return "data:image/png;base64," + base64.b64encode(buffer.getvalue()).decode()


def test_requests_are_recorded_by_image_content() -> None:
    message = {"role": "user", "content": [{"type": "image_url", "image_url": {"url": _png_url((255, 0, 0))}}]}
    arguments = {"model": "m", "messages": [message], "tools": [{"type": "function"}], "temperature": 0.0}
    described = agent.describe_request(arguments)
    image = described["messages"][0]["content"][0]["image_url"]
    assert (image["size"], image["mode"], image["mime"]) == ([4, 3], "RGB", "image/png")
    assert "tools" not in described and len(described["tools_sha256"]) == 64
    blue = [{"type": "image_url", "image_url": {"url": _png_url((0, 0, 255))}}]
    other = agent.describe_request({**arguments, "messages": [{**message, "content": blue}]})
    assert agent.comparable(described, png_bytes=False) != agent.comparable(other, png_bytes=False)
    assert "bytes_sha256" not in agent.comparable(described, png_bytes=False)["messages"][0]["content"][0]["image_url"]


SERVER_SCRIPT = """#!/usr/bin/env bash
set -euo pipefail

VENV_DIR="/opt/venv"

export CUDA_VISIBLE_DEVICES=0,1

TP_SIZE=2
PORT=34567
MODEL_PATH="${MODEL_PATH:-models/lookagain-8b}"
SERVED_MODEL_NAME="qwen3vl"
MAX_MODEL_LEN=131072

vllm serve "${MODEL_PATH}" \\
  --port "${PORT}" \\
  --served-model-name "${SERVED_MODEL_NAME}"
"""


def test_server_script_places_only_environment_gpus_and_port(tmp_path: Path) -> None:
    (tmp_path / "scripts").mkdir()
    (tmp_path / upstream.SERVER_SCRIPT).write_text(SERVER_SCRIPT)
    placed = server.script(tmp_path, "/envs/lookagain", ["2", "3"], 34568)
    changed = {a for a, b in zip(SERVER_SCRIPT.split("\n"), placed.split("\n"), strict=True) if a != b}
    assert changed == {'VENV_DIR="/opt/venv"', "export CUDA_VISIBLE_DEVICES=0,1", "PORT=34567"}
    assert 'VENV_DIR="/envs/lookagain"' in placed and "export CUDA_VISIBLE_DEVICES=2,3" in placed
    assert "PORT=34568" in placed
    assert upstream.script_variable(tmp_path / upstream.SERVER_SCRIPT, "SERVED_MODEL_NAME") == "qwen3vl"


def test_prediction_rows_score_with_the_core(dataset: Path) -> None:
    samples = load(dataset, "test")
    records = {
        "actionable": ({"status": "success", "pred_bboxes": [{"bbox_2d": [70.0, 120.0, 90.0, 160.0]}]}, "confirm"),
        "missing": ({"status": "failed", "feedback": "absent"}, "confirm"),
        "blocked": ({"status": "failed", "feedback": "Maximum turns (5) reached without confirm"}, "locate"),
        "disabled": ({"status": "failed", "feedback": "absent"}, "confirm"),
    }
    rows = []
    for sample in samples:
        result, tool = records[sample.state]
        status = "failed" if result["status"] == "failed" else "success"
        args = {"status": status} if tool == "confirm" else {"x1": 50, "y1": 50, "x2": 60, "y2": 60}
        result = {**result, "turns": [{"tool_name": tool, "tool_args": args, "error": None}]}
        record = {"result": result, "calls": [{}], "tokens_in": 10, "tokens_out": 5, "cap": False}
        rows.append(harness.prediction_row(record, sample, decide(result, sample.width, sample.height, last_locate)))
    assert [r["decision"] for r in rows] == ["click", "refuse", "click", "refuse"]
    assert rows[0]["point"] == pytest.approx([153.6, 151.2])
    metrics = scoring.summarize(rows, {s.id: s for s in samples})
    assert metrics["click_accuracy"] == 100.0 and metrics["refusal_blocked"] == 0.0 and metrics["calls"] == 1.0


@pytest.mark.skipif(not os.environ.get("LOOKAGAIN_ROOT"), reason="needs a clone of the LookAgain release")
def test_pinned_upstream_settings() -> None:
    clone = upstream.root()
    upstream.verify(clone)
    settings = upstream.agent_settings(clone)
    assert {k: settings[k] for k in ("model_name", "temperature", "max_tokens", "max_turns", "crop_size")} == {
        "model_name": "qwen3vl",
        "temperature": 0.0,
        "max_tokens": 1024,
        "max_turns": 5,
        "crop_size": 512,
    }
    assert settings["enable_thinking"] and settings["tool_choice"] == "auto"
