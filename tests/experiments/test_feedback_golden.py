"""Feedback and ablation prompts against stored calls of the paper's runs (golden fixtures, no model)."""

from __future__ import annotations

import gzip
import hashlib
import json
from pathlib import Path

import experiments.ablations  # noqa: F401  (registers the ablation methods)
import pytest
from experiments.feedback import Failures, FeedbackHooks

from clickwise.data import Sample
from clickwise.engines.base import Response
from clickwise.methods import Pending, Session, get_method
from clickwise.models import get_model

GOLDEN = json.loads(gzip.decompress((Path(__file__).parents[1] / "fixtures/feedback/golden.json.gz").read_bytes()))


def _sample(entry: dict) -> Sample:
    meta = {}
    if "screen" in entry:
        meta = dict(screen=tuple(entry["screen"]), bar_box=tuple(entry["bar_box"]))
    return Sample(
        entry["id"],
        entry["instruction"],
        Path("screen.png"),
        entry["width"],
        entry["height"],
        entry["state"],
        meta=meta,
    )


@pytest.mark.parametrize(
    "entry", GOLDEN, ids=[f"{e['model']}-{e['setting']}{e['round']}-{e['method']}-{e['id']}" for e in GOLDEN]
)
def test_stored_calls_and_decision(entry: dict) -> None:
    model, method, sample = get_model(entry["model"]), get_method(entry["method"]), _sample(entry)
    options = {}
    if "failed_clicks" in entry:
        failures = Failures(tuple(tuple(p) for p in entry["failed_clicks"]), entry["marker"])
        options = dict(slots=FeedbackHooks({sample.id: failures}).slots)
    stored, responses = list(entry["calls"]), {}
    for _ in range(len(stored) + 1):
        try:
            decision = method(Session(model, sample, responses, **options))
            break
        except Pending as pending:
            request, call = pending.request, stored.pop(0)
            assert request.stage == call["stage"]
            assert request.turns[-1].text == call["user"]
            assert request.prefill == call["prefill"]
            if "system_sha256" in call:
                assert hashlib.sha256((request.system or "").encode()).hexdigest() == call["system_sha256"]
            else:
                assert (request.system or None) == call["system"]
            responses[request.key(model.name)] = Response(call["output"], label=call["label"], margin=call["margin"])
    else:
        pytest.fail("the method asked for more calls than were stored")
    assert not stored
    expected = entry["decision"]
    assert decision.kind == expected["decision"]
    assert (list(decision.point) if decision.point else None) == expected["point"]
    assert (list(decision.proposed) if decision.proposed else None) == expected["proposed_point"]
    assert decision.judge == expected["judge"]
