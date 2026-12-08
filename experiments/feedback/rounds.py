"""Feedback rounds (Sec. 4.2, Supp. D.1, E.2): tell the model its click had no effect and ask again.

Round 1 states one failed click: for Blocked and Disabled a fixed point inside the target box (the target was clicked,
nothing happened), for near-miss feedback on Actionable a reviewed point just outside it. A sample goes to round k + 1
only if round k clicked the target again; that click joins the failed clicks. The target box is gold: it selects the
failed click and ends the rounds.
"""

from __future__ import annotations

import json
from collections.abc import Iterator, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path

import yaml

from clickwise import scoring
from clickwise.data import Sample
from clickwise.engines import Engine
from clickwise.geometry import Point
from clickwise.methods import Decision, Method
from clickwise.models.base import Model
from clickwise.runner import CallStore, decide_all

from .history import Failures, FeedbackHooks

HERE = Path(__file__).parent
FAILED_CLICKS = HERE / "data" / "failed_clicks.jsonl"


@dataclass(frozen=True)
class Setting:
    """One feedback setting (configs/*.yaml)."""

    name: str
    first_click: str  # "failed_click" (inside the target) or "near_miss" (next to it)
    states: tuple[str, ...]
    rounds: int
    marker: bool
    methods: tuple[str, ...]


def load_setting(name_or_path: str) -> Setting:
    """A feedback setting: a name in configs/ or a YAML file."""
    path = Path(name_or_path)
    if not path.is_file():
        path = HERE / "configs" / f"{name_or_path}.yaml"
    raw = yaml.safe_load(path.read_text())
    return Setting(**{**raw, "states": tuple(raw["states"]), "methods": tuple(raw["methods"])})


def first_clicks(setting: Setting, samples: Sequence[Sample], path: Path = FAILED_CLICKS) -> dict[str, Point]:
    """Round-1 failed click of every sample in the setting's cohort."""
    cohort = [s for s in samples if s.state in setting.states]
    if setting.first_click == "near_miss":
        return {s.id: tuple(s.meta["near_miss_point"]) for s in cohort if s.meta.get("near_miss_point")}
    points = {row["id"]: tuple(row["point"]) for row in map(json.loads, path.read_text().splitlines())}
    return {s.id: points[s.id] for s in cohort if s.id in points}


def feedback_rounds(
    model: Model,
    method: Method,
    samples: Sequence[Sample],
    first: Mapping[str, Point],
    engine: Engine,
    store: CallStore,
    *,
    rounds: int,
    marker: bool = False,
    marker_folder: Path | None = None,
    batch_size: int = 64,
) -> Iterator[tuple[int, Sample, Decision, Failures]]:
    """Run the rounds of one method; yields (round, sample, decision, failed clicks shown)."""
    failures = {s.id: Failures((first[s.id],), marker) for s in samples if s.id in first}
    for number in range(1, rounds + 1):
        cohort = [s for s in samples if s.id in failures]
        hooks = FeedbackHooks(failures, marker_folder)
        following = {}
        for start in range(0, len(cohort), batch_size):
            batch = cohort[start : start + batch_size]
            for sample, _, decision in decide_all(model, [method], batch, engine, store, **hooks.options()):
                yield number, sample, decision, failures[sample.id]
                if scoring.target_hit({"decision": decision.kind, "point": decision.point}, sample):
                    assert decision.point is not None
                    following[sample.id] = Failures((*failures[sample.id].points, decision.point), marker)
        failures = following
