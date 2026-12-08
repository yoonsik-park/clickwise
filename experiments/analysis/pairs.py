"""Paired accuracy on the same screenshot (Supp. E.3, Tab. S19).

A pair is a non-actionable sample N and an Actionable sample A on one screenshot. Per pair: click (A is hit), refusal
(N is refused), pair (both), a_refused (A is refused), both_refused. Pairs:
  test Missing      each Missing sample and the Actionable instruction it was rewritten from (868)
  calibration       75 Missing pairs as above, and 75 Blocked / 75 Disabled samples with their same-screen counterpart
  test Blocked / Disabled   all N x A cross pairs on screenshots that carry both; the primary rule (screen) averages
                    the pairs of a screenshot first, so each screenshot has one vote
"""

from __future__ import annotations

import random
import statistics
from collections import defaultdict
from collections.abc import Mapping, Sequence
from typing import Any

from clickwise import scoring
from clickwise.data import ACTIONABLE, MISSING, Sample
from clickwise.readout import REFUSE

KEYS = ("click", "refusal", "pair", "a_refused", "both_refused")
RULES = ("screen", "cross", "near", "far")
Rows = Mapping[str, Mapping[str, Any]]  # sample id -> prediction
Pair = tuple[str, str]  # (non-actionable id, Actionable id)


def outcome(rows: Rows, samples: Mapping[str, Sample], pair: Pair) -> dict[str, bool]:
    """The five pair outcomes of one model and method."""
    n, a = pair
    hit = scoring.target_hit(rows[a], samples[a])
    refused, a_refused = rows[n]["decision"] == REFUSE, rows[a]["decision"] == REFUSE
    return dict(
        click=hit, refusal=refused, pair=hit and refused, a_refused=a_refused, both_refused=a_refused and refused
    )


def rates(rows: Rows, samples: Mapping[str, Sample], pairs: Sequence[Pair], weights: Sequence[float] | None = None):
    """Weighted pair rates in % (equal weights by default)."""
    weights = weights or [1.0] * len(pairs)
    total: dict[str, float] = defaultdict(float)
    for w, pair in zip(weights, pairs, strict=True):
        for key, value in outcome(rows, samples, pair).items():
            total[key] += w * value
    return {key: 100 * total[key] / sum(weights) for key in KEYS}


# ---- test Missing pairs ------------------------------------------------------------------------------------------
def missing_pairs(samples: Mapping[str, Sample]) -> list[Pair]:
    """Each Missing sample with its paired Actionable sample, sorted by id."""
    return sorted((s.id, s.meta["pair_id"]) for s in samples.values() if s.state == MISSING and s.meta.get("pair_id"))


def missing_pair_rates(rows: Rows, samples: Mapping[str, Sample], pairs: Sequence[Pair]) -> dict[str, float]:
    """pair (Missing refused and Actionable hit), both refused, neither refused, and the two marginals, in %."""
    count: dict[str, int] = defaultdict(int)
    for n, a in pairs:
        refused, a_refused = rows[n]["decision"] == REFUSE, rows[a]["decision"] == REFUSE
        hit = scoring.target_hit(rows[a], samples[a])
        count["pair"] += refused and hit
        count["both_refused"] += refused and a_refused
        count["neither_refused"] += not refused and not a_refused
        count["refusal"] += refused
        count["click"] += hit
    keys = ("pair", "both_refused", "neither_refused", "refusal", "click")
    return {key: 100 * count[key] / len(pairs) for key in keys}


def pair_difference_interval(
    first: Sequence[Rows], second: Sequence[Rows], samples: Mapping[str, Sample], pairs: Sequence[Pair]
) -> tuple[float, float, float]:
    """Mean over models of (second minus first) in pair rate, with a 95% bootstrap interval over pairs (10,000 draws).

    `first` and `second` hold one Rows per model, in the same model order.
    """

    def ok(rows: Rows, pair: Pair) -> int:
        return int(outcome(rows, samples, pair)["pair"])

    diff = [sum(ok(b, p) - ok(a, p) for a, b in zip(first, second, strict=True)) / len(first) for p in pairs]
    rng = random.Random(0)
    draws = sorted(100 * statistics.mean(rng.choices(diff, k=len(diff))) for _ in range(10000))
    return 100 * statistics.mean(diff), draws[250], draws[9750]


# ---- calibration pairs -------------------------------------------------------------------------------------------
def calibration_pairs(samples: Mapping[str, Sample]) -> dict[str, list[Pair]]:
    """Pairs by non-actionable state: same-screen counterparts (by their id) and Missing pairs (by Missing id)."""
    out: dict[str, list[Pair]] = defaultdict(list)
    for twin in sorted((s for s in samples.values() if s.meta.get("twin_of")), key=lambda s: s.id):
        n = twin.meta["twin_of"]
        out[samples[n].state].append((n, twin.id))
    for s in sorted(samples.values(), key=lambda s: s.id):
        if s.state == MISSING and s.meta.get("pair_id"):
            out[MISSING].append((s.id, s.meta["pair_id"]))
    return dict(out)


def calibration_intervals(
    models: Sequence[Rows], samples: Mapping[str, Sample], pairs: Sequence[Pair]
) -> dict[str, tuple[float, float]]:
    """95% intervals (2,000 draws over the pairs) of the model-mean pair rate and of refusal minus a_refused."""
    per_pair = [
        {k: 100 * statistics.mean(outcome(rows, samples, p)[k] for rows in models) for k in KEYS} for p in pairs
    ]
    rng = random.Random(20261122)
    draws: dict[str, list[float]] = defaultdict(list)
    for _ in range(2000):
        pick = [rng.choice(per_pair) for _ in per_pair]
        draws["pair"].append(statistics.mean(v["pair"] for v in pick))
        draws["refusal_minus_a_refused"].append(statistics.mean(v["refusal"] - v["a_refused"] for v in pick))
    return {key: _interval(v) for key, v in draws.items()}


def _interval(draws: list[float]) -> tuple[float, float]:
    ordered = sorted(draws)
    return ordered[int(0.025 * len(ordered))], ordered[int(0.975 * len(ordered)) - 1]


# ---- test Blocked / Disabled pairs on one screenshot ---------------------------------------------------------------
def screen_pairs(samples: Mapping[str, Sample], state: str) -> dict[str, list[Pair]]:
    """{image sha256: all (N, A) cross pairs} of test screenshots with both a `state` and an Actionable sample."""
    by_screen: dict[str, list[Sample]] = defaultdict(list)
    for s in samples.values():
        by_screen[s.image_sha256 or str(s.image)].append(s)
    out = {}
    for sha, group in sorted(by_screen.items()):
        ns = sorted(s.id for s in group if s.state == state)
        actionable = sorted(s.id for s in group if s.state == ACTIONABLE)
        if ns and actionable:
            out[sha] = [(n, a) for n in ns for a in actionable]
    return out


def _distance(samples: Mapping[str, Sample], pair: Pair) -> float:
    (x1, y1), (x2, y2) = (_center(samples[i].target_box) for i in pair)
    return ((x1 - x2) ** 2 + (y1 - y2) ** 2) ** 0.5


def _center(box) -> tuple[float, float]:
    return ((box[0] + box[2]) / 2, (box[1] + box[3]) / 2)


def select(screens: Mapping[str, list[Pair]], rule: str, samples: Mapping[str, Sample]):
    """(weights, pairs) of a pairing rule: screen, cross, near or far (the closest or farthest pair per screenshot)."""
    weights, pairs = [], []
    for group in screens.values():
        if rule in ("screen", "cross"):
            chosen = group
        else:
            pick = min if rule == "near" else max
            chosen = [pick(group, key=lambda p: _distance(samples, p))]
        weights += [1 / len(group) if rule == "screen" else 1.0] * len(chosen)
        pairs += chosen
    return weights, pairs


def screen_intervals(
    first: Sequence[Rows], second: Sequence[Rows], samples: Mapping[str, Sample], screens: Mapping[str, list[Pair]]
) -> dict[str, tuple[float, float]]:
    """Bootstrap over screenshots (2,000 draws) of the model-mean screen-rule rates of two methods and their contrasts.

    Keys: `first:<rate>`, `second:<rate>`, `second_minus_first_pair`, `second_refusal_minus_a_refused`.
    """
    shas = sorted(screens)
    per_screen = {}
    for name, models in (("first", first), ("second", second)):
        for sha in shas:
            per_screen[name, sha] = {
                k: statistics.mean(
                    statistics.mean(outcome(rows, samples, p)[k] for p in screens[sha]) for rows in models
                )
                for k in KEYS
            }
    rng = random.Random(20261122)
    draws: dict[str, list[float]] = defaultdict(list)
    for _ in range(2000):
        pick = [rng.choice(shas) for _ in shas]
        for name in ("first", "second"):
            for k in KEYS:
                draws[f"{name}:{k}"].append(100 * statistics.mean(per_screen[name, s][k] for s in pick))
        draws["second_minus_first_pair"].append(draws["second:pair"][-1] - draws["first:pair"][-1])
        draws["second_refusal_minus_a_refused"].append(draws["second:refusal"][-1] - draws["second:a_refused"][-1])
    return {key: _interval(v) for key, v in draws.items()}
