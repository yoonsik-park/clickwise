"""External benchmark tables (Sec. 5.3, Supp. D.3 Tab. S12, E.4 Tab. S20).

Click accuracy on ScreenSpot-Pro and ScreenSpot-v2, refusal rate on the Refusal Grounding set of VenusBench-GD and the
Refusal subset of OSWorld-G, their means, and the combined score (mean of the two means); and the ScreenSpot-Pro
refusals split by whether the model's proposed click is on the target.
"""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Iterable, Mapping, Sequence
from typing import Any

from experiments.analysis.groups import mean
from experiments.external.datasets import OSWORLD_G, SCREENSPOT_PRO, SCREENSPOT_V2, VENUSBENCH_GD

from clickwise import scoring
from clickwise.data import Sample
from clickwise.geometry import in_box
from clickwise.readout import INVALID, REFUSE

METHODS = (
    "vanilla-grounding",
    "grounding-with-conditions",
    "ground-then-judge-without-conditions",
    "ground-then-judge",
    "judge-then-ground",
)
SIZES = {SCREENSPOT_PRO: 1581, SCREENSPOT_V2: 1272, VENUSBENCH_GD: 899, OSWORLD_G: 54}
COLUMNS = (
    "click_screenspot_pro",
    "click_screenspot_v2",
    "refused_screenspot_pro",
    "refused_screenspot_v2",
    "refusal_venusbench_gd",
    "refusal_osworld_g",
    "click_mean",
    "refusal_mean",
    "combined",
    "invalid",
)
# Refusals on ScreenSpot-Pro are split by the proposed click of Ground-then-Judge, the call both methods share.
REJECTING_METHODS = ("ground-then-judge", "judge-then-ground")
PROPOSING_METHOD = "ground-then-judge"
POOLED = "pooled"

Prediction = Mapping[str, Any]


def _rate(flags: list[bool]) -> float:
    return 100.0 * sum(flags) / len(flags) if flags else float("nan")


def summarize(predictions: Iterable[Prediction], samples: Mapping[str, Sample]) -> dict[str, Any]:
    """Scores of one model and method on the external benchmarks (rates on a 0-100 scale)."""
    by: dict[str, list[tuple[Prediction, Sample]]] = defaultdict(list)
    for p in predictions:
        sample = samples[p["id"]]
        by[sample.meta["benchmark"]].append((p, sample))

    def click(benchmark: str) -> float:
        return _rate([scoring.target_hit(p, s) for p, s in by[benchmark]])

    def refused(benchmark: str) -> float:
        return _rate([p["decision"] == REFUSE for p, _ in by[benchmark]])

    main = [p for rows in by.values() for p, _ in rows]
    row = {
        "n": len(main),
        "complete": all(len(by[b]) == n for b, n in SIZES.items()),
        "click_screenspot_pro": click(SCREENSPOT_PRO),
        "click_screenspot_v2": click(SCREENSPOT_V2),
        "refused_screenspot_pro": refused(SCREENSPOT_PRO),
        "refused_screenspot_v2": refused(SCREENSPOT_V2),
        "refusal_venusbench_gd": refused(VENUSBENCH_GD),
        "refusal_osworld_g": refused(OSWORLD_G),
    }
    row["click_mean"] = (row["click_screenspot_pro"] + row["click_screenspot_v2"]) / 2
    row["refusal_mean"] = (row["refusal_venusbench_gd"] + row["refusal_osworld_g"]) / 2
    row["combined"] = (row["click_mean"] + row["refusal_mean"]) / 2
    row["invalid"] = _rate([p["decision"] == INVALID for p in main])
    return row


def table(
    predictions: Iterable[Prediction],
    samples: Mapping[str, Sample],
    models: Sequence[str],
    methods: Sequence[str] = METHODS,
) -> list[dict[str, Any]]:
    """One row per model and method present in the predictions, in the given orders."""
    by: dict[tuple[str, str], list[Prediction]] = defaultdict(list)
    for p in predictions:
        if p["id"] in samples:
            by[p["model"], p["method"]].append(p)
    return [
        {"model": model, "method": method, **summarize(by[model, method], samples)}
        for model in models
        for method in methods
        if by[model, method]
    ]


def _rejected_row(model: str, method: str, refused: int, on_target: int) -> dict[str, Any]:
    share = 100.0 * on_target / refused if refused else float("nan")
    return {
        "model": model,
        "method": method,
        "refused": refused,
        "proposed_on_target": on_target,
        "on_target": share,
        "off_target": 100.0 - share,
    }


def rejected_clicks(
    predictions: Iterable[Prediction], samples: Mapping[str, Sample], models: Sequence[str], pooled: Sequence[str] = ()
) -> list[dict[str, Any]]:
    """ScreenSpot-Pro instructions a method refuses, by whether the model's proposed click is on the target.

    Every ScreenSpot-Pro instruction has a valid target. The table says which share of the refused instructions the
    model would have clicked correctly (Supp. D.3, E.4): the proposed click is the `proposed_point` of the model's
    Ground-then-Judge row, the Grounding w/o refusal call.

    Args:
        predictions: Rows of any models and methods; only ScreenSpot-Pro rows of the two judging methods count.
        samples: Samples by id.
        models: Models in table order.
        pooled: Models whose refusals are also counted together, in one more row per method, when all are present.
    """
    rows: dict[tuple[str, str], dict[str, Prediction]] = defaultdict(dict)
    for p in predictions:
        sample = samples.get(p["id"])
        if sample is not None and sample.meta["benchmark"] == SCREENSPOT_PRO and p["method"] in REJECTING_METHODS:
            rows[p["model"], p["method"]][p["id"]] = p
    counts: dict[tuple[str, str], tuple[int, int]] = {}
    for model, method in [(m, me) for m in models for me in REJECTING_METHODS if (m, me) in rows]:
        proposals = rows.get((model, PROPOSING_METHOD), {})
        refused = [i for i, p in rows[model, method].items() if p["decision"] == REFUSE]
        if all(i in proposals for i in refused):
            hits = [in_box(proposals[i].get("proposed_point"), samples[i].target_box) for i in refused]
            counts[model, method] = (len(refused), sum(hits))
    table = [_rejected_row(model, method, *count) for (model, method), count in counts.items()]
    for method in REJECTING_METHODS:
        if pooled and all((m, method) in counts for m in pooled):
            totals = [sum(counts[m, method][k] for m in pooled) for k in (0, 1)]
            table.append(_rejected_row(POOLED, method, *totals))
    return table


def group_means(rows: Sequence[Mapping[str, Any]], models: Sequence[str]) -> list[dict[str, Any]]:
    """Unweighted mean over the given models, one row per method that all of them have."""
    out = []
    for method in dict.fromkeys(r["method"] for r in rows):
        own = [r for r in rows if r["method"] == method and r["model"] in models]
        if len(own) == len(models):
            out.append({"method": method, **{c: mean([r[c] for r in own]) for c in COLUMNS}})
    return out
