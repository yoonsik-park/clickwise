"""Recovery metrics (Fig. 7, Supp. D.4): cause confusion, recovery funnel, loss decomposition, cause accuracy.

Recovery targets are gold labels: the dismiss buttons (`close_boxes`) of a Blocked sample and the enabler boxes of a
recoverable Disabled sample. A recovery counts when the final click of the pipeline lies inside one of them.
"""

from __future__ import annotations

from collections import Counter
from collections.abc import Iterable, Mapping
from typing import Any

from clickwise.data import ACTIONABLE, BLOCKED, DISABLED, MISSING, Sample
from clickwise.geometry import in_box
from clickwise.readout import CLICK, REFUSE
from clickwise.scoring import target_hit

from .prompts import ABSENT, CAUSES, WRONG
from .prompts import BLOCKED as CAUSE_BLOCKED
from .prompts import DISABLED as CAUSE_DISABLED

RECOVERABLE = "recoverable"  # Disabled samples with an annotated enabler (the recoverable set)
GROUPS = (ACTIONABLE, MISSING, BLOCKED, DISABLED, RECOVERABLE)
PIPELINES = ("base", "recovery", "recovery-close-only")
TRUE_CAUSE = {MISSING: ABSENT, BLOCKED: CAUSE_BLOCKED, DISABLED: CAUSE_DISABLED, RECOVERABLE: CAUSE_DISABLED}
Row = Mapping[str, Any]


def group(sample: Sample) -> str:
    """State of a sample, with the recoverable Disabled samples on their own."""
    return RECOVERABLE if sample.state == DISABLED and sample.meta.get("recoverable") else sample.state


def recovery_boxes(sample: Sample) -> list:
    """Boxes a recovery click must hit: dismiss buttons (Blocked) or enabler boxes (recoverable Disabled)."""
    key = "close_boxes" if sample.state == BLOCKED else "enabler_boxes"
    return list(sample.meta.get(key) or [])


def recovery_hit(row: Row | None, sample: Sample) -> bool:
    """True if the row is a click inside a recovery box of the sample."""
    if row is None or row["decision"] != CLICK:
        return False
    return any(in_box(row["point"], box) for box in recovery_boxes(sample))


def _complete(rows: Iterable[Row], samples: Mapping[str, Sample], methods: list[str]) -> dict[str, dict[str, Row]]:
    """Rows by method and id, restricted to the samples that have a row of every method."""
    by: dict[str, dict[str, Row]] = {m: {} for m in methods}
    for row in rows:
        if row["method"] in by:
            by[row["method"]][row["id"]] = row
    ids = sorted(set.intersection(*(set(v) for v in by.values())) & set(samples))
    return {m: {i: by[m][i] for i in ids} for m in methods}


def confusion(rows: Mapping[str, Row], samples: Mapping[str, Sample]) -> dict[str, dict[str, int]]:
    """Per state group: samples, base refusals, and the cause named after each refusal."""
    out = {g: Counter({"n": 0, "refused": 0}) for g in GROUPS}
    for i, row in rows.items():
        cell = out[group(samples[i])]
        cell["n"] += 1
        if row["base_refused"]:
            cell["refused"] += 1
            cell[row["cause"]] += 1
    return {g: dict(c) for g, c in out.items()}


def _final(row: Row, pipeline: str) -> Row | None:
    """The decision a pipeline ends with; None when the base refusal stays."""
    if not row["base_refused"]:
        return row
    acted = row["cause"] == CAUSE_BLOCKED or (row["cause"] == CAUSE_DISABLED and pipeline == "recovery")
    return row if pipeline != "base" and acted else None


def _rate(count: Counter, n: Counter, g: str) -> float:
    return 100.0 * count[g] / n[g] if n[g] else float("nan")


def funnel(
    rows: Mapping[str, Row], close: Mapping[str, Row], enabler: Mapping[str, Row], samples: Mapping[str, Sample]
) -> dict[str, dict[str, Any]]:
    """Recovery funnel of one base for the three pipelines (base, recovery, recovery with the dismiss call only)."""
    n = Counter(group(samples[i]) for i in rows)
    refused = Counter(group(samples[i]) for i, r in rows.items() if r["base_refused"])
    close_only = sum(recovery_hit(close[i], samples[i]) for i in rows if group(samples[i]) == BLOCKED)
    enabler_only = sum(recovery_hit(enabler[i], samples[i]) for i in rows if group(samples[i]) == RECOVERABLE)
    out = {}
    for pipeline in PIPELINES:
        good, target_reclicks, harmful = Counter(), 0, 0
        for i, row in rows.items():
            sample, final = samples[i], _final(row, pipeline)
            g = group(sample)
            if final is not None and row["base_refused"]:
                # an action call answered: count clicks on the target and clicks where no click is right
                if final["decision"] == CLICK and g != ACTIONABLE and in_box(final["point"], sample.target_box):
                    target_reclicks += 1
                if final["decision"] == CLICK and g in (MISSING, ACTIONABLE, DISABLED):
                    harmful += 1
            if g in (BLOCKED, RECOVERABLE):
                good[g] += recovery_hit(final, sample)
            elif g == ACTIONABLE:
                good[g] += not row["base_refused"] and target_hit(row, sample)
            else:
                good[g] += final is None or final["decision"] == REFUSE
        out[pipeline] = dict(
            n=len(rows),
            close_hit=_rate(good, n, BLOCKED),
            enabler_hit=good[RECOVERABLE],
            enabler_refused=refused[RECOVERABLE],
            enabler_n=n[RECOVERABLE],
            disabled_refusal=_rate(good, n, DISABLED),
            missing_refusal=_rate(good, n, MISSING),
            actionable_hit=_rate(good, n, ACTIONABLE),
            target_reclicks=target_reclicks,
            harmful_clicks=harmful,
            refused_blocked=_rate(refused, n, BLOCKED),
            refused_recoverable=_rate(refused, n, RECOVERABLE),
            close_only=close_only,
            enabler_only=enabler_only,
            n_blocked=n[BLOCKED],
        )
    return out


def decomposition(
    rows: Mapping[str, Row], close: Mapping[str, Row], enabler: Mapping[str, Row], samples: Mapping[str, Sample]
) -> dict[str, dict[str, int]]:
    """Where recoveries are won and lost (Fig. 7, Tab. S13).

    For Blocked and recoverable Disabled: `recovered` (refused, right cause, recovery click), `right_not_rec`,
    `wrong` / `wrong_hit` (refused with another cause), `first_turn_hit` / `not_refused` (no refusal), and
    against the action-only call that would recover the sample (`given_hit`): `lost_wrong_cause` and
    `lost_not_refused`. For Missing: whether the refusal is kept, and with the right cause.
    """
    out: dict[str, Counter] = {g: Counter() for g in (BLOCKED, RECOVERABLE, MISSING)}
    for i, row in rows.items():
        sample = samples[i]
        g = group(sample)
        if g not in out:
            continue
        c, refused = out[g], bool(row["base_refused"])
        right = refused and row["cause"] == TRUE_CAUSE[g]
        final = _final(row, "recovery")
        c["n"] += 1
        if g == MISSING:
            kept = final is None or final["decision"] == REFUSE
            if kept:
                c["kept_right" if right else "kept_other"] += 1
            else:
                c["not_kept_refused" if refused else "not_refused"] += 1
            continue
        hit = recovery_hit(final, sample)
        if not refused:
            c["first_turn_hit" if hit else "not_refused"] += 1
        elif right:
            c["recovered" if hit else "right_not_rec"] += 1
        else:
            c["wrong_hit" if hit else "wrong"] += 1
        if recovery_hit((close if g == BLOCKED else enabler)[i], sample):
            c["given_hit"] += 1
            c["lost_not_refused"] += not refused
            c["lost_wrong_cause"] += refused and not right
    return {g: dict(c) for g, c in out.items()}


def cause_accuracy(cells: Mapping[str, Mapping[str, int]]) -> dict[str, dict[str, Any]]:
    """Share of refusals whose named cause matches the state; Disabled pools the recoverable samples."""
    splits = {MISSING: [MISSING], BLOCKED: [BLOCKED], DISABLED: [DISABLED, RECOVERABLE]}
    splits |= {"disabled_not_recoverable": [DISABLED], RECOVERABLE: [RECOVERABLE], ACTIONABLE: [ACTIONABLE]}
    out = {}
    for split, members in splits.items():
        cell = Counter()
        for member in members:
            cell.update(cells[member])
        refused = cell["refused"]
        entry: dict[str, Any] = dict(n=cell["n"], refused=refused, answers={c: cell[c] for c in CAUSES})
        truth = TRUE_CAUSE.get(members[0])
        if truth is not None:
            correct = cell[truth]
            entry |= dict(
                correct=correct,
                accuracy=100.0 * correct / refused if refused else None,
                wrong_location=100.0 * cell[WRONG] / refused if refused else None,
            )
        out[split] = entry
    return out


def summarize(rows: Iterable[Row], samples: Mapping[str, Sample]) -> dict[str, Any]:
    """All recovery metrics of one model: per base, confusion, funnel, decomposition and cause accuracy."""
    rows = list(rows)
    bases = [m for m in {r["method"] for r in rows} if m.startswith("recovery-after-")]
    out: dict[str, Any] = {}
    for method in sorted(bases):
        by = _complete(rows, samples, [method, "dismiss", "enable"])
        if not by[method]:
            continue
        cells = confusion(by[method], samples)
        out[method] = dict(
            confusion=cells,
            funnel=funnel(by[method], by["dismiss"], by["enable"], samples),
            decomposition=decomposition(by[method], by["dismiss"], by["enable"], samples),
            cause_accuracy=cause_accuracy(cells),
        )
    return out
