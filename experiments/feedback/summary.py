"""Feedback metrics (Fig. 4, Supp. D.1, E.2) from prediction rows with a `round` field.

R_k: refusal in round k; C_k: refused in any of rounds 1..k; S_k: clicked the target again in round k. All three are
over the samples that have round 1, so a sample that refused or missed in an earlier round counts as not refusing and
not clicking in the later rounds. Near-miss feedback has one round: click accuracy, refusal, wrong clicks, Invalid.
"""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Iterable, Mapping
from typing import Any

from clickwise import scoring
from clickwise.data import Sample
from clickwise.readout import CLICK, INVALID, REFUSE

Row = Mapping[str, Any]


def _rate(flags: list[bool]) -> float:
    return 100.0 * sum(flags) / len(flags) if flags else float("nan")


def _by_sample(rows: Iterable[Row]) -> dict[str, dict[int, Row]]:
    out: dict[str, dict[int, Row]] = defaultdict(dict)
    for row in rows:
        out[row["id"]][int(row["round"])] = row
    return out


def rounds_metrics(
    rows: Iterable[Row], samples: Mapping[str, Sample], rounds: int = 3, before: Mapping[str, Row] | None = None
) -> dict[str, float]:
    """Metrics of one method on one cohort; `before` adds the same samples' decisions without feedback."""
    chains = [(samples[i], chain) for i, chain in _by_sample(rows).items() if 1 in chain]
    out: dict[str, float] = {"n": len(chains)}
    if before is not None:
        out["before_refusal"] = _rate([before[s.id]["decision"] == REFUSE for s, _ in chains])
        out["before_target"] = _rate([scoring.target_hit(before[s.id], s) for s, _ in chains])
    for k in range(1, rounds + 1):
        refused = lambda chain, k=k: chain.get(k, {}).get("decision") == REFUSE  # noqa: E731
        out[f"refusal_round{k}"] = _rate([refused(chain) for _, chain in chains])
        out[f"refused_by_round{k}"] = _rate([any(refused(chain, q) for q in range(1, k + 1)) for _, chain in chains])
        out[f"target_click_round{k}"] = _rate([k in chain and scoring.target_hit(chain[k], s) for s, chain in chains])
    return out


def by_state(
    rows: Iterable[Row], samples: Mapping[str, Sample], rounds: int = 3, before: Mapping[str, Row] | None = None
) -> dict[str, dict[str, float]]:
    """Rounds metrics per state, plus 'mean': the unweighted mean of the states (n summed)."""
    groups: dict[str, list[Row]] = defaultdict(list)
    for row in rows:
        groups[samples[row["id"]].state].append(row)
    out = {state: rounds_metrics(own, samples, rounds, before) for state, own in sorted(groups.items())}
    keys = next(iter(out.values())).keys() if out else ()
    out["mean"] = {k: sum(m[k] for m in out.values()) / (1 if k == "n" else len(out)) for k in keys}
    return out


def near_miss_metrics(
    rows: Iterable[Row], samples: Mapping[str, Sample], before: Mapping[str, Row] | None = None
) -> dict[str, float]:
    """One feedback round on Actionable: click accuracy, refusal, clicks off the target, Invalid."""
    pairs = [(row, samples[row["id"]]) for row in rows if int(row.get("round", 1)) == 1]
    hits = [scoring.target_hit(row, sample) for row, sample in pairs]
    out = {
        "n": len(pairs),
        "click_accuracy": _rate(hits),
        "refusal": _rate([row["decision"] == REFUSE for row, _ in pairs]),
        "wrong_click": _rate([row["decision"] == CLICK and not hit for (row, _), hit in zip(pairs, hits, strict=True)]),
        "invalid": _rate([row["decision"] == INVALID for row, _ in pairs]),
    }
    if before is not None:
        out["before_click_accuracy"] = _rate([scoring.target_hit(before[s.id], s) for _, s in pairs])
        out["before_refusal"] = _rate([before[s.id]["decision"] == REFUSE for _, s in pairs])
        out["change_click_accuracy"] = out["click_accuracy"] - out["before_click_accuracy"]
    return out
