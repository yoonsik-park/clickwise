"""Where Ground-then-Judge and Judge-then-Ground refuse on Actionable samples (Supp. E.4, Tab. S21).

The Actionable test samples are split by whether the model's own Grounding w/o refusal click is correct:
  correct_refused  refusal rate where the own click is correct (correct clicks rejected; lower is better)
  wrong_refused    refusal rate where the own click is wrong (a refusal here removes a wrong click)
  precision        share of the clicks a method lets through that hit the target
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any

from clickwise import scoring
from clickwise.data import Sample
from clickwise.readout import CLICK, REFUSE

OWN_CLICK = "grounding-without-refusal"
METHODS = ("vanilla-grounding", "ground-then-judge", "judge-then-ground")
Rows = Mapping[str, Mapping[str, Any]]


def _rate(flags: list[bool]) -> float:
    return 100 * sum(flags) / len(flags) if flags else float("nan")


def refusals_on_actionable(own: Rows, rows: Rows, actionable: Sequence[Sample]) -> dict[str, float]:
    """Rates in % of one method of one model over the Actionable samples."""
    own_hit = {s.id: scoring.target_hit(own[s.id], s) for s in actionable}
    hit = {s.id: scoring.target_hit(rows[s.id], s) for s in actionable}
    refused = {s.id: rows[s.id]["decision"] == REFUSE for s in actionable}
    correct = [s.id for s in actionable if own_hit[s.id]]
    wrong = [s.id for s in actionable if not own_hit[s.id]]
    clicked = [s.id for s in actionable if rows[s.id]["decision"] == CLICK]
    return {
        "own_click_correct": 100 * len(correct) / len(actionable),
        "click": _rate(list(hit.values())),
        "refused": _rate(list(refused.values())),
        "correct_refused": _rate([refused[i] for i in correct]),
        "wrong_refused": _rate([refused[i] for i in wrong]),
        "precision": _rate([hit[i] for i in clicked]),
        "refusals_on_wrong_clicks": 100 * sum(refused[i] for i in wrong) / max(1, sum(refused.values())),
    }
