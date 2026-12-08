"""Scoring-only analyses of the main-setting predictions (Supp. D.2, D.5, E.3, E.4).

    python -m experiments.analysis --data data/ClickWise --out results/analysis \
        --predictions runs/main/*/predictions.jsonl runs/main/*/calibration/predictions.jsonl

Writes pairs_*.csv and pairs_intervals.json (E.3), platform.json and collector.json (D.5), cost.csv (D.2), and
actionable_refusals.csv (E.4).
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

from experiments.analysis import actionable, breakdown, cost, groups, pairs, predictions

from clickwise import scoring
from clickwise.data import ACTIONABLE, BLOCKED, DISABLED, Sample, load

PAIR_METHODS = ("vanilla-grounding", "ground-then-judge", "judge-then-ground")
BREAKDOWN_METHODS = ("vanilla-grounding", "ground-then-judge")
Cells = dict[tuple[str, str], dict[str, dict[str, Any]]]


def _write_csv(path: Path, rows: Sequence[Mapping[str, Any]]) -> None:
    if not rows:
        return
    with path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def _write_json(path: Path, value: Any) -> None:
    path.write_text(json.dumps(scoring.finite(value), indent=1, allow_nan=False))


def _models(cells: Cells) -> list[str]:
    present = list(dict.fromkeys(m for m, _ in cells))
    known = (*groups.MAIN, groups.GLM)
    return [m for m in known if m in present] + [m for m in present if m not in known]


def _complete(cells: Cells, ids: set[str]) -> Cells:
    return {key: rows for key, rows in cells.items() if ids <= rows.keys()}


def _ten(cells: Cells, method: str) -> list[dict[str, dict[str, Any]]] | None:
    """Predictions of the ten 7–9B models in a fixed order, or None when one is missing."""
    if not all((m, method) in cells for m in groups.TEN):
        return None
    return [cells[m, method] for m in groups.TEN]


def pair_tables(test: Mapping[str, Sample], calibration: Mapping[str, Sample], cells: Cells, out: Path) -> None:
    """E.3: test Missing pairs, calibration pairs, test Blocked / Disabled screen pairs, and their intervals."""
    models, intervals = _models(cells), {}
    missing = pairs.missing_pairs(test)
    full = _complete(cells, set(test))
    rows = [
        {"model": m, "method": me, "n_pairs": len(missing), **pairs.missing_pair_rates(full[m, me], test, missing)}
        for m in models
        for me in dict.fromkeys(k for _, k in full)
        if (m, me) in full
    ]
    _write_csv(out / "pairs_test_missing.csv", rows)
    ground_judge, judge_ground = _ten(full, "ground-then-judge"), _ten(full, "judge-then-ground")
    if ground_judge and judge_ground:
        key = "test_missing|judge-then-ground minus ground-then-judge"
        intervals[key] = pairs.pair_difference_interval(ground_judge, judge_ground, test, missing)

    rows = []
    cal = _complete(cells, set(calibration))
    for state, ps in pairs.calibration_pairs(calibration).items():
        for me in PAIR_METHODS:
            for m in models:
                if (m, me) in cal:
                    rows.append(
                        {
                            "state": state,
                            "model": m,
                            "method": me,
                            "n_pairs": len(ps),
                            **pairs.rates(cal[m, me], calibration, ps),
                        }
                    )
            ten = _ten(cal, me)
            if ten:
                intervals[f"calibration|{state}|{me}"] = pairs.calibration_intervals(ten, calibration, ps)
    _write_csv(out / "pairs_calibration.csv", rows)

    rows = []
    for state in (DISABLED, BLOCKED):
        screens = pairs.screen_pairs(test, state)
        for rule in pairs.RULES:
            weights, chosen = pairs.select(screens, rule, test)
            votes = len(screens) if rule == "screen" else len(chosen)
            for me in PAIR_METHODS:
                rows += [
                    {
                        "state": state,
                        "rule": rule,
                        "model": m,
                        "method": me,
                        "n_votes": votes,
                        **pairs.rates(full[m, me], test, chosen, weights),
                    }
                    for m in models
                    if (m, me) in full
                ]
        vanilla, ground_judge = _ten(full, PAIR_METHODS[0]), _ten(full, PAIR_METHODS[1])
        if vanilla and ground_judge:
            intervals[f"test_screen|{state}"] = pairs.screen_intervals(vanilla, ground_judge, test, screens)
    _write_csv(out / "pairs_test_screen.csv", rows)
    _write_json(out / "pairs_intervals.json", intervals)


def analyses(data: str | None, rows: list[dict[str, Any]], out: Path) -> None:
    """Write every analysis of the prediction rows to `out`."""
    test = {s.id: s for s in load(data, "test")}
    calibration = {s.id: s for s in load(data, "calibration")}
    cells: Cells = predictions.by_model_method(rows)
    out.mkdir(parents=True, exist_ok=True)
    pair_tables(test, calibration, cells, out)

    test_cells = _complete(cells, set(test))
    models = [m for m in _models(test_cells) if all((m, me) in test_cells for me in BREAKDOWN_METHODS)]
    full = {(m, me): test_cells[m, me] for m in models for me in BREAKDOWN_METHODS}
    data_ = breakdown.Breakdown(list(test.values()), full)
    _write_json(out / "platform.json", breakdown.platform_table(data_, models, BREAKDOWN_METHODS))
    _write_json(out / "collector.json", breakdown.collector_table(data_, models, BREAKDOWN_METHODS))

    _write_csv(
        out / "cost.csv",
        [
            {"model": m, "method": me, **cost.cost([r[i] for i in test])}
            for (m, me), r in test_cells.items()
            if me in cost.METHODS
        ],
    )
    actionable_samples = [s for s in test.values() if s.state == ACTIONABLE]
    _write_csv(
        out / "actionable_refusals.csv",
        [
            {
                "model": m,
                "method": me,
                **actionable.refusals_on_actionable(
                    test_cells[m, actionable.OWN_CLICK], test_cells[m, me], actionable_samples
                ),
            }
            for m in _models(test_cells)
            for me in actionable.METHODS
            if (m, me) in test_cells and (m, actionable.OWN_CLICK) in test_cells
        ],
    )
    print(f"wrote the analyses of {len(cells)} model x method cells to {out}")


def main(argv: Sequence[str] | None = None) -> int:
    """Command line of the analyses; returns the exit status."""
    parser = argparse.ArgumentParser(prog="python -m experiments.analysis", description=__doc__.splitlines()[0])
    parser.add_argument("--data", help="ClickWise folder (default: $CLICKWISE_DATA or data/ClickWise)")
    parser.add_argument(
        "--predictions",
        nargs="+",
        required=True,
        help="predictions.jsonl files of the main setting, test and calibration",
    )
    parser.add_argument("--out", required=True, help="output folder")
    args = parser.parse_args(argv)
    analyses(args.data, predictions.read(args.predictions), Path(args.out))
    return 0


if __name__ == "__main__":
    sys.exit(main())
