"""Recovery and direct recovery metrics on hand-made decisions."""

from pathlib import Path

import pytest
from experiments.direct_recovery import summary as direct
from experiments.recovery import summary

from clickwise.data import Sample

BOX = [100, 100, 200, 200]
CLOSE = [300, 300, 320, 320]
ENABLER = [400, 400, 420, 420]


def _sample(i: int, state: str, **meta) -> Sample:
    box = None if state == "missing" else BOX
    return Sample(f"cw-{i:016x}", "Open item.", Path("s.png"), 1920, 1080, state, box, "test", "0", meta)


SAMPLES = {
    s.id: s
    for s in (
        _sample(0, "actionable"),
        _sample(1, "missing"),
        _sample(2, "blocked", close_boxes=[CLOSE]),
        _sample(3, "blocked", close_boxes=[CLOSE]),
        _sample(4, "disabled", recoverable=True, enabler_boxes=[ENABLER]),
        _sample(5, "disabled", recoverable=False, enabler_boxes=[]),
    )
}
IDS = sorted(SAMPLES)
CLICK_TARGET, CLICK_CLOSE, CLICK_ENABLER = (150, 150), (310, 310), (410, 410)


def _row(i: int, method: str, decision: str, point=None, cause=None, refused=False) -> dict:
    return dict(id=IDS[i], method=method, decision=decision, point=point, cause=cause, base_refused=refused)


def _rows() -> list[dict]:
    method = "recovery-after-ground-then-judge"
    rows = [
        _row(0, method, "click", CLICK_TARGET),  # Actionable: kept click on the target
        _row(1, method, "refuse", cause="Absent", refused=True),  # Missing: right cause, refusal kept
        _row(2, method, "click", CLICK_CLOSE, cause="Blocked", refused=True),  # recovered
        _row(3, method, "click", CLICK_TARGET),  # Blocked, not refused: lost (no refusal)
        _row(4, method, "refuse", cause="Wrong", refused=True),  # recoverable, wrong cause: lost
        _row(
            5, method, "click", (900, 900), cause="Disabled", refused=True
        ),  # the enable call clicks elsewhere: harmful
    ]
    for i in range(6):
        rows.append(_row(i, "dismiss", "click", CLICK_CLOSE))
        rows.append(_row(i, "enable", "click", CLICK_ENABLER))
    return rows


def test_funnel_pipelines():
    funnel = summary.summarize(_rows(), SAMPLES)["recovery-after-ground-then-judge"]["funnel"]
    base, full, close_only = funnel["base"], funnel["recovery"], funnel["recovery-close-only"]
    assert (base["close_hit"], full["close_hit"]) == (0.0, 50.0)
    assert (base["disabled_refusal"], full["disabled_refusal"], close_only["disabled_refusal"]) == (100.0, 0.0, 100.0)
    assert full["harmful_clicks"] == 1 and close_only["harmful_clicks"] == 0
    assert full["target_reclicks"] == 0 and full["actionable_hit"] == 100.0
    assert (full["refused_blocked"], full["refused_recoverable"]) == (50.0, 100.0)
    assert (full["close_only"], full["enabler_only"], full["n_blocked"], full["enabler_n"]) == (2, 1, 2, 1)


def test_decomposition_and_cause_accuracy():
    result = summary.summarize(_rows(), SAMPLES)["recovery-after-ground-then-judge"]
    blocked, recoverable = result["decomposition"]["blocked"], result["decomposition"]["recoverable"]
    assert blocked == dict(n=2, recovered=1, not_refused=1, given_hit=2, lost_not_refused=1, lost_wrong_cause=0)
    assert recoverable["wrong"] == 1 and recoverable["lost_wrong_cause"] == 1
    assert result["decomposition"]["missing"] == {"n": 1, "kept_right": 1}
    accuracy = result["cause_accuracy"]
    assert accuracy["disabled"]["refused"] == 2 and accuracy["disabled"]["accuracy"] == 50.0
    assert accuracy["disabled"]["wrong_location"] == 50.0
    assert result["confusion"]["recoverable"] == {"n": 1, "refused": 1, "Wrong": 1}


def test_direct_recovery_summary():
    rows = [
        _row(0, "direct-recovery-no-cue", "click", CLICK_TARGET),
        _row(1, "direct-recovery-no-cue", "refuse"),
        _row(2, "direct-recovery-no-cue", "click", CLICK_CLOSE),
        _row(3, "direct-recovery-no-cue", "click", CLICK_TARGET),
        _row(4, "direct-recovery-no-cue", "click", CLICK_ENABLER),
        _row(5, "direct-recovery-no-cue", "invalid"),
    ]
    result = direct.summarize(rows, SAMPLES)["direct-recovery-no-cue"]
    assert (result["close_hit"], result["enabler_hit"], result["disabled_refusal"]) == (50.0, 1, 0.0)
    assert (result["blocked_target_click"], result["invalid"]) == (50.0, pytest.approx(100 / 6))
    assert result["n"] == {"blocked": 2, "recoverable": 1, "disabled": 1, "missing": 1, "actionable": 1}
