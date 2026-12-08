"""Where failure feedback enters a method's calls (Sec. 4.2).

Feedback goes to the call that decides whether and where to act: the grounding call, the reasoning call of
Reason-then-Ground, and the review call of Ground-then-Reground and Ground-then-Judge. The click a review method
proposes is generated without feedback, so it is the same call as in the main protocol.
"""

from __future__ import annotations

import dataclasses
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path

from clickwise import prompts
from clickwise.engines.base import Request
from clickwise.geometry import Geometry, Point, to_native
from clickwise.methods import Session
from clickwise.models.base import Model
from clickwise.prompts import Slots

from . import wording
from .marker import circles, marked_screenshot

GROUNDING_STAGES = (prompts.GROUND, prompts.REASON)
REVIEW_STAGES = (prompts.REGROUND, prompts.JUDGE_CLICK)


@dataclass(frozen=True)
class Failures:
    """Failed clicks of one sample in time order, in original screenshot pixels; `marker` draws them instead."""

    points: tuple[Point, ...]
    marker: bool = False


def _review_point(model: Model, point: Point, geometry: Geometry, first: bool) -> str:
    """A failed click in the notation of the proposed click; the given first click is written as integers."""
    x, y = to_native(point, model.spec.frame, geometry)
    values = [str(int(round(v))) for v in (x, y)] if first else [format(v, ".10g") for v in (x, y)]
    return "[" + ", ".join(values) + "]"


def feedback_slots(model: Model, geometry: Geometry, failures: Failures, stage: str) -> Slots:
    """Text that failure feedback adds to one call."""
    clicks = len(failures.points)
    drawn = 0
    if failures.marker:
        size = (geometry.original_width, geometry.original_height)
        drawn = len(set(circles(list(failures.points), *size)))
    if stage in GROUNDING_STAGES:
        written = None
        if not failures.marker:
            notation = wording.point_notation(model.spec.click_format, model.spec.shape)
            frame = model.spec.frame
            written = [wording.write_point(notation, to_native(p, frame, geometry)) for p in failures.points]
        before = wording.grounding_line(written, clicks, drawn)
        after = ""
        if stage == prompts.REASON and not failures.marker:
            after = wording.convention(model.spec.frame, geometry.model_width, geometry.model_height)
        return Slots(before=before, after=after)
    if stage in REVIEW_STAGES:
        written = None
        if not failures.marker:
            written = [_review_point(model, p, geometry, i == 0) for i, p in enumerate(failures.points)]
        return Slots(after_proposed=wording.review_line(written, clicks, drawn))
    return Slots()


class FeedbackHooks:
    """Session hooks that give each sample its failed clicks: `slots` adds the text, `edit_request` the rings."""

    def __init__(self, failures: Mapping[str, Failures], marker_folder: Path | None = None) -> None:
        self.failures = failures
        self.marker_folder = marker_folder
        self._marked: dict[tuple[Path, tuple[Point, ...]], tuple[Path, str]] = {}

    def slots(self, session: Session, stage: str) -> Slots:
        """Feedback text of a call for the session's sample."""
        return feedback_slots(session.model, session.geometry, self.failures[session.sample.id], stage)

    def edit_request(self, session: Session, request: Request) -> Request:
        """Every call except the proposal sees the screenshot with the rings."""
        failures = self.failures[session.sample.id]
        if not failures.marker or request.stage == prompts.PROPOSE:
            return request
        if self.marker_folder is None:
            raise ValueError("marker feedback needs a folder for the marked screenshots")
        key = (request.image, failures.points)
        if key not in self._marked:
            self._marked[key] = marked_screenshot(request.image, list(failures.points), self.marker_folder)
        path, digest = self._marked[key]
        return dataclasses.replace(request, image=path, image_id=digest)

    def options(self) -> dict:
        """Keyword arguments for `Session` / `runner.decide_all`."""
        marker = any(f.marker for f in self.failures.values())
        return dict(slots=self.slots, edit_request=self.edit_request if marker else None)
