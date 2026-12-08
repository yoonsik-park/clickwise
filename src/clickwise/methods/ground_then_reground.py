"""Ground-then-Reground (Sec. 5.2): the model re-answers in the grounding format after seeing its proposed click."""

from __future__ import annotations

from ..readout import CLICK
from . import steps
from .base import Decision, Method, Session, register_method


@register_method("ground-then-reground", "Ground-then-Reground", conditions=True)
def ground_then_reground(s: Session, method: Method) -> Decision:
    """Propose a click, then let the review call answer again in the grounding format."""
    proposed = steps.propose(s).answer
    if proposed.kind != CLICK or proposed.point is None:
        return s.from_readout(proposed)
    return s.from_readout(steps.reground(s, method, proposed.point).answer, proposed=proposed.point)
