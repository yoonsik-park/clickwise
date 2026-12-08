"""Reason-then-Ground (Sec. 5.1): reason about each condition, then ground in the same conversation."""

from __future__ import annotations

from . import steps
from .base import Decision, Method, Session, register_method


@register_method("reason-then-ground", "Reason-then-Ground", conditions=True)
def reason_then_ground(s: Session, method: Method) -> Decision:
    """Reason about the three conditions, then ground in the same conversation."""
    reasoning = steps.reason(s)
    return s.from_readout(steps.ground_after(s, reasoning).answer)
