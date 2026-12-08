"""Single-call grounding methods (Sec. 3.4, Sec. 5.1): vanilla grounding and its prompt variants."""

from __future__ import annotations

from . import steps
from .base import Decision, Method, Session, register_method


@register_method("grounding-without-refusal", "Grounding w/o refusal", conditions=False)
def grounding_without_refusal(s: Session, method: Method) -> Decision:
    """One grounding call whose prompt has no refusal option; its click is the propose call of the review methods."""
    return s.from_readout(steps.propose(s).answer)


@register_method("vanilla-grounding", "Vanilla grounding", conditions=False)
@register_method("grounding-with-conditions", "Grounding + cond.", conditions=True)
def grounding(s: Session, method: Method) -> Decision:
    """One grounding call that allows a refusal, with or without the stated conditions."""
    return s.from_readout(steps.ground(s, method).answer)
