"""Feedback on ineffective clicks (Sec. 4.2, Supp. D.1, E.2): rounds of text or marker feedback."""

from .history import Failures, FeedbackHooks, feedback_slots
from .rounds import Setting, feedback_rounds, first_clicks, load_setting

__all__ = ["Failures", "FeedbackHooks", "Setting", "feedback_rounds", "feedback_slots", "first_clicks", "load_setting"]
