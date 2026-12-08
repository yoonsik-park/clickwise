"""Model groups of the paper's tables (Tab. 2): proprietary, general-purpose, GUI-specialized."""

from __future__ import annotations

PROPRIETARY = ("claude-haiku-5.5", "claude-opus-5.5", "gpt-6.1-sol")
GENERAL = ("qwen2.5-vl-7b", "qwen3-vl-8b", "internvl3.5-8b", "qwen3.5-9b", "qwen3.8-27b")
GUI = ("gta1-7b", "jedi-7b", "ui-venus-1.5-8b", "gui-owl-1.5-8b", "vista-9b", "ui-venus-2-9b", "holo4-27b")
LARGE = ("qwen3.8-27b", "holo4-27b")
OPEN_WEIGHT = GENERAL + GUI
# the ten 7–9B open-weight models whose unweighted mean the supplement reports
TEN = tuple(m for m in OPEN_WEIGHT if m not in LARGE)
# the 15 models of Tab. 2; GLM-5.3-Flash is reported per model only
MAIN = PROPRIETARY + OPEN_WEIGHT
GLM = "glm-5.3-flash"


def mean(values: list[float]) -> float:
    """Unweighted mean."""
    return sum(values) / len(values)
