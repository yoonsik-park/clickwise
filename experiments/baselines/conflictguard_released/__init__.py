"""ConflictGuard as released (Supp. D.3): the public code, prompts and steering settings, run on ClickWise.

The released code is imported from a clone pinned to `released.COMMIT`; nothing of it is copied here.
"""

from __future__ import annotations

from .decisions import OTHER, TERM_SUCCESS, decide, prompt_sha256, released_row, strict_format
from .released import COMMIT, METHOD, MODELS, REPOSITORY, VARIANT, steering_spec
from .summary import summarize

__all__ = [
    "COMMIT",
    "METHOD",
    "MODELS",
    "OTHER",
    "REPOSITORY",
    "TERM_SUCCESS",
    "VARIANT",
    "decide",
    "prompt_sha256",
    "released_row",
    "steering_spec",
    "strict_format",
    "summarize",
]
