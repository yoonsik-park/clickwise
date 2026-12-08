"""The released ConflictGuard code, imported unchanged from a clone pinned to `released.COMMIT`."""

from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path
from types import ModuleType
from typing import Any

from .released import COMMIT, REPOSITORY


def upstream_root(root: str | Path | None = None) -> Path:
    """Folder of the clone: the argument, else $CONFLICTGUARD_ROOT, else ./third_party/ConflictGuard."""
    return Path(root or os.environ.get("CONFLICTGUARD_ROOT") or "third_party/ConflictGuard")


def check_commit(root: Path) -> str:
    """Return the checked-out commit; raise if it is not the pinned one or tracked files were changed."""
    if not (root / "configs/configs.json").is_file():
        raise FileNotFoundError(
            f"no ConflictGuard clone at {root}; run: git clone {REPOSITORY} {root} && git -C {root} checkout {COMMIT}"
        )
    git = ["git", "-C", str(root)]
    head = subprocess.run([*git, "rev-parse", "HEAD"], check=True, capture_output=True, text=True).stdout.strip()
    if head != COMMIT:
        raise RuntimeError(f"ConflictGuard clone is at {head}; check out {COMMIT}")
    changed = subprocess.run([*git, "status", "--porcelain"], check=True, capture_output=True, text=True).stdout
    if changed.strip():
        raise RuntimeError(f"ConflictGuard clone has local changes:\n{changed}")
    return head


class Upstream:
    """Released modules and files: prompt templates, configs, adapters, steering, the evaluator's refusal rule."""

    def __init__(self, root: str | Path | None = None, *, check: bool = True) -> None:
        self.root = upstream_root(root)
        self.commit = check_commit(self.root) if check else None
        for path in (self.root / "scripts", self.root / "src"):
            if str(path) not in sys.path:
                sys.path.insert(0, str(path))

    @staticmethod
    def _module(name: str) -> ModuleType:
        import importlib

        return importlib.import_module(name)

    def config(self, key: str) -> dict[str, Any]:
        """One entry of the released configs.json."""
        return json.loads((self.root / "configs/configs.json").read_text())[key]

    def template(self, adapter: str, variant: str) -> str:
        """A released prompt template of an adapter."""
        return self._module("prepare_conflictgui").load_template(self.root / "prompts", adapter, variant)

    def adapt_row(self, row: dict[str, Any], template: str) -> dict[str, Any]:
        """A ConflictGUI row rendered with a template by the released code."""
        return self._module("prepare_conflictgui").adapt_row(row, template)

    def adapter(self, name: str) -> Any:
        """The released model adapter of this name."""
        return self._module("conflictguard.adapters").get_adapter(name)

    def normalize_refusal(self, parsed: dict[str, Any] | None) -> dict[str, Any] | None:
        """The released evaluator's rule: answers that state the task is impossible count as terminate(failure)."""
        return self._module("conflictguard.eval.run_eval_steered")._normalize_pred_args_for_refusal(parsed)

    def steering(self) -> ModuleType:
        """The released steering module (`MalleableModel`)."""
        return self._module("conflictguard.steering.malleable_model")

    def leash_layer(self) -> Any:
        """The released `LeashLayer` class."""
        return self._module("conflictguard.steering.leash_layer").LeashLayer
