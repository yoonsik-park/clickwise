"""The LookAgain release, pinned to its public commit and imported unchanged (Sec. 5.3, Supp. D.3).

The upstream code is never copied into this repository. Clone it and check out `COMMIT`; every file this harness
imports or reads is checked against its SHA-256 before use.
"""

from __future__ import annotations

import hashlib
import os
import re
import shlex
import subprocess
import sys
from functools import lru_cache
from pathlib import Path
from types import SimpleNamespace
from typing import Any

REPO = "https://github.com/iLearn-Lab/LookAgain"
COMMIT = "990094452be49cb897d17f67030da31e81940e89"
SUITE = "evaluation/grounding-agent-eval-suite"
CHECKPOINT = "renns/lookagain-8b"
REVISION = "567da3a4bc6080d891d09fddbac5a6617373f48a"
VLLM_VERSION = "0.19.1"

# Upstream files this harness imports or reads, with their SHA-256 at COMMIT.
FILES = {
    f"{SUITE}/grounding_agent/agents/__init__.py": "5d328167b39f507ad73185740e760df942b6c686cff1d2c9924c5b48d43e7fa3",
    f"{SUITE}/grounding_agent/agents/sft_tool_call_agent.py": (
        "e547f28b1c00ea7f447556ed7bd33e73ed2f73fb54ca9c0ef1053a4a7e89b046"
    ),
    f"{SUITE}/grounding_agent/agents/utils.py": "d3a2fc387e87845c8f35c43a454d0acd8c5f16cf295e22cb66f992791972011c",
    f"{SUITE}/grounding_agent/env.py": "ffe46eb4ae9cfb00cee6a7e6736d9a3e1ac0323f79b80b5b5b0ce08694314283",
    f"{SUITE}/grounding_agent/runner/eval_utils.py": "9c303359fd89b419ed7a6b534c30eb850a92713089ded9abfc335e45db5c4b54",
    f"{SUITE}/grounding_agent/runner/run_sft_tool_call.py": (
        "ab7afaafa823e7b9251dc0757f904507a9ed004ddf6b37b687152d21e6718532"
    ),
    "scripts/start_server.sh": "94f793187dfeeb8fce49b3e8fde62b438e51e3bc4f0f4988dd155aff68770c16",
    "scripts/venus_bench_gd/run_venus_refusal_eval.sh": (
        "31269e804d2e927544e5e4cbf8fb34789bbdb14fec426435cf99294b4d629e8b"
    ),
    "scripts/osg/run_osworldg_eval.sh": "a455189a69b56ebe826a6dd08c10eb79f225dcfd5d1a46335d1962374aba3162",
}
# The refusal evaluation scripts of the release; both pass the same client arguments.
REFUSAL_SCRIPTS = ("scripts/venus_bench_gd/run_venus_refusal_eval.sh", "scripts/osg/run_osworldg_eval.sh")
SERVER_SCRIPT = "scripts/start_server.sh"


def root(path: str | Path | None = None) -> Path:
    """Location of the upstream clone: the argument, else $LOOKAGAIN_ROOT."""
    value = path or os.environ.get("LOOKAGAIN_ROOT")
    if not value:
        raise FileNotFoundError(f"set --upstream or LOOKAGAIN_ROOT to a clone of {REPO} at {COMMIT}")
    return Path(value).resolve()


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def verify(clone: Path) -> dict[str, Any]:
    """Check the pinned files (and HEAD, when the clone has git metadata). Raises if anything differs."""
    changed = [name for name, digest in FILES.items() if _sha256(clone / name) != digest]
    if changed:
        raise RuntimeError(f"upstream files differ from commit {COMMIT}: {', '.join(changed)}")
    if (clone / SUITE / ".env").exists():
        raise RuntimeError("the upstream loads .env at import; remove it so no local secrets are read")
    head = None
    if (clone / ".git").exists():
        head = subprocess.run(["git", "-C", str(clone), "rev-parse", "HEAD"], capture_output=True, text=True).stdout
        head = head.strip()
        if head != COMMIT:
            raise RuntimeError(f"upstream HEAD is {head}, expected {COMMIT}")
    return {"repo": REPO, "commit": COMMIT, "head": head, "files": FILES}


@lru_cache(maxsize=4)
def load(clone: Path) -> SimpleNamespace:
    """Import the upstream agent and runner modules after `verify`."""
    verify(clone)
    suite = str(clone / SUITE)
    if suite not in sys.path:
        sys.path.insert(0, suite)
    from grounding_agent.agents import sft_tool_call_agent as agent
    from grounding_agent.runner import run_sft_tool_call as runner

    return SimpleNamespace(agent=agent, runner=runner)


def _script_arguments(script: Path) -> list[str]:
    """The COMMON_SFT_ARGS array of an evaluation script, with the script's own variables expanded."""
    text = script.read_text()
    block = re.search(r"^COMMON_SFT_ARGS=\(\n(.*?)\n\)$", text, re.M | re.S)
    if block is None:
        raise RuntimeError(f"no COMMON_SFT_ARGS in {script}")
    tokens = [token for line in block[1].splitlines() for token in shlex.split(line)]
    return [re.sub(r"\$\{(\w+)\}", lambda m: script_variable(script, m[1]), token) for token in tokens]


def script_variable(script: Path, name: str) -> str:
    """Value of a top-level shell assignment `NAME=value` in an upstream script."""
    match = re.search(rf"^(?:export )?{name}=(.*)$", script.read_text(), re.M)
    if match is None:
        raise RuntimeError(f"{name} is not set in {script}")
    return shlex.split(match[1])[0]


@lru_cache(maxsize=4)
def agent_settings(clone: Path) -> dict[str, Any]:
    """Agent arguments of the release's refusal evaluation, parsed by the upstream runner's own `parse_args`."""
    arguments = [_script_arguments(clone / script) for script in REFUSAL_SCRIPTS]
    if arguments[0] != arguments[1]:
        raise RuntimeError("the upstream refusal scripts pass different client arguments")
    runner = load(clone).runner
    saved = sys.argv
    try:
        sys.argv = ["run_sft_tool_call.py", "input.json", *arguments[0]]
        args = runner.parse_args()
    finally:
        sys.argv = saved
    # Same mapping as the upstream runner's main().
    return {
        "api_base": args.api_base,
        "model_name": args.model,
        "temperature": args.temperature,
        "max_tokens": args.max_tokens,
        "max_turns": args.max_turns,
        "crop_size": args.crop_size,
        "enable_thinking": not args.disable_thinking,
        "tool_choice": args.tool_choice,
        "timeout": None if args.timeout == 0 else args.timeout,
        "verbose": args.verbose,
        "workers": args.workers,
    }


def server_settings(clone: Path) -> dict[str, Any]:
    """Serving values of the release's start_server.sh."""
    script = clone / SERVER_SCRIPT
    names = ("TP_SIZE", "PORT", "SERVED_MODEL_NAME", "MAX_MODEL_LEN", "MAX_NUM_SEQS", "DTYPE")
    return {name.lower(): script_variable(script, name) for name in names}
