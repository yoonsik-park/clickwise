"""Serve LookAgain-8B with the release's start_server.sh, one server per GPU pair.

The script is used as released except for three assignments that place it on this machine: the virtual environment,
the visible GPUs, and the port. Every other line is checked to be unchanged before launch.
"""

from __future__ import annotations

import json
import os
import re
import subprocess
import time
import urllib.request
from collections.abc import Sequence
from pathlib import Path
from typing import Any

from . import upstream

_PLACED = ("VENV_DIR=", "export CUDA_VISIBLE_DEVICES=", "PORT=")


def script(clone: Path, venv: str, gpus: Sequence[str], port: int) -> str:
    """The release's start_server.sh with the environment, GPUs and port of one server."""
    original = (clone / upstream.SERVER_SCRIPT).read_text()
    values = {"VENV_DIR=": f'"{venv}"', "export CUDA_VISIBLE_DEVICES=": ",".join(gpus), "PORT=": str(port)}
    lines = original.split("\n")
    for prefix, value in values.items():
        matches = [i for i, line in enumerate(lines) if line.startswith(prefix)]
        if len(matches) != 1:
            raise RuntimeError(f"expected one {prefix!r} line in {upstream.SERVER_SCRIPT}")
        lines[matches[0]] = prefix + value
    placed = "\n".join(lines)
    keep = [line for line in original.split("\n") if not line.startswith(_PLACED)]
    if keep != [line for line in placed.split("\n") if not line.startswith(_PLACED)]:
        raise RuntimeError("start_server.sh changed beyond the placed lines")
    return placed


def launch(
    clone: Path, venv: str, model_path: str, groups: Sequence[Sequence[str]], out: Path
) -> list[tuple[subprocess.Popen[bytes], str]]:
    """Start one server per GPU group in the background; returns each process with its API base URL."""
    folder = out / "server"
    folder.mkdir(parents=True, exist_ok=True)
    base_port = int(upstream.server_settings(clone)["port"])
    servers = []
    for index, group in enumerate(groups):
        port = base_port + index
        path = folder / f"start_server_{index}.sh"
        path.write_text(script(clone, venv, group, port))
        environment = dict(os.environ, MODEL_PATH=model_path, CUDA_DEVICE_ORDER="PCI_BUS_ID")
        with (folder / f"server_{index}.log").open("a") as log:  # the server keeps its own handle of the log
            process = subprocess.Popen(["bash", str(path)], stdout=log, stderr=subprocess.STDOUT, env=environment)
        servers.append((process, f"http://127.0.0.1:{port}/v1"))
    return servers


def _get(url: str) -> Any:
    with urllib.request.urlopen(url, timeout=30) as response:
        return json.loads(response.read())


def wait_ready(clone: Path, api_base: str, timeout: float = 3600.0) -> dict[str, Any]:
    """Wait for a server, then check the served name, length limit, checkpoint revision and vLLM version."""
    deadline = time.monotonic() + timeout
    while True:
        try:
            models = _get(api_base + "/models")["data"]
            break
        except OSError:
            if time.monotonic() > deadline:
                raise
            time.sleep(10)
    expected = upstream.server_settings(clone)
    version = _get(re.sub(r"/v1$", "", api_base) + "/version")["version"]
    (model,) = models
    checks = {
        "served_model_name": (model["id"], expected["served_model_name"]),
        "max_model_len": (model.get("max_model_len"), int(expected["max_model_len"])),
        "vllm": (version, upstream.VLLM_VERSION),
    }
    wrong = {k: v for k, v in checks.items() if v[0] != v[1]}
    if wrong or upstream.REVISION not in str(model.get("root")):
        raise RuntimeError(f"server {api_base} does not match the release settings: {wrong or model.get('root')}")
    return {"api_base": api_base, "root": model.get("root"), "vllm": version}
