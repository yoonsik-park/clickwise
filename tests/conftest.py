"""Shared test helpers: fixtures on disk and a scripted engine."""

from __future__ import annotations

import json
import socket
import struct
import zlib
from collections.abc import Sequence
from pathlib import Path

import pytest

from clickwise.engines.base import Request, Response

FIXTURES = Path(__file__).parent / "fixtures"


class NetworkBlocked(OSError):
    """A test tried to open an internet connection."""


@pytest.fixture(autouse=True)
def no_network(monkeypatch: pytest.MonkeyPatch) -> None:
    """Tests never reach the network: connecting an internet socket raises `NetworkBlocked`."""
    connect, connect_ex = socket.socket.connect, socket.socket.connect_ex

    def guard(real):
        def call(self, address):
            if self.family in (socket.AF_INET, socket.AF_INET6):
                raise NetworkBlocked(f"network access in a test: {address}")
            return real(self, address)

        return call

    monkeypatch.setattr(socket.socket, "connect", guard(connect))
    monkeypatch.setattr(socket.socket, "connect_ex", guard(connect_ex))


def load_fixture(name: str) -> list[dict]:
    return json.loads((FIXTURES / name).read_text())


def write_png(path: Path) -> Path:
    """Write a valid 1x1 PNG."""

    def chunk(kind: bytes, data: bytes) -> bytes:
        return struct.pack(">I", len(data)) + kind + data + struct.pack(">I", zlib.crc32(kind + data))

    header = struct.pack(">IIBBBBB", 1, 1, 8, 2, 0, 0, 0)
    pixels = zlib.compress(b"\x00\xff\xff\xff")
    path.write_bytes(b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", header) + chunk(b"IDAT", pixels) + chunk(b"IEND", b""))
    return path


class ScriptedEngine:
    """Engine that answers each stage from a fixed script and records the requests it gets."""

    name = "scripted"

    def __init__(self, answers: dict[str, Response]) -> None:
        self.answers = answers
        self.requests: list[Request] = []

    def generate(self, requests: Sequence[Request]) -> list[Response]:
        self.requests.extend(requests)
        return [self.answers[r.stage] for r in requests]

    def close(self) -> None:
        return None


@pytest.fixture
def dataset(tmp_path: Path) -> Path:
    """A four-sample dataset in the public layout, one sample per state."""
    root = tmp_path / "data"
    (root / "annotations").mkdir(parents=True)
    (root / "images").mkdir()
    write_png(root / "images/screen.png")
    rows = []
    for i, state in enumerate(("actionable", "missing", "blocked", "disabled")):
        box = None if state == "missing" else [100, 100, 200, 200]
        row = dict(
            id=f"cw-{i:016x}", split="test", state=state, instruction=f"Open item {i}.", image="images/screen.png"
        )
        rows.append(row | dict(image_sha256="0" * 64, width=1920, height=1080, platform="ubuntu", target_box=box))
    (root / "annotations/test.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
    return root
