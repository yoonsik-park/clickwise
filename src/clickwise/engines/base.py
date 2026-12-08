"""Engine interface: a request is one model call, independent of the backend that runs it."""

from __future__ import annotations

import hashlib
import json
from collections.abc import Sequence
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Protocol

from ..geometry import Geometry

USER, ASSISTANT = "user", "assistant"


@dataclass(frozen=True)
class Turn:
    """One turn of a conversation. The first user turn carries the screenshot."""

    role: str
    text: str
    native: Any = (
        None  # backend-specific content of an assistant turn, replayed verbatim when the conversation continues
    )


@dataclass(frozen=True)
class Request:
    """One model call."""

    sample_id: str
    stage: str
    image: Path
    geometry: Geometry
    system: str | None
    turns: tuple[Turn, ...]
    prefill: str | None = None
    labels: tuple[str, ...] | None = None  # judgment call: the answer is one of these labels
    max_new_tokens: int = 256
    stop: tuple[str, ...] = ()
    image_id: str | None = None  # content hash of the screenshot

    def key(self, model: str) -> str:
        """Stable identity of the call for a model: same key, same call."""
        body = asdict(self)
        body["image"] = self.image_id or str(self.image)
        body["model"] = model
        return hashlib.sha256(json.dumps(body, sort_keys=True, default=str).encode()).hexdigest()


@dataclass
class Response:
    """Raw result of one call. `text` is never edited."""

    text: str
    input_tokens: int = 0
    output_tokens: int = 0
    cap: bool = False  # the new-token limit was reached
    label: str | None = None  # judgment read from first-token label probabilities
    margin: float | None = None  # log-odds of Yes against No
    stop_reason: str | None = None  # "refusal" marks a provider-side safety refusal
    native: Any = None
    extra: dict[str, Any] = field(default_factory=dict)

    def to_json(self) -> dict[str, Any]:
        """The response as a JSON object, as stored in the run cache."""
        return asdict(self)

    @classmethod
    def from_json(cls, value: dict[str, Any]) -> Response:
        """The response stored by `to_json`."""
        return cls(**value)


class Engine(Protocol):
    """A backend that runs requests for one model."""

    name: str

    def generate(self, requests: Sequence[Request]) -> list[Response]:
        """Run the requests and return their responses in order."""
        ...

    def close(self) -> None:
        """Release the model."""
        ...
