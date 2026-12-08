"""The upstream LookAgain agent with its model calls recorded, or answered from a record (replay).

Only the agent's client call is wrapped: requests, branching and results stay the upstream's own. A recorded request
keeps every argument as sent, with each image replaced by its content hashes, size and mode.
"""

from __future__ import annotations

import base64
import copy
import hashlib
import io
import json
from collections.abc import Callable
from functools import lru_cache
from pathlib import Path
from typing import Any

from . import upstream


def describe_image(url: str) -> dict[str, Any]:
    """Content of an image data URL: MIME type, byte and pixel hashes, size and mode."""
    from PIL import Image

    if not url.startswith("data:"):
        raise ValueError("the upstream agent sends images as data URLs")
    header, payload = url.split(",", 1)
    data = base64.b64decode(payload)
    with Image.open(io.BytesIO(data)) as image:
        image.load()
        return {
            "mime": header[5:].split(";", 1)[0],
            "bytes_sha256": hashlib.sha256(data).hexdigest(),
            "n_bytes": len(data),
            "size": list(image.size),
            "mode": image.mode,
            "pixels_sha256": hashlib.sha256(image.tobytes()).hexdigest(),
        }


def describe_request(arguments: dict[str, Any]) -> dict[str, Any]:
    """A request as recorded: images described by `describe_image`, the tool schema by its hash."""
    out: dict[str, Any] = {}
    for key, value in arguments.items():
        if key == "tools":
            out["tools_sha256"] = hashlib.sha256(json.dumps(value, sort_keys=True).encode()).hexdigest()
            continue
        value = copy.deepcopy(value)
        if key == "messages":
            for part in _parts(value):
                if part.get("type") == "image_url":
                    part["image_url"] = describe_image(part["image_url"]["url"])
        out[key] = value
    return json.loads(json.dumps(out))


def _parts(messages: list[dict[str, Any]]) -> list[dict[str, Any]]:
    return [part for m in messages if isinstance(m.get("content"), list) for part in m["content"]]


def comparable(request: dict[str, Any], *, png_bytes: bool = True) -> dict[str, Any]:
    """A recorded request for comparison. Without `png_bytes`, images compare by pixels, size and mode only.

    The crops are PNG files encoded by the agent at run time, so their bytes depend on the image library version.
    """
    value = copy.deepcopy(request)
    if not png_bytes:
        for part in _parts(value.get("messages", [])):
            if part.get("type") == "image_url":
                part["image_url"].pop("bytes_sha256")
                part["image_url"].pop("n_bytes")
    return value


Responder = Callable[[dict[str, Any], dict[str, Any]], Any]


@lru_cache(maxsize=4)
def agent_class(clone: Path) -> type:
    """Subclass of the upstream `SFTToolCallGroundingAgent` that records its calls.

    `respond(arguments, described)`, when given, answers a call instead of the server (replay).
    """
    official = upstream.load(clone).agent.SFTToolCallGroundingAgent

    class RecordingAgent(official):  # type: ignore[misc, valid-type]
        def __init__(self, *args: Any, respond: Responder | None = None, **kwargs: Any) -> None:
            super().__init__(*args, **kwargs)
            self.calls: list[dict[str, Any]] = []
            self.errors: list[str] = []
            completions = self._client.chat.completions
            send = completions.create

            def create(**arguments: Any) -> Any:
                described = describe_request(arguments)
                if respond is not None:
                    response = respond(arguments, described)
                    self.calls.append({"request": described, "response": response.model_dump(mode="json")})
                    return response
                try:
                    response = send(**arguments)
                except Exception as error:
                    # The upstream loop turns this into a refusal; it is a server failure, so the sample is rerun.
                    self.errors.append(f"{type(error).__name__}: {error}")
                    raise
                self.calls.append({"request": described, "response": response.model_dump(mode="json")})
                return response

            completions.create = create

    return RecordingAgent


def replay_responder(calls: list[dict[str, Any]]) -> tuple[Responder, list[dict[str, Any]]]:
    """Answer calls from recorded calls in order; returns the responder and the list of request pairs it saw."""
    from openai.types.chat import ChatCompletion

    pending = list(calls)
    seen: list[dict[str, Any]] = []

    def respond(arguments: dict[str, Any], described: dict[str, Any]) -> Any:
        if not pending:
            raise RuntimeError("the agent asked for more calls than were recorded")
        stored = pending.pop(0)
        seen.append({"new": described, "stored": stored["request"]})
        return ChatCompletion.model_validate(stored["response"])

    return respond, seen
