"""API engine (Supp. C): proprietary and hosted models through a provider transport."""

from __future__ import annotations

import hashlib
import io
import time
from collections import defaultdict
from collections.abc import Callable, Mapping, Sequence
from concurrent.futures import ThreadPoolExecutor
from typing import Any

from ..models.base import Model
from .base import Request, Response
from .transports import PROVIDERS, Message, Replay, Transport, materialize

PNG_MAGIC = b"\x89PNG\r\n\x1a\n"
RETRY_STATUS = frozenset({408, 409, 429, 500, 502, 503, 504, 529})


class ImageTooLarge(ValueError):
    """The image a request would send exceeds the provider's limit in the model config."""


def check_image(limit: Mapping[str, int], width: int, height: int, size: int | None = None) -> None:
    """Check the image sent against `image_limit` (long edge, pixel count, PNG bytes) of a model config.

    Raises:
        ImageTooLarge: The image exceeds one of the limits.
    """
    checks = (("long_edge", max(width, height)), ("pixels", width * height), ("bytes", size))
    for name, value in checks:
        if name in limit and value is not None and value > limit[name]:
            raise ImageTooLarge(f"{width}x{height} image ({size} bytes) exceeds the {name} limit {limit[name]}")


def transient(error: Exception) -> bool:
    """Whether a failed send is worth repeating: rate limits, server errors, timeouts and lost connections."""
    status = getattr(error, "status_code", None)
    if isinstance(status, int):
        return status in RETRY_STATUS
    names = {cls.__name__ for cls in type(error).__mro__}
    return isinstance(error, ConnectionError | TimeoutError) or "APIConnectionError" in names


def send_with_retry(
    send: Callable[[dict[str, Any]], Message],
    request: dict[str, Any],
    *,
    attempts: int = 6,
    delay: float = 2.0,
    max_delay: float = 120.0,
) -> Message:
    """Send a request, repeating transient failures with exponential backoff (delay, 2 delay, 4 delay, ...).

    Raises:
        Exception: The last error once `attempts` sends have failed, or the first error that is not transient.
    """
    for attempt in range(attempts):
        try:
            return send(request)
        except Exception as error:
            if attempt + 1 == attempts or not transient(error):
                raise
            time.sleep(min(delay * 2**attempt, max_delay))
    raise ValueError("attempts must be positive")


def image_id(request: Request) -> str:
    """Identity of the image a request sends: the screenshot hash, marked when it is resized or converted to PNG."""
    base = request.image_id or hashlib.sha256(request.image.read_bytes()).hexdigest()
    geometry = request.geometry
    resized = f"@{geometry.model_width}x{geometry.model_height}" if geometry.resized else ""
    with request.image.open("rb") as handle:
        converted = "" if handle.read(8) == PNG_MAGIC else "@png"
    return base + resized + converted


def image_bytes(request: Request) -> bytes:
    """PNG bytes to send: the original file, or a lossless PNG of the resized or converted image."""
    geometry = request.geometry
    original = request.image.read_bytes()
    if original.startswith(PNG_MAGIC) and not geometry.resized:
        return original
    from PIL import Image

    with Image.open(io.BytesIO(original)) as opened:
        opened.load()
        image: Image.Image = opened
        if image.mode not in ("RGB", "RGBA"):
            image = image.convert("RGBA" if "transparency" in image.info or image.mode in ("LA", "PA") else "RGB")
        if geometry.resized:
            image = image.resize((geometry.model_width, geometry.model_height), Image.Resampling.LANCZOS)
        buffer = io.BytesIO()
        image.save(buffer, format="PNG")
    return buffer.getvalue()


class APIEngine:
    """Runs requests of one API model. Calls of a sample go one after another so that they share the prompt cache.

    Before a request is sent, its image is checked against the model's `image_limit`; transient provider errors are
    retried with exponential backoff, at most `attempts` sends per call.
    """

    name = "api"

    def __init__(self, model: Model, transport: Transport | None = None, workers: int = 8, attempts: int = 6) -> None:
        self.model = model
        self.config = dict(model.spec.api)
        self.transport: Transport = transport or PROVIDERS[self.config["provider"]](
            self.config.get("timeout_seconds", 600)
        )
        self.workers = workers
        self.attempts = attempts
        self.limit: dict[str, int] = dict(self.config.get("image_limit", {}))
        self.sent: list[dict[str, Any]] = []

    def close(self) -> None:
        return None

    def build(self, request: Request) -> dict[str, Any]:
        """Provider request of a call (deterministic, no network)."""
        return self.transport.build(self.config, request.turns, image_id(request), request.system)

    def generate(self, requests: Sequence[Request]) -> list[Response]:
        groups: dict[str, list[int]] = defaultdict(list)
        for i, request in enumerate(requests):
            groups[request.sample_id].append(i)
        responses: dict[int, Response] = {}

        def run(indices: list[int]) -> None:
            for i in indices:
                responses[i] = self._one(requests[i])

        if isinstance(self.transport, Replay) or self.workers <= 1:
            for indices in groups.values():
                run(indices)
        else:
            with ThreadPoolExecutor(self.workers) as pool:
                list(pool.map(run, groups.values()))
        return [responses[i] for i in range(len(requests))]

    def _one(self, request: Request) -> Response:
        payload = self.build(request)
        self.sent.append(payload)
        geometry = request.geometry
        check_image(self.limit, geometry.model_width, geometry.model_height)
        if not isinstance(self.transport, Replay):
            image = image_bytes(request)
            check_image(self.limit, geometry.model_width, geometry.model_height, len(image))
            payload = materialize(payload, image_id(request), image)
        message = send_with_retry(self.transport.send, payload, attempts=self.attempts)
        usage = message["usage"]
        return Response(
            message["text"],
            input_tokens=usage["input"] + usage["cache_read"] + usage["cache_write"],
            output_tokens=usage["output"],
            cap=message["stop"] == "max_tokens",
            stop_reason=message["stop"],
            native=message["native"],
            extra=dict(usage=usage, id=message.get("id"), served_model=message.get("model")),
        )
