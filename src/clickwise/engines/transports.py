"""API transports: build a provider request (deterministic, no network) and send it once.

Retries belong to the engine (`engines.api.send_with_retry`), so the SDK clients do not retry on their own.

The screenshot appears in a request as the placeholder `<image:ID>`; `materialize` swaps in the base64 PNG just
before sending, so a request can be built, hashed and compared without reading the image.
"""

from __future__ import annotations

import base64
import copy
import json
import os
from collections.abc import Iterable
from typing import Any, Protocol

from .base import USER, Turn

Message = dict[str, Any]  # text, stop (end | max_tokens | refusal | other), usage, native, id, model


def placeholder(image_id: str) -> str:
    """Text that stands for an image in a stored request until `materialize` inserts it."""
    return f"<image:{image_id}>"


def materialize(request: dict[str, Any], image_id: str, image: bytes) -> dict[str, Any]:
    """Return the request with the image placeholder replaced by the base64 PNG."""
    token, data = placeholder(image_id), base64.b64encode(image).decode("ascii")

    def walk(value: Any) -> Any:
        if isinstance(value, dict):
            return {k: walk(v) for k, v in value.items()}
        if isinstance(value, list):
            return [walk(v) for v in value]
        return value.replace(token, data) if isinstance(value, str) else value

    return walk(request)


class Transport(Protocol):
    """One provider API."""

    name: str
    key_variable: str

    def build(
        self, config: dict[str, Any], turns: tuple[Turn, ...], image_id: str, system: str | None
    ) -> dict[str, Any]:
        """The provider request of a conversation, with a placeholder where the image goes."""
        ...

    def send(self, request: dict[str, Any]) -> Message:
        """Send one request and return the provider's answer."""
        ...


def _usage(input_tokens: int, cached: int, written: int, output: int, reasoning: int | None) -> dict[str, Any]:
    uncached = max(input_tokens - cached - written, 0)
    return dict(input=uncached, cache_read=cached, cache_write=written, output=output, reasoning=reasoning)


class Anthropic:
    """Anthropic Messages API: adaptive thinking at a fixed effort, the image block cached, no sampling parameters."""

    name, key_variable = "anthropic", "ANTHROPIC_API_KEY"

    def __init__(self, timeout: float = 600) -> None:
        self.timeout = timeout
        self._client: Any = None

    def build(
        self, config: dict[str, Any], turns: tuple[Turn, ...], image_id: str, system: str | None
    ) -> dict[str, Any]:
        cache = (
            {"type": "ephemeral"} if config["cache_ttl"] == "5m" else {"type": "ephemeral", "ttl": config["cache_ttl"]}
        )
        image = dict(
            type="image",
            source=dict(type="base64", media_type="image/png", data=placeholder(image_id)),
            transformations=dict(oversized_image="error"),
            cache_control=cache,
        )
        messages: list[dict[str, Any]] = []
        for i, turn in enumerate(turns):
            if turn.role == USER:
                text = dict(type="text", text=turn.text)
                messages.append(dict(role="user", content=[image, text] if i == 0 else [text]))
            else:
                messages.append(dict(role="assistant", content=copy.deepcopy(turn.native)))
        request = dict(
            model=config["model_id"],
            max_tokens=config["max_tokens"],
            thinking=config["thinking"],
            output_config=dict(effort=config["effort"]),
            messages=messages,
        )
        if system:
            request["system"] = system
        return request

    def send(self, request: dict[str, Any]) -> Message:
        if self._client is None:
            import anthropic

            self._client = anthropic.Anthropic(
                api_key=os.environ[self.key_variable], max_retries=0, timeout=self.timeout
            )
        reply = self._client.messages.create(**request)
        content = [block.model_dump(exclude_none=True) for block in reply.content]
        usage = reply.usage
        cached, written = usage.cache_read_input_tokens or 0, usage.cache_creation_input_tokens or 0
        details = getattr(usage, "output_tokens_details", None)
        stop = {"end_turn": "end", "max_tokens": "max_tokens", "refusal": "refusal"}.get(reply.stop_reason, "other")
        return dict(
            text="\n".join(block.text for block in reply.content if block.type == "text"),
            stop=stop,
            usage=_usage(
                usage.input_tokens + cached + written,
                cached,
                written,
                usage.output_tokens,
                getattr(details, "thinking_tokens", None),
            ),
            native=content,
            id=reply.id,
            model=reply.model,
        )


class OpenAI:
    """OpenAI Responses API: original-resolution image, explicit prompt cache, reasoning replayed encrypted."""

    name, key_variable = "openai", "OPENAI_API_KEY"

    def __init__(self, timeout: float = 900) -> None:
        self.timeout = timeout
        self._client: Any = None

    def build(
        self, config: dict[str, Any], turns: tuple[Turn, ...], image_id: str, system: str | None
    ) -> dict[str, Any]:
        image = dict(
            type="input_image",
            image_url="data:image/png;base64," + placeholder(image_id),
            detail=config["image_detail"],
            prompt_cache_breakpoint=dict(mode="explicit"),
        )
        items: list[dict[str, Any]] = []
        for i, turn in enumerate(turns):
            if turn.role == USER:
                text = dict(type="input_text", text=turn.text)
                items.append(dict(role="user", content=[image, text] if i == 0 else [text]))
            else:
                items.extend(copy.deepcopy(turn.native))
        request = dict(
            model=config["model_id"],
            input=items,
            reasoning=dict(effort=config["effort"]),
            max_output_tokens=config["max_tokens"],
            store=False,
            include=["reasoning.encrypted_content"],
            prompt_cache_options=dict(mode="explicit"),
        )
        if config.get("service_tier"):
            request["service_tier"] = config["service_tier"]
        if system:
            request["instructions"] = system
        return request

    def send(self, request: dict[str, Any]) -> Message:
        if self._client is None:
            import openai

            self._client = openai.OpenAI(api_key=os.environ[self.key_variable], max_retries=0, timeout=self.timeout)
        reply = self._client.responses.create(**request)
        data = reply.model_dump(exclude_none=True)
        reason = (data.get("incomplete_details") or {}).get("reason")
        messages = [item for item in data.get("output", []) if item.get("type") == "message"]
        refused = any(part.get("type") == "refusal" for item in messages for part in item.get("content", []))
        if refused or reason == "content_filter":
            stop = "refusal"
        elif data.get("status") == "completed":
            stop = "end"
        else:
            stop = "max_tokens" if reason == "max_output_tokens" else "other"
        usage = data["usage"]
        details = usage.get("input_tokens_details", {})
        return dict(
            text=reply.output_text,
            stop=stop,
            usage=_usage(
                usage["input_tokens"],
                details.get("cached_tokens", 0) or 0,
                details.get("cache_write_tokens", 0) or 0,
                usage["output_tokens"],
                usage.get("output_tokens_details", {}).get("reasoning_tokens"),
            ),
            native=data.get("output", []),
            id=data["id"],
            model=data["model"],
        )


class OpenRouter:
    """OpenRouter Chat Completions pinned to one provider; reasoning at a fixed effort, provider-default sampling."""

    name, key_variable = "openrouter", "OPENROUTER_API_KEY"
    base_url = "https://openrouter.ai/api/v1"

    def __init__(self, timeout: float = 600) -> None:
        self.timeout = timeout
        self._client: Any = None

    def build(
        self, config: dict[str, Any], turns: tuple[Turn, ...], image_id: str, system: str | None
    ) -> dict[str, Any]:
        image = dict(type="image_url", image_url=dict(url="data:image/png;base64," + placeholder(image_id)))
        messages: list[dict[str, Any]] = [dict(role="system", content=system)] if system else []
        for i, turn in enumerate(turns):
            if turn.role == USER:
                text = dict(type="text", text=turn.text)
                messages.append(dict(role="user", content=[image, text] if i == 0 else [text]))
            else:
                messages.append(copy.deepcopy(turn.native))
        return dict(
            model=config["model_id"],
            messages=messages,
            max_tokens=config["max_tokens"],
            reasoning=dict(effort=config["effort"]),
            provider=config["provider_routing"],
        )

    def send(self, request: dict[str, Any]) -> Message:
        if self._client is None:
            import openai

            self._client = openai.OpenAI(
                api_key=os.environ[self.key_variable], base_url=self.base_url, max_retries=0, timeout=self.timeout
            )
        body = copy.deepcopy(request)
        extra = dict(reasoning=body.pop("reasoning"), provider=body.pop("provider"))
        data = self._client.chat.completions.create(**body, extra_body=extra).model_dump(exclude_none=True)
        choice = data["choices"][0]
        message = choice["message"]
        native = dict(role="assistant", content=message.get("content") or "")
        if message.get("reasoning_details"):
            native["reasoning_details"] = message["reasoning_details"]
        usage = data.get("usage", {})
        details = usage.get("prompt_tokens_details") or {}
        stop = {"stop": "end", "length": "max_tokens", "content_filter": "refusal"}.get(
            choice.get("finish_reason"), "other"
        )
        return dict(
            text=message.get("content") or "",
            stop=stop,
            usage=_usage(
                usage.get("prompt_tokens", 0),
                details.get("cached_tokens", 0) or 0,
                details.get("cache_write_tokens", 0) or 0,
                usage.get("completion_tokens", 0),
                (usage.get("completion_tokens_details") or {}).get("reasoning_tokens"),
            ),
            native=native,
            id=data["id"],
            model=data["model"],
        )


PROVIDERS: dict[str, type] = {"anthropic": Anthropic, "openai": OpenAI, "openrouter": OpenRouter}


def canonical(request: dict[str, Any]) -> str:
    """Request as sorted-key JSON, the key under which a recorded response is looked up."""
    return json.dumps(request, sort_keys=True, ensure_ascii=False)


class ReplayMiss(KeyError):
    """A request was not found among the recorded ones."""

    def __init__(self, request: dict[str, Any]) -> None:
        super().__init__("request not recorded")
        self.request = request


class Replay:
    """Transport that answers from recorded (request, message) pairs and never touches the network."""

    def __init__(self, provider: Transport, records: Iterable[tuple[dict[str, Any], Message]]) -> None:
        self.provider = provider
        self.name, self.key_variable = provider.name, provider.key_variable
        self.records = {canonical(request): message for request, message in records}
        self.served = 0
        self.network_calls = 0

    def build(
        self, config: dict[str, Any], turns: tuple[Turn, ...], image_id: str, system: str | None
    ) -> dict[str, Any]:
        return self.provider.build(config, turns, image_id, system)

    def send(self, request: dict[str, Any]) -> Message:
        key = canonical(request)
        if key not in self.records:
            raise ReplayMiss(request)
        self.served += 1
        return copy.deepcopy(self.records[key])
