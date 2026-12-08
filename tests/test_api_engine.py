"""API engine without the network: retry with backoff over recorded calls, and the image limits of the model configs."""

from __future__ import annotations

import socket

import pytest

from clickwise.data import Sample
from clickwise.engines import api
from clickwise.engines.api import APIEngine, ImageTooLarge, check_image, send_with_retry, transient
from clickwise.engines.transports import PROVIDERS, Replay, placeholder
from clickwise.methods import Pending, Session, get_method
from clickwise.models import get_model
from conftest import NetworkBlocked, load_fixture, write_png

RECORDED = load_fixture("golden_api.json")


class StatusError(Exception):
    def __init__(self, status_code: int) -> None:
        super().__init__(f"HTTP {status_code}")
        self.status_code = status_code


class APIConnectionError(Exception):
    """Same class name as the SDK's connection error."""


class Flaky(Replay):
    """Replay that fails the first sends with the given errors."""

    def __init__(self, replay: Replay, errors: list[Exception]) -> None:
        super().__init__(replay.provider, [])
        self.records, self.errors, self.attempts = replay.records, list(errors), 0

    def send(self, request):
        self.attempts += 1
        if self.errors:
            raise self.errors.pop(0)
        return super().send(request)


class Recording:
    """Live-path transport that records the materialized request and answers with a fixed message."""

    def __init__(self, provider) -> None:
        self.provider, self.name, self.key_variable = provider, provider.name, provider.key_variable
        self.sent: list[dict] = []

    def build(self, config, turns, image_id, system):
        return self.provider.build(config, turns, image_id, system)

    def send(self, request):
        self.sent.append(request)
        usage = dict(input=10, cache_read=0, cache_write=0, output=2, reasoning=None)
        return dict(text="[5,5]", stop="end", usage=usage, native={"role": "assistant", "content": "[5,5]"})


@pytest.fixture
def sleeps(monkeypatch: pytest.MonkeyPatch) -> list[float]:
    waited: list[float] = []
    monkeypatch.setattr(api.time, "sleep", waited.append)
    return waited


def replay_decision(record: dict, transport, tmp_path, **engine_options):
    model, method = get_model(record["model"]), get_method(record["method"])
    sample = Sample(image=write_png(tmp_path / "screen.png"), **record["sample"])
    engine, responses, decision = APIEngine(model, transport=transport, **engine_options), {}, None
    while decision is None:
        try:
            decision = method(Session(model, sample, responses))
        except Pending as pending:
            (responses[pending.request.key(model.name)],) = engine.generate([pending.request])
    return decision


def replay_of(record: dict) -> Replay:
    provider = PROVIDERS[get_model(record["model"]).spec.api["provider"]]()
    return Replay(provider, [(c["request"], c["message"]) for c in record["calls"]])


def test_sockets_are_blocked_in_tests():
    with pytest.raises(NetworkBlocked):
        socket.create_connection(("192.0.2.1", 443), timeout=1)


@pytest.mark.parametrize("record", RECORDED, ids=[f"{r['model']}:{r['method']}" for r in RECORDED])
def test_transient_errors_are_retried_and_the_decision_is_unchanged(record, tmp_path, sleeps):
    transport = Flaky(replay_of(record), [StatusError(429), StatusError(503), APIConnectionError("reset")])
    decision = replay_decision(record, transport, tmp_path)
    expected = record["decision"]
    assert (decision.kind, decision.judge) == (expected["decision"], expected["judge"])
    assert (list(decision.point) if decision.point else None) == expected["point"]
    assert transport.served == len(record["calls"]) and transport.network_calls == 0
    assert transport.attempts == len(record["calls"]) + 3 and sleeps == [2.0, 4.0, 8.0]


def test_a_request_error_is_not_retried(tmp_path, sleeps):
    transport = Flaky(replay_of(RECORDED[0]), [StatusError(400)])
    with pytest.raises(StatusError):
        replay_decision(RECORDED[0], transport, tmp_path)
    assert transport.attempts == 1 and sleeps == []


def test_retries_are_bounded(tmp_path, sleeps):
    transport = Flaky(replay_of(RECORDED[0]), [StatusError(500)] * 10)
    with pytest.raises(StatusError):
        replay_decision(RECORDED[0], transport, tmp_path, attempts=4)
    assert transport.attempts == 4 and sleeps == [2.0, 4.0, 8.0]


def test_backoff_is_capped(sleeps):
    errors = [TimeoutError()] * 9

    def send(request):
        if errors:
            raise errors.pop()
        return {"ok": True}

    assert send_with_retry(send, {}, attempts=10, delay=1.0, max_delay=30.0) == {"ok": True}
    assert sleeps == [1.0, 2.0, 4.0, 8.0, 16.0, 30.0, 30.0, 30.0, 30.0]
    assert transient(StatusError(529)) and transient(ConnectionResetError()) and not transient(ValueError())


def test_image_limits_come_from_the_model_config(tmp_path):
    sol, glm = get_model("gpt-6.1-sol").spec.api["image_limit"], get_model("glm-5.3-flash").spec.api["image_limit"]
    check_image(sol, 6000, 1700)
    with pytest.raises(ImageTooLarge, match="long_edge"):
        check_image(sol, 6016, 1000)
    with pytest.raises(ImageTooLarge, match="pixels"):
        check_image(sol, 4000, 3000)
    with pytest.raises(ImageTooLarge, match="bytes"):
        check_image(glm, 1920, 1080, 5_000_001)
    check_image(glm, 1920, 1080, 5_000_000)


@pytest.mark.parametrize("name", ["gpt-6.1-sol", "glm-5.3-flash"])
def test_an_oversized_screenshot_is_never_sent(name, tmp_path):
    model = get_model(name)
    sample = Sample("big", "Open it.", write_png(tmp_path / "screen.png"), 6016, 3384, "actionable")
    with pytest.raises(Pending) as pending:
        get_method("grounding-with-conditions")(Session(model, sample, {}))
    transport = Recording(PROVIDERS[model.spec.api["provider"]]())
    with pytest.raises(ImageTooLarge):
        APIEngine(model, transport=transport).generate([pending.value.request])
    assert transport.sent == []


def test_the_live_path_checks_the_png_bytes_and_sends_the_image(tmp_path):
    model = get_model("glm-5.3-flash")
    sample = Sample("small", "Open it.", write_png(tmp_path / "screen.png"), 1920, 1080, "actionable")
    with pytest.raises(Pending) as pending:
        get_method("grounding-with-conditions")(Session(model, sample, {}))
    request = pending.value.request
    transport = Recording(PROVIDERS["openrouter"]())
    engine = APIEngine(model, transport=transport)
    (response,) = engine.generate([request])
    assert response.text == "[5,5]" and len(transport.sent) == 1
    assert placeholder(api.image_id(request)) not in str(transport.sent[0])
    assert placeholder(api.image_id(request)) in str(engine.sent[0])
    engine.limit = {"bytes": 10}
    with pytest.raises(ImageTooLarge, match="bytes"):
        engine.generate([request])
    assert len(transport.sent) == 1
