"""Method registry and the session a method runs in.

A method is a function `(session, method) -> Decision` composed of the call steps in `clickwise.methods.steps`.
"""

from __future__ import annotations

from collections.abc import Callable, MutableMapping
from dataclasses import dataclass, field
from typing import Any

from ..data import Sample
from ..engines.base import Request, Response
from ..geometry import Geometry, Point
from ..models.base import Model
from ..prompts import Slots
from ..readout import CLICK, INVALID, REFUSE, Readout


class Pending(Exception):
    """A method asked for a call whose response is not available yet."""

    def __init__(self, request: Request) -> None:
        super().__init__(request.stage)
        self.request = request


@dataclass(frozen=True)
class Call:
    """One call of a decision: request, response, and the readout of a grounding-format output."""

    request: Request
    response: Response
    readout: Readout | None = None

    @property
    def answer(self) -> Readout:
        """Readout of a grounding-format call."""
        if self.readout is None:
            raise ValueError(f"call {self.request.stage!r} has no grounding-format output")
        return self.readout


@dataclass(frozen=True)
class Decision:
    """Final answer of a method for one sample."""

    kind: str
    point: Point | None = None
    proposed: Point | None = None
    judge: str | None = None
    margin: float | None = None
    calls: tuple[Call, ...] = ()
    info: dict[str, Any] = field(default_factory=dict)


SlotHook = Callable[["Session", str], Slots]
RequestHook = Callable[["Session", Request], Request]


class Session:
    """One sample under one model: builds requests, returns cached responses, records the calls of a decision.

    Two hooks let an experiment change calls without touching the methods: `slots(session, stage)` adds text to
    a call (e.g. feedback on earlier clicks), `edit_request(session, request)` may replace a request (e.g. a
    marked screenshot).
    """

    def __init__(
        self,
        model: Model,
        sample: Sample,
        responses: MutableMapping[str, Response],
        *,
        geometry: Geometry | None = None,
        slots: SlotHook | None = None,
        edit_request: RequestHook | None = None,
    ) -> None:
        self.model = model
        self.sample = sample
        self.responses = responses
        self.geometry = geometry or model.geometry(sample.width, sample.height)
        self._slots = slots
        self.edit_request = edit_request
        self.calls: list[Call] = []

    def slots(self, stage: str) -> Slots:
        """Extra text of an experiment for a call; empty in the main protocol."""
        return self._slots(self, stage) if self._slots else Slots()

    def call(self, request: Request, *, read: bool = False) -> Call:
        """Return the call for a request, or raise `Pending` if it has not been generated."""
        if self.edit_request is not None:
            request = self.edit_request(self, request)
        response = self.responses.get(request.key(self.model.name))
        if response is None:
            raise Pending(request)
        readout = None
        if read:
            refused = response.stop_reason == "refusal"
            readout = (
                Readout(INVALID, detail="provider refusal")
                if refused
                else self.model.readout(response.text, request.geometry)
            )
        call = Call(request, response, readout)
        self.calls.append(call)
        return call

    def decide(self, kind: str, point: Point | None = None, **fields: Any) -> Decision:
        """Close the decision with every call made so far."""
        return Decision(kind, point if kind == CLICK else None, calls=tuple(self.calls), **fields)

    def from_readout(self, readout: Readout, **fields: Any) -> Decision:
        """Close the decision with the answer of a grounding-format call."""
        return self.decide(readout.kind, readout.point, **fields)

    def refuse(self, **fields: Any) -> Decision:
        """Close the decision with a refusal."""
        return self.decide(REFUSE, **fields)


MethodFn = Callable[[Session, "Method"], Decision]


@dataclass(frozen=True)
class Method:
    """A registered method. `conditions` says whether its prompts state the actionability conditions."""

    name: str
    paper_name: str
    conditions: bool
    fn: MethodFn

    def __call__(self, session: Session) -> Decision:
        return self.fn(session, self)


_METHODS: dict[str, Method] = {}


def register_method(name: str, paper_name: str, *, conditions: bool) -> Callable[[MethodFn], MethodFn]:
    """Register a method under its public name. One function may be registered with and without conditions."""

    def decorator(fn: MethodFn) -> MethodFn:
        if name in _METHODS:
            raise ValueError(f"method {name!r} is already registered")
        _METHODS[name] = Method(name, paper_name, conditions, fn)
        return fn

    return decorator


def get_method(name: str) -> Method:
    """Return the registered method of this name."""
    if name not in _METHODS:
        raise KeyError(f"unknown method {name!r}; available: {', '.join(list_methods())}")
    return _METHODS[name]


def list_methods() -> list[str]:
    """Names of all registered methods, in registration order."""
    return list(_METHODS)
