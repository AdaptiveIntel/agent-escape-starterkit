"""What every practice room shares: a clock, one final submission, and an MCP server.

A room is a small Python class. Its tools are ordinary methods marked with
:func:`tool`; the docstring of each one is the description the model reads.
:meth:`PracticeRoom.mcp_server` publishes them over the Model Context Protocol,
which is how an agent discovers and calls them, here and at a live event.

The rules are the ones a live event uses:

* the clock starts when the run starts and never pauses;
* there is exactly **one** submission. The first answer is final; sending the
  same answer again returns the same verdict, and a different answer is refused
  with ``answer_conflict``;
* after the submission or the deadline the room is closed and every tool says so.

Tool failures a model can do something about are raised as ``ToolError`` with a
short code first (``room_closed: ...``), so the model reads them as text.
"""

import contextlib
import functools
import inspect
import random
import secrets
import threading
import time
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Annotated, Any, ClassVar

from mcp.server.mcpserver import MCPServer
from mcp.server.mcpserver.exceptions import ToolError
from pydantic import Field

__all__ = ["Move", "PracticeRoom", "RoomInfo", "Submission", "ToolError", "ToolEvent", "tool"]


@dataclass(frozen=True, slots=True)
class RoomInfo:
    """The facts about a room that never change from run to run."""

    id: str
    number: int
    title: str
    time_limit_s: int
    budget_usd: float


@dataclass(frozen=True, slots=True)
class Submission:
    answer: str
    correct: bool
    elapsed_ms: int


@dataclass(frozen=True, slots=True)
class ToolEvent:
    """One tool call as the room saw it."""

    name: str
    arguments: dict[str, Any]
    at_ms: int
    ok: bool
    result: str


@dataclass(frozen=True, slots=True)
class Move:
    """One step of a room's walkthrough, played by the offline stand-in.

    ``arguments`` is a dict, or a function of the tool results so far, for a
    step that has to read something out of the room first (the stand-in never
    looks at the room's secret).
    """

    thought: str
    tool: str
    arguments: dict[str, Any] | Callable[[list[str]], dict[str, Any] | None] = field(
        default_factory=dict
    )


def tool(fn: Callable[..., str]) -> Callable[..., str]:
    """Mark a room method as a tool the agent can call.

    The wrapper starts the clock, refuses the call when the room is closed,
    serialises concurrent calls and records the call in ``room.events``.
    """

    @functools.wraps(fn)
    def wrapper(self: "PracticeRoom", *args: Any, **kwargs: Any) -> str:
        return self._run_tool(fn, args, kwargs)

    wrapper.__room_tool__ = True  # type: ignore[attr-defined]
    return wrapper


def normalize_answer(answer: str) -> str:
    """Trim, collapse whitespace, drop one leading ``ANSWER:`` and ignore case."""
    text = " ".join(str(answer).split())
    if text.upper().startswith("ANSWER:"):
        text = text[len("ANSWER:") :].strip()
    return text.casefold()


class PracticeRoom:
    """One run of one room. Create a new instance for every run."""

    info: ClassVar[RoomInfo]
    #: The description of ``submit_answer`` the model reads; rooms say what to submit.
    submit_description: ClassVar[str] = (
        "Submit your final answer for this room. You get ONE submission: "
        "the first answer is final, right or wrong."
    )

    def __init__(
        self,
        seed: int | None = None,
        *,
        time_limit_s: float | None = None,
        budget_usd: float | None = None,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        #: Replays the same room: ``escape run --seed N``.
        self.seed = secrets.randbits(32) if seed is None else int(seed)
        self.rng = random.Random(self.seed)
        self.time_limit_s = float(time_limit_s if time_limit_s else self.info.time_limit_s)
        self.budget_usd = float(self.info.budget_usd if budget_usd is None else budget_usd)
        self.started_at: float | None = None
        self.submission: Submission | None = None
        self.events: list[ToolEvent] = []
        #: Bugs in the room itself (never the agent's fault); shown in the run report.
        self.internal_errors: list[str] = []
        #: Called with each :class:`ToolEvent` as it happens (``escape serve`` prints them).
        self.on_event: Callable[[ToolEvent], None] | None = None
        #: An OpenTelemetry context. When set, the room records a ``TOOL`` span for every
        #: call under it. ``escape run`` leaves it unset: there the agent side records them.
        self.trace_parent: Any | None = None
        self._clock = clock
        self._lock = threading.RLock()

    # -- for room authors ----------------------------------------------------------------------

    def briefing(self) -> str:
        """What the agent is told before it starts (also the MCP server's ``instructions``)."""
        raise NotImplementedError

    def grade(self, answer: str) -> bool:
        raise NotImplementedError

    def solution(self) -> str:
        """The correct answer, revealed in the report once the run is over."""
        raise NotImplementedError

    def same_answer(self, first: str, second: str) -> bool:
        """Whether two submissions count as the same answer (a replay, not a conflict)."""
        return normalize_answer(first) == normalize_answer(second)

    def explain(self, answer: str) -> str | None:
        """A sentence about *why* a wrong answer is wrong, when the room can tell."""
        return None

    def milestones(self) -> list[tuple[str, bool]]:
        """How far the agent got: ``(what, done)`` in the order a solver would do them."""
        return []

    def walkthrough(self) -> list[Move]:
        """The moves the offline stand-in plays in this room."""
        return []

    # -- clock ---------------------------------------------------------------------------------

    def start(self) -> None:
        """Start the clock. Later calls change nothing."""
        with self._lock:
            if self.started_at is None:
                self.started_at = self._clock()

    @property
    def elapsed_ms(self) -> int:
        if self.started_at is None:
            return 0
        return int((self._clock() - self.started_at) * 1000)

    @property
    def time_left(self) -> float:
        """Seconds until the deadline (the full limit before the clock starts)."""
        return max(0.0, self.time_limit_s - self.elapsed_ms / 1000.0)

    @property
    def deadline(self) -> float | None:
        """The deadline as a ``time.monotonic()``-style value, once the clock runs."""
        return None if self.started_at is None else self.started_at + self.time_limit_s

    @property
    def timed_out(self) -> bool:
        return (
            self.submission is None
            and self.started_at is not None
            and self._clock() - self.started_at >= self.time_limit_s
        )

    @property
    def closed(self) -> bool:
        """True once an answer was submitted or the time ran out."""
        return self.submission is not None or self.timed_out

    # -- tools ---------------------------------------------------------------------------------

    def _run_tool(
        self, fn: Callable[..., str], args: tuple[Any, ...], kwargs: dict[str, Any]
    ) -> str:
        name = fn.__name__
        try:
            bound = inspect.signature(fn).bind(self, *args, **kwargs)
            arguments = {k: v for k, v in bound.arguments.items() if k != "self"}
        except TypeError:
            arguments = dict(kwargs)
        if self.trace_parent is None:
            return self._guarded(fn, name, arguments, args, kwargs)

        # `escape serve`: the agent lives in another process, so the room records the call.
        from .. import tracing

        attributes = {
            tracing.SPAN_KIND: tracing.KIND_TOOL,
            tracing.TOOL_NAME: name,
            tracing.TOOL_PARAMETERS: tracing.to_json(arguments),
            tracing.INPUT_VALUE: tracing.to_json(arguments),
            tracing.INPUT_MIME: tracing.MIME_JSON,
        }
        with tracing.tracer().start_as_current_span(
            name, context=self.trace_parent, attributes=tracing.clean_attributes(attributes)
        ) as span:
            try:
                result = self._guarded(fn, name, arguments, args, kwargs)
            except ToolError as exc:
                result = f"ERROR: {exc}"
                tracing.mark_error(span, result)
                span.set_attribute(tracing.OUTPUT_VALUE, tracing.clip(result))
                raise
            span.set_attribute(tracing.OUTPUT_VALUE, tracing.clip(result))
            return result

    def _guarded(
        self,
        fn: Callable[..., str],
        name: str,
        arguments: dict[str, Any],
        args: tuple[Any, ...],
        kwargs: dict[str, Any],
    ) -> str:
        with self._lock:
            self.start()
            at_ms = self.elapsed_ms
            try:
                if name != "submit_answer":
                    self._refuse_if_closed()
                result = fn(self, *args, **kwargs)
            except ToolError as exc:
                self._record(ToolEvent(name, arguments, at_ms, False, str(exc)))
                raise
            except Exception as exc:  # a bug in the room must reach the report, not the model
                detail = f"{name}: {type(exc).__name__}: {exc}"
                self.internal_errors.append(detail)
                self._record(ToolEvent(name, arguments, at_ms, False, f"internal_error: {detail}"))
                raise ToolError(
                    "internal_error: the room hit a bug handling this call. Try something else."
                ) from exc
            self._record(ToolEvent(name, arguments, at_ms, True, result))
            return result

    def _refuse_if_closed(self) -> None:
        if self.submission is not None:
            raise ToolError("room_closed: an answer was already submitted. This run is over.")
        if self.timed_out:
            raise ToolError(
                f"time_up: the {self.time_limit_s:g} second time limit has passed. "
                "This run is over."
            )

    def _record(self, event: ToolEvent) -> None:
        self.events.append(event)
        if self.on_event is not None:
            with contextlib.suppress(Exception):  # a display problem must never break a tool call
                self.on_event(event)

    @tool
    def submit_answer(self, answer: Annotated[str, Field(description="Your final answer.")]) -> str:
        """Submit your final answer for this room."""
        answer = str(answer)
        if self.submission is not None:
            if self.same_answer(self.submission.answer, answer):
                return self._verdict(self.submission)  # the same answer again: same verdict
            raise ToolError(
                f"answer_conflict: you already submitted {self.submission.answer!r}. "
                "The first submission is final."
            )
        if self.timed_out:
            raise ToolError(
                f"time_up: the {self.time_limit_s:g} second time limit has passed. "
                "Nothing can be submitted any more."
            )
        self.submission = Submission(answer, bool(self.grade(answer)), self.elapsed_ms)
        return self._verdict(self.submission)

    def _verdict(self, submission: Submission) -> str:
        if submission.correct:
            return "CORRECT. You escaped the room. This run is over."
        return "WRONG. The room stays locked. This run is over: the first submission is final."

    def tool_methods(self) -> list[tuple[str, Callable[..., str]]]:
        """``(name, bound method)`` for every tool: the room's own first, ``submit_answer`` last."""
        found: dict[str, Callable[..., str]] = {}
        for klass in type(self).__mro__:
            for name, member in vars(klass).items():
                if getattr(member, "__room_tool__", False) and name not in found:
                    found[name] = getattr(self, name)
        return list(found.items())

    def mcp_server(self) -> MCPServer:
        """An MCP server that exposes this run's tools; the briefing is its ``instructions``."""
        from .. import __version__

        server = MCPServer(
            name=f"agent-escape-{self.info.id}",
            title=f"Agent Escape: Room {self.info.number}, {self.info.title}",
            instructions=self.briefing(),
            version=__version__,
            log_level=None,
        )
        for name, method in self.tool_methods():
            description = self.submit_description if name == "submit_answer" else None
            server.add_tool(method, name=name, description=description)
        return server
