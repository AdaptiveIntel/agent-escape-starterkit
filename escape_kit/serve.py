"""Serve a practice room over HTTP, for an agent that is not built with this kit.

``escape serve`` opens one run of a room as a Model Context Protocol server on
``http://127.0.0.1:8765/mcp`` (Streamable HTTP). Any MCP client can play it: an
agent framework, a script, a program in another language. The rules are the
same as ``escape run``: there is one submission, and the room closes after it or
when the time is up. The one difference is the clock, which starts at the
client's first tool call (``escape run`` starts it when the run starts).

The room listens on this machine only. It has no login, so it is not something
to expose on a shared network.

The agent runs in its own process, so this side sees the tool calls and nothing
else: the report has no model calls, tokens or cost, and therefore no score.
Trace your agent's model calls with your own tooling.
"""

import socket
import threading
import time
from collections.abc import Callable
from datetime import UTC, datetime
from typing import Any

import uvicorn
from opentelemetry import trace
from rich.console import Console
from rich.padding import Padding
from rich.rule import Rule
from rich.text import Text

from . import config, report, tracefile, tracing
from .rooms import ROOMS, ToolEvent, create_room
from .runner import RunResult, _progress, _room_dict, describe_outcome
from .scoring import SCORING_MODE

__all__ = ["DEFAULT_PORT", "HOST", "serve"]

HOST = "127.0.0.1"
DEFAULT_PORT = 8765
#: Seconds of quiet after the run ends before the server leaves. The count restarts at every
#: request, so an agent that is still talking to the room (a replayed answer, one more call)
#: gets a proper reply, not a refused connection.
GRACE_S = 1.0
#: The server leaves this long after the run ended, however busy the agent still is.
LINGER_MAX_S = 5.0


class _Activity:
    """Wraps the room's web app and remembers when the agent last talked to it."""

    def __init__(self, app: Any) -> None:
        self.app = app
        self.last = time.monotonic()

    async def __call__(self, scope: Any, receive: Any, send: Any) -> None:
        if scope["type"] != "http":
            await self.app(scope, receive, send)
            return
        self.last = time.monotonic()
        try:
            await self.app(scope, receive, send)
        finally:
            self.last = time.monotonic()


def serve(
    room: str | None = None,
    *,
    port: int = DEFAULT_PORT,
    seed: int | None = None,
    time_limit_s: float | None = None,
    console: Console | None = None,
    save: bool = True,
    on_ready: Callable[[str], None] | None = None,
) -> RunResult:
    """Host one run of ``room`` over MCP and return the result when it is over.

    Blocks until an answer is submitted, the time runs out or Ctrl+C is
    pressed. ``on_ready`` is called with the MCP URL once the server accepts
    connections. ``port=0`` picks a free port.
    """
    config.load_env()
    con = console or report.console
    room_name = room or config.DEFAULT_ROOM
    started_at = datetime.now(UTC).isoformat(timespec="seconds").replace("+00:00", "Z")
    agent = {"name": "external agent", "path": None}
    model = {"name": "your own agent", "provider": "external", "offline": False}

    def refused(code: str, message: str, hint: str) -> RunResult:
        result = RunResult(
            run_id=tracefile.new_run_id("none"),
            started_at=started_at,
            room={"id": room_name, "number": "?", "title": "", "time_limit_s": 0, "budget_usd": 0},
            seed=seed or 0,
            agent=agent,
            model=model,
            external=True,
        )
        result.error = {"code": code, "message": message, "hint": hint}
        result.subline = message
        report.print_error(con, "COULD NOT START", message, hint)
        return result

    try:
        backend = create_room(room_name, seed, time_limit_s=time_limit_s)
    except KeyError:
        return refused(
            "unknown_room",
            f"There is no practice room called {room_name!r}.",
            f"Rooms in this kit: {', '.join(ROOMS)}.",
        )

    listener = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    listener.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
    try:
        listener.bind((HOST, port))
    except OSError as exc:
        listener.close()
        return refused(
            "port_in_use",
            f"Port {port} on {HOST} is not available ({exc.strerror or exc}).",
            f"Is another `escape serve` still running? Or pick another port: "
            f"{config.cmd('escape serve')} --port {port + 1}",
        )
    url = f"http://{HOST}:{listener.getsockname()[1]}/mcp"

    result = RunResult(
        run_id=tracefile.new_run_id(backend.info.id),
        started_at=started_at,
        room=_room_dict(backend),
        seed=backend.seed,
        agent=agent,
        model=model,
        external=True,
    )
    shown = 0

    def on_event(event: ToolEvent) -> None:
        nonlocal shown
        shown += 1
        step = {
            "kind": "tool",
            "n": shown,
            "name": event.name,
            "arguments": event.arguments,
            "result": event.result if event.ok else f"ERROR: {event.result}",
            "failed": not event.ok,
            "duration_ms": None,
        }
        con.print(report.step_line(step, con, show_args=True))

    backend.on_event = on_event
    app = _Activity(backend.mcp_server().streamable_http_app(host=HOST))
    server = uvicorn.Server(uvicorn.Config(app, log_config=None, lifespan="on"))
    thread = threading.Thread(
        target=server.run, kwargs={"sockets": [listener]}, daemon=True, name="escape-serve"
    )
    interrupted = False
    attributes = {
        tracing.SPAN_KIND: tracing.KIND_AGENT,
        tracing.AGENT_NAME: agent["name"],
        tracing.SESSION_ID: result.run_id,
        tracing.INPUT_VALUE: backend.briefing(),
        tracing.INPUT_MIME: tracing.MIME_TEXT,
        "escape.run_id": result.run_id,
        "escape.room_id": backend.info.id,
        "escape.seed": backend.seed,
        "escape.scoring_mode": SCORING_MODE,
        "escape.served": True,
    }
    with tracing.record_run(f"served {backend.info.id}", attributes) as (span, recorder):
        result.trace_id = f"{recorder.trace_id:032x}" if recorder.trace_id else None
        backend.trace_parent = trace.set_span_in_context(span)
        thread.start()
        try:
            while not server.started and thread.is_alive():
                time.sleep(0.01)
            if not thread.is_alive():
                raise RuntimeError("the HTTP server stopped while starting")
            _print_open(con, backend.info.number, backend.info.title, url, backend)
            if on_ready is not None:
                on_ready(url)
            while thread.is_alive() and not backend.closed:
                time.sleep(0.05)
            closed_at = time.monotonic()
            while thread.is_alive() and backend.closed:
                now = time.monotonic()
                quiet_for = now - max(closed_at, app.last)
                if quiet_for >= GRACE_S or now - closed_at >= LINGER_MAX_S:
                    break
                time.sleep(0.01)
        except KeyboardInterrupt:
            interrupted = True
        finally:
            server.should_exit = True
            thread.join(timeout=5)
            backend.trace_parent = None
        timed_out = backend.timed_out
        submission = backend.submission
        if submission is not None:
            result.outcome = "escaped" if submission.correct else "wrong_answer"
            result.answer = submission.answer
            result.elapsed_ms = submission.elapsed_ms
        else:
            result.elapsed_ms = backend.elapsed_ms
            result.outcome = "time_up" if timed_out else "no_answer"
        span.set_attributes(
            tracing.clean_attributes(
                {
                    tracing.OUTPUT_VALUE: result.outcome,
                    "escape.outcome": result.outcome,
                    "escape.correct": result.escaped,
                    "escape.elapsed_ms": result.elapsed_ms,
                    "escape.scoring_mode": SCORING_MODE,
                }
            )
        )
    spans = recorder.sorted()

    result.solution = backend.solution()
    result.tool_calls = len(backend.events)
    result.milestones = backend.milestones()
    describe_outcome(result)
    lines: list[str] = []
    if not backend.events:
        lines.append("No tool call reached the room.")
        if result.outcome == "no_answer":
            lines.append(f"Was your agent pointed at {url} ?")
    elif result.outcome == "wrong_answer" and submission is not None:
        lines.append(f"It submitted {submission.answer!r}. The code was {backend.solution()}.")
        why = backend.explain(submission.answer)
        if why:
            lines.append(why)
        elif missing := _progress(backend):
            lines.append(missing)
    elif result.outcome == "time_up":
        lines.append(
            f"The {backend.time_limit_s:g} seconds ran out after "
            f"{report.plural(len(backend.events), 'tool call')}."
        )
        if missing := _progress(backend):
            lines.append(missing)
    elif result.outcome == "no_answer":
        lines.append("The room was stopped before an answer was submitted.")
        if missing := _progress(backend):
            lines.append(missing)
    if interrupted and result.outcome == "no_answer":
        result.subline = "Stopped with Ctrl+C before an answer was submitted."
    result.diagnosis = lines
    if result.escaped:
        result.notes.append("No score: the room cannot see what your agent's model calls cost.")
    if backend.internal_errors:
        result.notes.append(
            "The room itself hit a bug (please report it): " + "; ".join(backend.internal_errors)
        )
    if save:
        json_path, html_path = tracefile.run_paths(result.run_id)
        result.trace = {
            "json": config.display_path(json_path),
            "html": config.display_path(html_path),
        }
        try:
            tracefile.save_run(result.as_dict(), spans)
        except OSError as exc:
            result.trace = {}
            result.notes.append(f"could not save the trace: {exc}")
    report.print_result(con, result.as_dict())
    return result


def _print_open(con: Console, number: int, title: str, url: str, backend) -> None:
    con.print()
    con.print(Rule(Text(f"ROOM {number} · {title} · open for one run", style="bold"), style="dim"))
    line = Text()
    line.append("MCP endpoint (Streamable HTTP)  ", style="dim")
    line.append(url, style="bold")
    con.print(line)
    con.print(
        Text(
            f"Point your agent's MCP client at that URL. The clock ({backend.time_limit_s:g} s) "
            "starts at its first tool call. One submission, then the room closes. "
            "Ctrl+C stops it.",
            style="dim",
        )
    )
    con.print()
    con.print(Text("Briefing (also sent as the MCP server's instructions):", style="dim"))
    con.print(Padding(Text(backend.briefing()), (0, 0, 0, 2)))
    con.print()
