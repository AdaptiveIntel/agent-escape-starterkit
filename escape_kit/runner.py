"""Run an agent in a practice room and say what happened.

An agent is a function that takes the room and the model::

    def escape(room, model):
        ...

:func:`run` puts it in a room, starts the clock, watches every model call and
tool call, grades the outcome and writes the trace. :func:`play` does the same
and then exits, for the ``if __name__ == "__main__":`` line of an agent file.

A run never ends in a stack trace for something the kit can foresee. A missing
key, a rejected key, a model that is down, a deadline, a wrong answer: each
becomes a plain explanation and a next step. Only a bug in the agent's own code
prints a traceback, and that one is trimmed to the agent's file.
"""

import contextlib
import importlib.util
import inspect
import re
import sys
import traceback
from collections.abc import Callable
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, NoReturn

from rich.console import Console
from rich.text import Text

from . import config, report, tracefile, tracing
from .model import ChatModel, Model, ModelError, RunStopped
from .offline import OfflineModel
from .room import Room
from .rooms import ROOMS, PracticeRoom, create_room
from .scoring import SCORING_MODE, compute_score

__all__ = [
    "AgentLoadError",
    "RunResult",
    "describe_outcome",
    "find_todos",
    "load_agent",
    "play",
    "run",
]

Agent = Callable[[Room, ChatModel], Any]

#: A run is stopped after this many model calls, whatever the agent's own loop does.
MAX_MODEL_CALLS = 60
#: ...and after this many tool calls: a room needs a handful, a loop that spins makes thousands.
MAX_TOOL_CALLS = 200
#: A closed room still answers this many calls (with an error) before the run is ended.
MAX_CALLS_AFTER_CLOSE = 25
#: The hard cost cap is this many times the room's budget (a live event's rule).
COST_CAP_FACTOR = 2.0

EXIT_ESCAPED, EXIT_LOCKED, EXIT_COULD_NOT_RUN = 0, 1, 2

_TODO = re.compile(r"#\s*TODO\b:?\s*(.*)")


class AgentLoadError(Exception):
    """The agent file could not be loaded. ``message`` and ``hint`` are ready to print."""

    def __init__(self, message: str, hint: str | None = None) -> None:
        super().__init__(message)
        self.message = message
        self.hint = hint


@dataclass(slots=True)
class RunResult:
    """Everything about one finished run. ``as_dict()`` is what gets saved."""

    run_id: str
    started_at: str
    room: dict[str, Any]
    seed: int
    agent: dict[str, Any]
    model: dict[str, Any]
    #: ``escaped`` | ``wrong_answer`` | ``no_answer`` | ``time_up`` | ``error``
    outcome: str = "error"
    headline: str = "COULD NOT RUN"
    subline: str = ""
    tone: str = "warn"
    answer: str | None = None
    solution: str | None = None
    elapsed_ms: int = 0
    model_calls: int = 0
    tool_calls: int = 0
    prompt_tokens: int = 0
    completion_tokens: int = 0
    cost_usd: float | None = None
    score: dict[str, Any] | None = None
    error: dict[str, Any] | None = None
    diagnosis: list[str] = field(default_factory=list)
    milestones: list[tuple[str, bool]] = field(default_factory=list)
    next_steps: list[str] = field(default_factory=list)
    todos: list[dict[str, Any]] = field(default_factory=list)
    notes: list[str] = field(default_factory=list)
    trace_id: str | None = None
    trace: dict[str, str] = field(default_factory=dict)
    #: True for ``escape serve``: the agent ran in another process, so the room saw its tool
    #: calls and nothing else (no model calls, no tokens, no cost).
    external: bool = False

    @property
    def escaped(self) -> bool:
        return self.outcome == "escaped"

    @property
    def exit_code(self) -> int:
        if self.escaped:
            return EXIT_ESCAPED
        return EXIT_COULD_NOT_RUN if self.outcome == "error" else EXIT_LOCKED

    def as_dict(self) -> dict[str, Any]:
        return {
            "run_id": self.run_id,
            "started_at": self.started_at,
            "room": self.room,
            "seed": self.seed,
            "agent": self.agent,
            "model": self.model,
            "outcome": self.outcome,
            "escaped": self.escaped,
            "headline": self.headline,
            "subline": self.subline,
            "tone": self.tone,
            "answer": self.answer,
            "solution": self.solution,
            "elapsed_ms": self.elapsed_ms,
            "model_calls": self.model_calls,
            "tool_calls": self.tool_calls,
            "prompt_tokens": self.prompt_tokens,
            "completion_tokens": self.completion_tokens,
            "cost_usd": self.cost_usd,
            "score": self.score,
            "scoring_mode": SCORING_MODE,
            "error": self.error,
            "diagnosis": self.diagnosis,
            "milestones": [list(m) for m in self.milestones],
            "next_steps": self.next_steps,
            "todos": self.todos,
            "notes": self.notes,
            "trace_id": self.trace_id,
            "trace": self.trace,
            "external": self.external,
        }


# -- loading an agent ------------------------------------------------------------------------


def find_todos(path: Path | None, limit: int = 3) -> list[dict[str, Any]]:
    """``# TODO`` comments in the agent file: where the run report points when it is stuck."""
    if path is None or not path.is_file():
        return []
    todos: list[dict[str, Any]] = []
    try:
        lines = path.read_text(encoding="utf-8").splitlines()
    except (OSError, UnicodeDecodeError):
        return []
    for number, line in enumerate(lines, start=1):
        match = _TODO.search(line)
        if match:
            todos.append(
                {"path": config.display_path(path), "line": number, "text": match.group(1).strip()}
            )
            if len(todos) >= limit:
                break
    return todos


def _own_frames(exc: BaseException, path: Path | None) -> str:
    """The traceback, trimmed to the frames in the agent's own file when there are any."""
    frames = traceback.extract_tb(exc.__traceback__)
    if path is not None:
        own = [f for f in frames if Path(f.filename).resolve() == path.resolve()]
        frames = traceback.StackSummary.from_list(own) if own else frames
    lines = traceback.format_list(frames) + traceback.format_exception_only(type(exc), exc)
    return "".join(lines).rstrip()


def load_agent(path: str | Path) -> Agent:
    """Import an agent file and return its ``escape(room, model)`` function.

    Raises :class:`AgentLoadError` with a readable message for a missing file,
    a syntax error, an import-time crash or a missing ``escape`` function.
    """
    file = Path(path)
    shown = config.display_path(file)
    if not file.is_file():
        raise AgentLoadError(
            f"There is no agent file at {shown}.",
            f"The starter agent is {config.DEFAULT_AGENT}. "
            f"Run `{config.cmd('escape run')}` from the kit folder.",
        )
    module_name = f"escape_agent_{re.sub(r'[^0-9A-Za-z_]', '_', file.stem)}"
    spec = importlib.util.spec_from_file_location(module_name, file)
    if spec is None or spec.loader is None:
        raise AgentLoadError(f"{shown} is not a Python file the kit can load.")
    module = importlib.util.module_from_spec(spec)
    folder = str(file.resolve().parent)
    if folder not in sys.path:
        sys.path.insert(0, folder)  # so an agent can import helpers that sit next to it
    try:
        spec.loader.exec_module(module)
    except SyntaxError as exc:
        where = f"{config.display_path(exc.filename or file)}, line {exc.lineno}"
        source = (exc.text or "").rstrip()
        detail = f"\n\n    {source.strip()}" if source.strip() else ""
        raise AgentLoadError(
            f"Python cannot read {where}: {exc.msg}.{detail}",
            "Fix that line and run again. A missing quote or bracket is the usual cause "
            '(a text block starts and ends with three quotes: """).',
        ) from exc
    except Exception as exc:
        raise AgentLoadError(
            f"{shown} crashed while loading:\n\n{_own_frames(exc, file)}",
            "This happened before the run started, so it is in the top-level code of the file.",
        ) from exc
    agent = getattr(module, "escape", None)
    if not callable(agent):
        raise AgentLoadError(
            f"{shown} has no function called `escape`.",
            "An agent file defines:  def escape(room, model): ...",
        )
    return agent


def _signature_problem(agent: Any) -> str | None:
    """Why ``agent(room, model)`` cannot work, if a look at its signature already shows it."""
    name = getattr(agent, "__name__", "the agent")
    if not callable(agent):
        return f"The agent has to be a function, and this is a {type(agent).__name__}."
    try:
        signature = inspect.signature(agent)
    except (TypeError, ValueError):
        return None  # no signature to look at; the call itself will tell
    try:
        signature.bind(None, None)
    except TypeError:
        return f"`{name}{signature}` cannot be called with the room and the model."
    return None


def _agent_file(agent: Agent, given: str | Path | None) -> Path | None:
    if given is not None:
        return Path(given)
    try:
        source = inspect.getsourcefile(inspect.unwrap(agent))
    except TypeError:
        return None
    return Path(source) if source else None


# -- explaining a run ------------------------------------------------------------------------


def _progress(backend: PracticeRoom) -> str | None:
    """The first thing a solver would have done that this run did not."""
    for label, done in backend.milestones()[:-1]:
        if not done:
            return f"It never {label}."
    return None


def _diagnose(outcome: str, backend: PracticeRoom, model: ChatModel) -> list[str]:
    """Plain sentences about why the run ended the way it did."""
    if outcome in ("escaped", "error"):
        return []
    lines: list[str] = []
    last = model.last_reply
    said = report.shorten(last.text, 160) if last is not None and last.text.strip() else ""
    explored = [event for event in backend.events if event.name != "submit_answer"]
    submission = backend.submission

    if model.calls == 0 and not backend.events:
        return ["The agent never called the model, so nothing happened in the room."]
    if not backend.events:
        lines.append(
            f"The model was called {report.times(model.calls)} and never asked for a tool."
        )
        if said:
            lines.append(f'It answered from memory: "{said}"')
        lines.append(
            "Everything about this room is behind its tools, so an answer without them is a guess."
        )
        return lines

    if outcome == "wrong_answer" and submission is not None:
        lines.append(f"It submitted {submission.answer!r}. The code was {backend.solution()}.")
        why = backend.explain(submission.answer)
        if why:
            lines.append(why)
        if not explored:
            lines.append("It submitted without looking at anything first, so that was a guess.")
        elif (missing := _progress(backend)) and not why:
            lines.append(missing)
    elif outcome == "no_answer":
        if last is not None and last.tool_calls:
            lines.append(
                f"The agent stopped after {report.plural(model.calls, 'model call')} while the "
                "model was still asking for tools. If the agent loop has a step limit "
                "(MAX_STEPS), it ran out."
            )
        else:
            lines.append(
                "The model stopped asking for tools and answered in plain text. "
                "Nothing counts until submit_answer is called."
            )
            if said:
                lines.append(f'Its last words: "{said}"')
        if missing := _progress(backend):
            lines.append(missing)
    elif outcome == "time_up":
        lines.append(
            f"The {backend.time_limit_s:g} seconds ran out after "
            f"{report.plural(model.calls, 'model call')} and "
            f"{report.plural(len(backend.events), 'tool call')}."
        )
        if missing := _progress(backend):
            lines.append(missing)
    return lines


def _next_steps(result: RunResult) -> list[str]:
    steps: list[str] = []
    if result.escaped:
        for todo in result.todos:
            steps.append(
                f"Tidy up: the TODO at {todo['path']}:{todo['line']} is still there. "
                "Delete the comment once you are happy with your instructions."
            )
        steps.append(f"See how it got out, step by step: {config.cmd('escape trace')}")
        if result.model.get("offline"):
            steps.append(
                "That was the stand-in. For the real thing, put your key in .env and run "
                "again without --offline."
            )
        elif not result.external:
            steps.append(
                "Beat your score: fewer steps, sharper instructions, or another model "
                "(ESCAPE_MODEL)."
            )
        return steps
    if result.outcome == "error":
        if result.model_calls or result.tool_calls:
            steps.append(f"See what happened before it stopped: {config.cmd('escape trace')}")
        return steps
    for todo in result.todos:
        text = f" It says: {todo['text']}" if todo["text"] else ""
        steps.append(f"Fix the TODO at {todo['path']}:{todo['line']}.{text}")
    steps.append(f"See exactly what the model saw and said: {config.cmd('escape trace')}")
    return steps


def describe_outcome(result: RunResult) -> None:
    """Fill in the headline, the one-line summary and the colour for the run's outcome."""
    if result.escaped:
        result.headline, result.tone = "ESCAPED", "good"
        result.subline = f"The code {result.answer} is correct. The door is open."
    elif result.outcome == "wrong_answer":
        result.headline, result.tone = "STILL LOCKED", "bad"
        result.subline = "The agent submitted the wrong code."
    elif result.outcome == "no_answer":
        result.headline, result.tone = "STILL LOCKED", "bad"
        result.subline = "The agent finished without submitting an answer."
    elif result.outcome == "time_up":
        result.headline, result.tone = "STILL LOCKED", "bad"
        result.subline = "Time ran out before the agent submitted an answer."
    elif result.model_calls == 0 and result.tool_calls == 0:
        result.headline, result.tone = "COULD NOT RUN", "warn"
        result.subline = "The run stopped before the agent could make its first move."
    else:
        result.headline, result.tone = "COULD NOT FINISH", "warn"
        result.subline = "The run stopped before the agent could finish."


# -- the run ---------------------------------------------------------------------------------


def _room_dict(backend: PracticeRoom) -> dict[str, Any]:
    info = backend.info
    return {
        "id": info.id,
        "number": info.number,
        "title": info.title,
        "time_limit_s": backend.time_limit_s,
        "budget_usd": backend.budget_usd,
    }


def _refused(
    con: Console, title: str, message: str, hint: str | None, result: RunResult
) -> RunResult:
    result.error = {"code": title, "message": message, "hint": hint}
    result.subline = message
    report.print_error(con, "COULD NOT RUN", message, hint)
    return result


def run(
    agent: Agent,
    *,
    room: str | None = None,
    model: str | ChatModel | None = None,
    offline: bool | None = None,
    seed: int | None = None,
    time_limit_s: float | None = None,
    agent_path: str | Path | None = None,
    console: Console | None = None,
    save: bool = True,
) -> RunResult:
    """Run ``agent(room, model)`` once in a practice room and return the :class:`RunResult`.

    ``room`` is a room id (default ``room_1``). ``model`` is a model id or a
    ready :class:`~escape_kit.ChatModel` (default ``ESCAPE_MODEL``).
    ``offline=True`` uses the stand-in and needs no key.
    ``seed`` replays the same room. Nothing is raised for a failed run: look at
    ``result.outcome`` and ``result.exit_code``.
    """
    config.load_env()
    con = console or report.console
    room_name = room or config.DEFAULT_ROOM
    if offline is None:
        offline = config.flag("ESCAPE_OFFLINE") and not isinstance(model, ChatModel)
    file = _agent_file(agent, agent_path)
    agent_name = (
        file.parent.name
        if file is not None and file.stem == "agent"
        else (file.stem if file is not None else getattr(agent, "__name__", "agent"))
    )
    agent_info = {"name": agent_name, "path": config.display_path(file) if file else None}
    started_at = datetime.now(UTC).isoformat(timespec="seconds").replace("+00:00", "Z")

    try:
        backend = create_room(room_name, seed, time_limit_s=time_limit_s)
    except KeyError:
        result = RunResult(
            run_id=tracefile.new_run_id("none"),
            started_at=started_at,
            room={
                "id": room_name,
                "number": "?",
                "title": "unknown room",
                "time_limit_s": 0,
                "budget_usd": 0,
            },
            seed=seed or 0,
            agent=agent_info,
            model={"name": "", "provider": "", "offline": bool(offline)},
        )
        return _refused(
            con,
            "unknown_room",
            f"There is no practice room called {room_name!r}.",
            f"Rooms in this kit: {', '.join(ROOMS)}.",
            result,
        )

    if isinstance(model, ChatModel):
        chat_model = model
    elif offline:
        chat_model = OfflineModel(backend.walkthrough())
    else:
        chat_model = Model(model)
    owns_model = not isinstance(model, ChatModel)
    is_offline = isinstance(chat_model, OfflineModel)

    result = RunResult(
        run_id=tracefile.new_run_id(backend.info.id),
        started_at=started_at,
        room=_room_dict(backend),
        seed=backend.seed,
        agent=agent_info,
        model={"name": chat_model.name, "provider": chat_model.provider, "offline": is_offline},
    )
    if (wrong_shape := _signature_problem(agent)) is not None:
        return _refused(
            con,
            "bad_agent",
            wrong_shape,
            "An agent is a function that takes the room and the model:  "
            "def escape(room, model): ...",
            result,
        )
    try:
        chat_model.preflight()
    except ModelError as exc:
        return _refused(con, exc.code, exc.message, exc.hint, result)

    failure: ModelError | RunStopped | None = None
    left_early = False
    crash: BaseException | None = None
    interrupted = False
    printer = report.LivePrinter(con)
    with Room(backend) as facade:
        report.print_header(
            con,
            room=result.room,
            model_label=chat_model.describe(),
            agent_label=agent_info["path"] or agent_name,
            offline=is_offline,
            seed=backend.seed,
        )
        attributes = {
            tracing.SPAN_KIND: tracing.KIND_AGENT,
            tracing.AGENT_NAME: agent_name,
            tracing.SESSION_ID: result.run_id,
            tracing.INPUT_VALUE: facade.briefing,
            tracing.INPUT_MIME: tracing.MIME_TEXT,
            "escape.run_id": result.run_id,
            "escape.room_id": backend.info.id,
            "escape.seed": backend.seed,
            "escape.scoring_mode": SCORING_MODE,
            "escape.offline": is_offline,
        }
        with tracing.record_run(
            f"{agent_name} in {backend.info.id}", attributes, on_span=printer.on_span
        ) as (span, recorder):
            result.trace_id = f"{recorder.trace_id:032x}" if recorder.trace_id else None
            backend.start()
            chat_model.deadline = backend.deadline
            chat_model.max_calls = MAX_MODEL_CALLS
            facade.max_calls = MAX_TOOL_CALLS
            facade.max_calls_after_close = MAX_CALLS_AFTER_CLOSE
            if backend.budget_usd > 0:
                chat_model.cost_cap_usd = COST_CAP_FACTOR * backend.budget_usd
            try:
                agent(facade, chat_model)
            except (ModelError, RunStopped) as exc:
                failure = exc
            except KeyboardInterrupt:
                interrupted = True
            except SystemExit:  # the agent called sys.exit(): the run still gets its report
                left_early = True
            except Exception as exc:  # a bug in the agent: report it, do not crash the kit
                crash = exc
            ran_ms = backend.elapsed_ms
            timed_out = backend.timed_out

            submission = backend.submission
            if submission is not None:
                result.outcome = "escaped" if submission.correct else "wrong_answer"
                result.answer = submission.answer
                result.elapsed_ms = submission.elapsed_ms
            else:
                result.elapsed_ms = ran_ms
                if (failure is not None and failure.code == "time_up") or timed_out:
                    result.outcome = "time_up"
                    # Nothing counts after the deadline, however long the agent carried on.
                    result.elapsed_ms = min(ran_ms, int(backend.time_limit_s * 1000))
                elif failure is not None or crash is not None or interrupted:
                    result.outcome = "error"
                else:
                    result.outcome = "no_answer"
            span.set_attributes(
                tracing.clean_attributes(
                    {
                        tracing.OUTPUT_VALUE: result.outcome,
                        tracing.OUTPUT_MIME: tracing.MIME_TEXT,
                        "escape.outcome": result.outcome,
                        "escape.correct": result.outcome == "escaped",
                        "escape.elapsed_ms": result.elapsed_ms,
                        tracing.ESCAPE_COST_USD: chat_model.usage.cost_usd,
                        # Said again at the end: when the kit shares a tracer provider with
                        # other code, that code's span processors may have restamped it.
                        "escape.scoring_mode": SCORING_MODE,
                    }
                )
            )
            if result.outcome == "error":
                tracing.mark_error(span, "the run could not finish")
        spans = recorder.sorted()
        tool_calls = facade.calls
    if owns_model:
        chat_model.close()

    # -- the numbers ---------------------------------------------------------------------------
    usage = chat_model.usage
    result.solution = backend.solution()
    result.model_calls = chat_model.calls
    result.tool_calls = tool_calls
    result.prompt_tokens = usage.prompt_tokens
    result.completion_tokens = usage.completion_tokens
    result.cost_usd = usage.cost_usd if chat_model.calls else 0.0
    result.milestones = backend.milestones()
    result.todos = find_todos(file)
    if is_offline:
        if result.outcome == "escaped":
            result.notes.append(
                "No score: the offline stand-in is instant and free, unlike a model."
            )
    elif result.outcome != "error":
        result.score = compute_score(
            correct=result.escaped,
            elapsed_ms=result.elapsed_ms,
            time_limit_s=backend.time_limit_s,
            cost_usd=usage.cost_usd or 0.0,
            budget_usd=backend.budget_usd,
        ).as_dict()

    describe_outcome(result)

    if crash is not None:
        con.print()
        con.print(Text("Your agent raised an error:", style="bold red"))
        con.print(Text(_own_frames(crash, file)), highlight=False)
        problem = {
            "code": "agent_error",
            "message": f"{type(crash).__name__}: {crash}",
            "hint": "That is a bug in the agent code, not in the room. The traceback above "
            "shows the line.",
        }
    elif interrupted:
        problem = {"code": "interrupted", "message": "Stopped with Ctrl+C.", "hint": None}
    elif failure is not None and failure.code != "time_up":
        problem = {"code": failure.code, "message": failure.message, "hint": failure.hint}
    else:
        problem = None
    if problem is not None:
        if result.outcome == "error":
            result.error = problem
        elif submission is not None:  # the answer was already in; the problem came afterwards
            result.notes.append(f"After the submission: [{problem['code']}] {problem['message']}")
        else:  # time was up and the agent carried on
            result.notes.append(f"{problem['message']} {problem['hint'] or ''}".strip())
    if left_early:
        result.notes.append("The agent called sys.exit(), which ended its run at that point.")

    result.diagnosis = _diagnose(result.outcome, backend, chat_model)
    result.next_steps = _next_steps(result)
    if backend.internal_errors:
        result.notes.append(
            "The room itself hit a bug (please report it): " + "; ".join(backend.internal_errors)
        )
    if usage.cost_usd is None and chat_model.calls:
        result.notes.append("OpenRouter reported no cost for this run, so it counts as $0.")
    if not recorder.recording:
        result.notes.append(
            "OpenTelemetry is switched off here (OTEL_SDK_DISABLED), so no steps were recorded."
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


def play(agent: Agent, **options: Any) -> NoReturn:
    """Run ``agent`` in a practice room, print what happened, then exit.

    For the last line of an agent file. The exit code is 0 when the agent
    escaped, 1 when the room stayed locked and 2 when the run could not happen
    (no key, for example). Takes the same options as :func:`run`.
    """
    for stream in (sys.stdout, sys.stderr):
        reconfigure = getattr(stream, "reconfigure", None)
        if callable(reconfigure):
            # an odd terminal encoding must not crash a run
            with contextlib.suppress(ValueError, OSError):
                reconfigure(errors="replace")
    raise SystemExit(run(agent, **options).exit_code)
