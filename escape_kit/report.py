"""What a run prints: the header, one line per step as it happens, the verdict, the trace view.

Text that comes from a model or a tool is always added as plain text (never as
Rich markup), so nothing a model writes can restyle or break the output.
"""

from typing import Any

from rich.console import Console, Group
from rich.padding import Padding
from rich.panel import Panel
from rich.rule import Rule
from rich.table import Table
from rich.text import Text

from . import tracefile, tracing

console = Console()
err_console = Console(stderr=True)

_TONE_STYLE = {"good": "green", "bad": "red", "warn": "yellow"}

OFFLINE_BANNER = (
    "OFFLINE STAND-IN: no model is called. It plays a recorded walkthrough of the room, "
    "so it shows how a run works, not how good your instructions are."
)


# -- small formatters ------------------------------------------------------------------------


def _utf(con: Console) -> bool:
    return (con.encoding or "").lower().replace("-", "").startswith("utf")


def arrow(con: Console) -> str:
    return "→" if _utf(con) else "->"


def tick(con: Console, done: bool) -> str:
    if _utf(con):
        return "✓" if done else "✗"
    return "+" if done else "x"


def money(value: Any, digits: int = 4) -> str:
    if value is None:
        return "not reported"
    return f"${float(value):.{digits}f}"


def seconds(ms: Any) -> str:
    if ms is None:
        return ""
    ms = float(ms)
    return f"{ms / 1000:.1f} s" if ms >= 1000 else f"{ms:.0f} ms"


def count(value: Any) -> str:
    return f"{int(value or 0):,}"


def shorten(text: Any, limit: int = 80) -> str:
    """One line, whitespace collapsed, cut with an ellipsis."""
    flat = " ".join(str(text or "").split())
    return flat if len(flat) <= limit else flat[: max(1, limit - 1)].rstrip() + "…"


def format_args(arguments: Any, limit: int = 80) -> str:
    """``{"item": "desk"}`` → ``item="desk"``, the way you would write the call."""
    if arguments is None or arguments == "" or arguments == {}:
        return ""
    if isinstance(arguments, dict):
        import json

        text = ", ".join(
            f"{k}={json.dumps(v, ensure_ascii=False, default=str)}" for k, v in arguments.items()
        )
    else:
        text = str(arguments)
    return shorten(text, limit)


def times(n: int) -> str:
    return "once" if n == 1 else "twice" if n == 2 else f"{n} times"


def plural(n: int, noun: str) -> str:
    """``1 tool call``, ``2 tool calls``."""
    return f"{n} {noun}" if n == 1 else f"{n} {noun}s"


def no_steps_message(run: dict[str, Any]) -> str:
    """Why a saved run has no steps to show."""
    if (run.get("model_calls") or 0) + (run.get("tool_calls") or 0):
        return "The steps of this run were not recorded (OpenTelemetry was switched off)."
    return "No model or tool call was made in this run."


# -- before and during the run ---------------------------------------------------------------


def print_header(
    con: Console,
    *,
    room: dict[str, Any],
    model_label: str,
    agent_label: str,
    offline: bool,
    seed: int,
) -> None:
    con.print()
    con.print(Rule(Text(f"ROOM {room['number']} · {room['title']}", style="bold"), style="dim"))
    con.print(Text(f"agent {agent_label} · model {model_label}", style="dim"))
    con.print(
        Text(
            f"limit {room['time_limit_s']:g} s · budget {money(room['budget_usd'], 2)} · seed {seed}",
            style="dim",
        )
    )
    if offline:
        con.print(Text(OFFLINE_BANNER, style="bold yellow"))
    con.print()


def step_line(step: dict[str, Any], con: Console, *, show_args: bool = False) -> Table:
    """One step: what the model asked for, or what a tool gave back.

    Long text wraps under itself; ``escape trace`` shows everything uncut.
    """
    is_model = step["kind"] == "model"
    label = Text()
    label.append(f"{step.get('n', 0):>3}  ", style="dim")
    label.append(
        "model  " if is_model else "tool   ", style="bold magenta" if is_model else "bold cyan"
    )
    label.append(f"{seconds(step.get('duration_ms')):>7}  ", style="dim")

    body = Text()
    if is_model and step.get("failed"):
        body.append(shorten(step.get("error") or "the call failed", 300), style="red")
    elif is_model:
        text, calls = (step.get("text") or "").strip(), step.get("tool_calls") or []
        if text:
            body.append(f'"{shorten(text, 140 if calls else 300)}"', style="italic")
        for i, call in enumerate(calls):
            body.append(" " if (text or i) else "")
            body.append(
                f"{arrow(con)} {call.get('name')}({format_args(call.get('arguments'))})",
                style="bold",
            )
        if not text and not calls:
            reason = step.get("finish_reason")
            body.append(
                f"(empty reply{f', finish reason: {reason}' if reason else ''})", style="yellow"
            )
    else:
        shown_args = f"({format_args(step.get('arguments'))})" if show_args else ""
        body.append(f"{step.get('name')}{shown_args} ", style="bold")
        body.append(f"{arrow(con)} ", style="dim")
        body.append(shorten(step.get("result"), 320), style="red" if step.get("failed") else "")

    grid = Table.grid()
    grid.add_column(no_wrap=True)
    grid.add_column(overflow="fold")
    grid.add_row(label, body)
    return grid


class LivePrinter:
    """Prints each model call and tool call as its span ends."""

    def __init__(self, con: Console) -> None:
        self.con = con
        self.steps = 0

    def on_span(self, span: dict[str, Any]) -> None:
        if span.get("scope") != tracing.SCOPE:
            return
        kind = span.get("kind")
        if kind not in (tracing.KIND_LLM, tracing.KIND_TOOL):
            return
        step = tracefile.steps_from_spans([span])[0]
        self.steps += 1
        step["n"] = self.steps
        self.con.print(step_line(step, self.con))


# -- after the run ---------------------------------------------------------------------------


def _bullets(lines: list[str], con: Console) -> Table:
    """A bulleted list whose long lines wrap under their own text, not under the bullet."""
    grid = Table.grid()
    grid.add_column(no_wrap=True)
    grid.add_column(overflow="fold")
    mark = " • " if _utf(con) else " - "
    for line in lines:
        grid.add_row(mark, Text(str(line)))
    return grid


def stats_line(run: dict[str, Any]) -> Text:
    """Two short lines: what the score is made of (time, cost), then the work that was done."""
    room = run.get("room") or {}
    took = f"time {seconds(run.get('elapsed_ms'))} of {room.get('time_limit_s', 0):g} s"
    if run.get("external"):
        return Text(
            f"{took} · tool calls {count(run.get('tool_calls'))}\n"
            "model calls, tokens and cost: not visible to the room",
            style="dim",
        )
    return Text(
        f"{took} · cost {money(run.get('cost_usd'))} of {money(room.get('budget_usd'), 2)}\n"
        f"model calls {count(run.get('model_calls'))} · tool calls {count(run.get('tool_calls'))}"
        f" · tokens {count(run.get('prompt_tokens'))} in / {count(run.get('completion_tokens'))} out",
        style="dim",
    )


def score_line(run: dict[str, Any]) -> Text | None:
    score = run.get("score")
    if not score:
        return None
    line = Text()
    line.append(f"score {score['final']:.1f} / 100", style="bold")
    line.append(
        f"  =  {score['correct_points']:.1f} correct + {score['speed_points']:.1f} speed (of 20)"
        f" + {score['cost_points']:.1f} cost (of 10)\n",
    )
    line.append("practice score, not a competition result", style="dim")
    return line


def print_result(con: Console, run: dict[str, Any]) -> None:
    """The verdict panel, the numbers, and where the trace was saved."""
    style = _TONE_STYLE.get(str(run.get("tone")), "yellow")
    body: list[Any] = []
    if run.get("subline"):
        body.append(Text(str(run["subline"]), style="bold"))
    error = run.get("error")
    if error:
        body.append(Text(f"[{error['code']}] {error['message']}", style="red"))
        if error.get("hint"):
            body.append(Text(str(error["hint"])))
    if run.get("diagnosis"):
        body.append(Text())
        body.append(Text("What happened", style="bold"))
        body.append(_bullets(run["diagnosis"], con))
    reached = any(done for _, done in run.get("milestones") or [])
    if run.get("milestones") and not run.get("escaped") and (reached or not error):
        body.append(Text())
        body.append(Text("How far it got", style="bold"))
        for label, done in run["milestones"]:
            body.append(Text(f" {tick(con, done)} {label}", style="green" if done else "dim"))
    if run.get("next_steps"):
        body.append(Text())
        body.append(
            Text("Next step" if len(run["next_steps"]) == 1 else "Next steps", style="bold")
        )
        body.append(_bullets(run["next_steps"], con))
    con.print()
    con.print(
        Panel(
            Group(*body) if body else Text(""),
            title=Text(str(run.get("headline", "")), style=f"bold {style}"),
            title_align="left",
            border_style=style,
            padding=(1, 2),
        )
    )
    scored = score_line(run) if run.get("escaped") else None
    if scored is not None:
        con.print(scored)
    con.print(stats_line(run))
    for note in run.get("notes") or []:
        con.print(Text(str(note), style="dim"))
    trace = run.get("trace") or {}
    if trace.get("html"):
        line = Text()
        line.append("trace saved to ", style="dim")
        line.append(str(trace["html"]))
        con.print(line)


def print_error(con: Console, title: str, message: str, hint: str | None = None) -> None:
    """A problem that stopped the kit before any run started."""
    body: list[Any] = [Text(message)]
    if hint:
        body.extend([Text(), Text(hint)])
    con.print()
    con.print(
        Panel(
            Group(*body),
            title=Text(title, style="bold yellow"),
            title_align="left",
            border_style="yellow",
            padding=(1, 2),
        )
    )


# -- escape trace ----------------------------------------------------------------------------


def _block(text: str, *, full: bool, max_lines: int = 14, style: str = "") -> Padding:
    lines = str(text or "").splitlines() or [""]
    if not full and len(lines) > max_lines:
        hidden = len(lines) - max_lines
        lines = [*lines[:max_lines], f"… {hidden} more lines (--full shows everything)"]
    return Padding(Text("\n".join(lines), style=style), (0, 0, 0, 5))


def print_trace(
    con: Console, document: dict[str, Any], *, full: bool = False, only_step: int | None = None
) -> None:
    """The saved run, step by step, with the complete text of every reply and tool result."""
    run = document.get("run") or {}
    room, model, agent = run.get("room") or {}, run.get("model") or {}, run.get("agent") or {}
    style = _TONE_STYLE.get(str(run.get("tone")), "yellow")
    head = Text()
    head.append(f"Room {room.get('number', '')}: {room.get('title', '')}   ", style="bold")
    head.append(str(run.get("headline", "")), style=f"bold {style}")
    con.print(head)
    if run.get("subline"):
        con.print(Text(str(run["subline"])))
    facts = Text(style="dim")
    facts.append(f"run {run.get('run_id', '')}\n")
    facts.append(f"agent {agent.get('path') or agent.get('name', '')}")
    facts.append(f" · model {model.get('name', '')}")
    if model.get("offline"):
        facts.append(" (offline stand-in: no model was called)")
    con.print(facts)
    con.print(stats_line(run))
    scored = score_line(run)
    if scored is not None:
        con.print(scored)

    steps = document.get("steps") or []
    if only_step is not None:
        steps = [step for step in steps if step.get("n") == only_step]
        if not steps:
            con.print(Text(f"There is no step {only_step} in this run.", style="yellow"))
            return
    if not steps:
        con.print(Text(no_steps_message(run), style="yellow"))
    for step in steps:
        con.print()
        title = Text()
        title.append(f"{step.get('n', 0):>3}  ", style="dim")
        if step["kind"] == "model":
            title.append("model  ", style="bold magenta")
            title.append(str(step.get("model") or ""), style="bold")
            title.append(
                f"   {seconds(step.get('duration_ms'))} · {count(step.get('prompt_tokens'))} in / "
                f"{count(step.get('completion_tokens'))} out · {money(step.get('cost_usd'))}",
                style="dim",
            )
            con.print(title)
            if full or only_step is not None:
                sent = step.get("messages") or []
                con.print(
                    Padding(
                        Text(f"sent to the model: {len(sent)} messages", style="dim"), (0, 0, 0, 5)
                    )
                )
                for message in sent:
                    role = Text(f"[{message.get('role', '?')}]", style="dim")
                    con.print(Padding(role, (0, 0, 0, 5)))
                    content = message.get("content")
                    if content:
                        con.print(
                            _block(content if isinstance(content, str) else str(content), full=True)
                        )
                    for call in message.get("tool_calls") or []:
                        function = call.get("function") or {}
                        con.print(
                            _block(
                                f"{arrow(con)} {function.get('name')}({function.get('arguments', '')})",
                                full=True,
                            )
                        )
                con.print(Padding(Text("the model answered:", style="dim"), (0, 0, 0, 5)))
            if step.get("failed"):
                con.print(_block(step.get("error") or "the call failed", full=True, style="red"))
            if step.get("reasoning") and (full or only_step is not None):
                con.print(_block("reasoning: " + step["reasoning"], full=full, style="dim"))
            if (step.get("text") or "").strip():
                con.print(_block(step["text"], full=full, style="italic"))
            for call in step.get("tool_calls") or []:
                con.print(
                    _block(
                        f"{arrow(con)} {call.get('name')}({format_args(call.get('arguments'), 2000)})",
                        full=True,
                        style="bold",
                    )
                )
            if (
                not (step.get("text") or "").strip()
                and not step.get("tool_calls")
                and not step.get("failed")
            ):
                con.print(_block("(empty reply)", full=True, style="yellow"))
        else:
            title.append("tool   ", style="bold cyan")
            title.append(
                f"{step.get('name')}({format_args(step.get('arguments'), 2000)})", style="bold"
            )
            title.append(f"   {seconds(step.get('duration_ms'))}", style="dim")
            con.print(title)
            con.print(
                _block(
                    step.get("result") or "(empty result)",
                    full=full,
                    style="red" if step.get("failed") else "",
                )
            )

    if only_step is None:
        con.print()
        story: list[str] = list(run.get("diagnosis") or [])
        if story:
            con.print(Text("What happened", style="bold"))
            con.print(_bullets(story, con))
        spans = document.get("spans") or []
        foot = Text(style="dim")
        foot.append(f"{len(spans)} OpenTelemetry spans · trace id {run.get('trace_id') or 'none'}")
        con.print(foot)


def runs_table(rows: list[dict[str, Any]]) -> Table:
    table = Table(title="Saved runs (newest first)", show_lines=False)
    for column in ("Run", "Room", "Result", "Score", "Time", "Cost", "Model"):
        table.add_column(column, justify="right" if column in ("Score", "Time", "Cost") else "left")
    for run in rows:
        room = run.get("room") or {}
        score = run.get("score") or {}
        style = _TONE_STYLE.get(str(run.get("tone")), "yellow")
        table.add_row(
            str(run.get("run_id", "")),
            str(room.get("id", "")),
            Text(str(run.get("headline", "")), style=style),
            f"{score['final']:.1f}" if score else "",
            seconds(run.get("elapsed_ms")),
            money(run.get("cost_usd")),
            Text(str((run.get("model") or {}).get("name", ""))),
        )
    return table
