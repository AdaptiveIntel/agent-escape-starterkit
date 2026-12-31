"""``escape``: the starter kit's command.

* ``escape doctor``  check your setup: the kit, the room, your key and your model
* ``escape run``     run an agent in the room (default: Agent 101)
* ``escape trace``   read a saved run step by step
* ``escape serve``   host the room over MCP, for an agent built without this kit
"""

import contextlib
import sys
import webbrowser
from pathlib import Path
from typing import Annotated

import typer
from rich.text import Text

from . import config, report, tracefile
from .checks import (
    FAIL,
    SKIP,
    WARN,
    Check,
    check_env_example,
    check_kit,
    check_model_access,
    check_room,
)
from .report import console, err_console
from .runner import AgentLoadError, load_agent
from .runner import run as run_agent
from .serve import DEFAULT_PORT
from .serve import serve as serve_room

app = typer.Typer(
    name="escape",
    help="Agent Escape starter kit. Start here:  escape doctor  →  escape run  →  escape trace",
    no_args_is_help=True,
    add_completion=False,
)

_STATUS_STYLE = {"ok": "green", WARN: "yellow", FAIL: "bold red", SKIP: "dim"}
_STATUS_WORD = {"ok": "ok", WARN: "warn", FAIL: "FAIL", SKIP: "skip"}


@app.callback()
def _main_callback() -> None:
    for stream in (sys.stdout, sys.stderr):
        reconfigure = getattr(stream, "reconfigure", None)
        if callable(reconfigure):
            # an odd terminal encoding must not crash a command
            with contextlib.suppress(ValueError, OSError):
                reconfigure(errors="replace")
    config.load_env()


# -- doctor ------------------------------------------------------------------------------------


def _print_check(check: Check) -> None:
    line = Text()
    line.append(f"{_STATUS_WORD[check.status]:<5} ", style=_STATUS_STYLE[check.status])
    line.append(f"{check.label} → {check.detail}")
    console.print(line)


@app.command()
def doctor(
    offline: Annotated[
        bool, typer.Option("--offline", help="Skip the checks that need the network.")
    ] = False,
) -> None:
    """Check your setup: the kit, the room, your key and your model. Costs nothing."""
    checks = [check_kit(), check_room()]
    if (misplaced_key := check_env_example()) is not None:
        checks.append(misplaced_key)
    if offline:
        checks.append(Check(SKIP, "model access", "not checked (--offline)"))
    else:
        checks.extend(check_model_access())
    for check in checks:
        _print_check(check)
    failures = sum(check.status == FAIL for check in checks)
    if failures:
        err_console.print(f"[bold red]{failures} check(s) failed[/]")
        raise typer.Exit(code=1)
    console.print("[bold green]all checks passed[/]")
    if not offline:
        console.print(f"Next: {config.cmd('escape run')}")


# -- run ---------------------------------------------------------------------------------------


def _agent_file(agent: Path | None) -> Path:
    """The agent file to run: the one given, or Agent 101 from here or from the kit folder."""
    if agent is not None:
        return agent
    if config.DEFAULT_AGENT.exists():
        return config.DEFAULT_AGENT
    return config.KIT_ROOT / config.DEFAULT_AGENT


@app.command("run")
def run_command(
    agent: Annotated[
        Path | None,
        typer.Argument(
            help="Agent file to run. Default: agents/agent_101/agent.py", show_default=False
        ),
    ] = None,
    model: Annotated[
        str | None,
        typer.Option("--model", "-m", help="Model id, overriding ESCAPE_MODEL for this run"),
    ] = None,
    offline: Annotated[
        bool,
        typer.Option(
            "--offline",
            help="Use the offline stand-in instead of a model: no key, no network, no cost.",
        ),
    ] = False,
    seed: Annotated[
        int | None,
        typer.Option("--seed", help="Replay the same room (the seed is printed by every run)"),
    ] = None,
) -> None:
    """Run an agent in the room and say what happened.

    Exit code 0: escaped. 1: the room stayed locked. 2: the run could not happen.
    """
    path = _agent_file(agent)
    try:
        agent_fn = load_agent(path)
    except AgentLoadError as exc:
        report.print_error(console, "COULD NOT LOAD THE AGENT", exc.message, exc.hint)
        raise typer.Exit(code=2) from exc
    result = run_agent(
        agent_fn,
        model=model,
        offline=True if offline else None,
        seed=seed,
        agent_path=path,
        console=console,
    )
    raise typer.Exit(code=result.exit_code)


# -- trace -------------------------------------------------------------------------------------


@app.command()
def trace(
    run_ref: Annotated[
        str | None,
        typer.Argument(
            metavar="[RUN]",
            help="A run id, a unique part of one, or a path. Default: the latest run",
            show_default=False,
        ),
    ] = None,
    full: Annotated[
        bool,
        typer.Option("--full", help="Nothing cut, plus what was sent to the model at every step."),
    ] = False,
    step: Annotated[
        int | None, typer.Option("--step", "-s", min=1, help="Show one step in full")
    ] = None,
    open_html: Annotated[
        bool, typer.Option("--open", help="Open the run as a web page in your browser")
    ] = False,
    list_runs: Annotated[bool, typer.Option("--list", "-l", help="List saved runs")] = False,
) -> None:
    """Read a saved run step by step: what the model said, which tools it called, what came back."""
    if list_runs:
        rows = []
        for path in tracefile.list_runs()[:20]:
            try:
                rows.append(tracefile.load_run(path)["run"])
            except (ValueError, OSError):
                continue
        if not rows:
            console.print(
                f"No saved runs in {config.display_path(config.traces_dir())}/ yet. "
                f"Run one: {config.cmd('escape run')}"
            )
            return
        console.print(report.runs_table(rows))
        console.print(f"Read one with: {config.cmd('escape trace')} RUN")
        return
    try:
        path = tracefile.find_run(run_ref)
        document = tracefile.load_run(path)
    except (FileNotFoundError, ValueError) as exc:
        err_console.print(Text(f"error {exc}", style="bold red"))
        raise typer.Exit(code=1) from exc
    report.print_trace(console, document, full=full, only_step=step)
    html_path = path.with_suffix(".html")
    if not html_path.is_file():
        return
    if open_html:
        opened = False
        try:
            opened = webbrowser.open(html_path.resolve().as_uri())
        except Exception:
            opened = False
        if not opened:
            console.print("Could not start a browser from here. Open this file yourself:")
    console.print(
        Text.assemble(("as a web page ", "dim"), config.display_path(html_path))
        if open_html
        else Text.assemble(
            ("as a web page ", "dim"),
            config.display_path(html_path),
            ("   (--open opens it)", "dim"),
        )
    )


# -- serve -------------------------------------------------------------------------------------


@app.command()
def serve(
    port: Annotated[
        int, typer.Option("--port", "-p", min=0, max=65535, help="Local port")
    ] = DEFAULT_PORT,
    seed: Annotated[int | None, typer.Option("--seed", help="Replay the same room")] = None,
) -> None:
    """Host one run of the room over MCP, for an agent built without this kit (any framework).

    The room listens on this machine only. Same exit codes as `escape run`.
    """
    result = serve_room(port=port, seed=seed, console=console)
    raise typer.Exit(code=result.exit_code)


def main() -> None:
    app()


if __name__ == "__main__":
    main()
