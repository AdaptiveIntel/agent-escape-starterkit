"""The ``escape`` command: doctor, run, trace, serve.

Everything runs in a temporary folder with no key in the environment; model calls go to the
offline stand-in or to a mocked OpenRouter.
"""

import json
import os
import socket
import subprocess
import sys
from pathlib import Path
from typing import Any

import httpx
import pytest
import respx
import typer
from conftest import (
    AGENT_101,
    FAKE_KEY,
    FIXED_INSTRUCTIONS,
    OPENROUTER,
    careful_model,
    with_instructions,
)
from typer.testing import CliRunner

from escape_kit.cli import app

runner = CliRunner()
CHAT = f"{OPENROUTER}/chat/completions"
MODEL_URL = f"{OPENROUTER}/models/anthropic/claude-haiku-5.5/endpoints"
TOOLS_OK = httpx.Response(
    200,
    json={
        "data": {
            "endpoints": [
                {
                    "supported_parameters": ["tools"],
                    "pricing": {"prompt": "0.0000001", "completion": "0.0000005"},
                }
            ]
        }
    },
)


def escape(*args: str, **env: str):
    return runner.invoke(app, list(args), env={"COLUMNS": "220", **env})


def flat(text: str) -> str:
    return " ".join(text.split())


@pytest.fixture
def fixed_agent(tmp_path: Path) -> str:
    source = with_instructions(AGENT_101.read_text(encoding="utf-8"), FIXED_INSTRUCTIONS)
    (tmp_path / "agent.py").write_text(source, encoding="utf-8")
    return "agent.py"


# -- escape run ----------------------------------------------------------------------------------------


def test_run_with_no_arguments_runs_agent_101_which_fails_gracefully(tmp_path: Path) -> None:
    result = escape("run", "--offline")
    assert result.exit_code == 1
    text = flat(result.output)
    assert "ROOM 1 · The Locked Office" in text and "OFFLINE STAND-IN" in text
    assert "STILL LOCKED" in text and "The agent finished without submitting an answer." in text
    line = 1 + AGENT_101.read_text().splitlines().index(
        "# TODO: Agent 101 cannot escape with these instructions. Rewrite them."
    )
    assert "Fix the TODO at" in text and f"agent.py:{line}." in text
    assert "uv run escape trace" in text
    assert "Traceback" not in result.output
    assert (tmp_path / "traces" / "latest.html").is_file()


def test_run_from_the_kit_folder_shows_the_short_path(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    kit_copy = tmp_path / "kit"
    (kit_copy / "agents" / "agent_101").mkdir(parents=True)
    (kit_copy / "agents" / "agent_101" / "agent.py").write_text(AGENT_101.read_text())
    monkeypatch.chdir(kit_copy)
    result = escape("run", "--offline")
    assert result.exit_code == 1
    assert "Fix the TODO at agents/agent_101/agent.py:16." in flat(result.output)


def test_run_escapes_with_the_fixed_instructions(fixed_agent: str) -> None:
    result = escape("run", fixed_agent, "--offline", "--seed", "7")
    assert result.exit_code == 0
    text = flat(result.output)
    assert "ESCAPED" in text and "is correct. The door is open." in text and "seed 7" in text
    assert "model calls 6 · tool calls 6" in text
    assert (
        "→ look_around()" in text and "→ submit_answer(" in text
    )  # the steps print as they happen


def test_run_without_a_key_says_how_to_add_one(tmp_path: Path) -> None:
    result = escape("run")
    assert result.exit_code == 2
    text = flat(result.output)
    assert "COULD NOT RUN" in text and "No model key is configured." in text
    assert "OPENROUTER_API_KEY=sk-or-v1-..." in text and "uv run escape run --offline" in text
    assert "Traceback" not in result.output and not (tmp_path / "traces").exists()


@respx.mock
def test_run_reads_the_key_and_the_model_from_dot_env(tmp_path: Path, fixed_agent: str) -> None:
    (tmp_path / ".env").write_text(f"OPENROUTER_API_KEY={FAKE_KEY}\nESCAPE_MODEL=openrouter/free\n")
    route = respx.post(CHAT).mock(side_effect=careful_model)
    result = escape("run", fixed_agent)
    assert result.exit_code == 0, result.output
    assert route.calls[0].request.headers["authorization"] == f"Bearer {FAKE_KEY}"
    assert json.loads(route.calls[0].request.content)["model"] == "openrouter/free"
    text = flat(result.output)
    assert (
        "ESCAPED" in text
        and "score " in text
        and "practice score, not a competition result" in text
    )
    assert FAKE_KEY not in result.output


@respx.mock
def test_run_options(fixed_agent: str) -> None:
    route = respx.post(CHAT).mock(side_effect=careful_model)
    result = escape(
        "run", fixed_agent, "-m", "openai/gpt-6-luna", "--seed", "7", OPENROUTER_API_KEY=FAKE_KEY
    )
    assert result.exit_code == 0, result.output
    assert json.loads(route.calls[0].request.content)["model"] == "openai/gpt-6-luna"
    assert "seed 7" in result.output and "model openai/gpt-6-luna" in flat(result.output)


@respx.mock
def test_a_rejected_key_is_a_clean_stop(fixed_agent: str) -> None:
    respx.post(CHAT).mock(
        return_value=httpx.Response(
            401, json={"error": {"message": "User not found.", "code": 401}}
        )
    )
    result = escape("run", fixed_agent, OPENROUTER_API_KEY=FAKE_KEY)
    assert result.exit_code == 2
    text = flat(result.output)
    assert "COULD NOT RUN" in text and "[invalid_key] User not found." in text
    assert "https://openrouter.ai/keys" in text and FAKE_KEY not in result.output
    assert "Traceback" not in result.output


def test_run_problems_before_the_run_starts(tmp_path: Path) -> None:
    missing = escape("run", "nope.py", "--offline")
    assert missing.exit_code == 2
    assert (
        "COULD NOT LOAD THE AGENT" in missing.output
        and "There is no agent file at nope.py." in missing.output
    )

    (tmp_path / "broken.py").write_text(
        'INSTRUCTIONS = """\nnever closed\n\ndef escape(room, model): ...\n'
    )
    broken = escape("run", "broken.py", "--offline")
    assert broken.exit_code == 2
    assert "Python cannot read broken.py, line" in broken.output and "three quotes" in flat(
        broken.output
    )
    assert "Traceback" not in broken.output


def test_the_agent_file_runs_on_its_own_too(tmp_path: Path) -> None:
    """``python agents/agent_101/agent.py`` is the same as ``escape run``."""
    done = subprocess.run(
        [sys.executable, str(AGENT_101)],
        env={
            **os.environ,
            "ESCAPE_OFFLINE": "1",  # never a real model, whatever .env the developer has
            "COLUMNS": "200",
        },
        cwd=tmp_path,
        capture_output=True,
        text=True,
        timeout=120,
    )
    assert done.returncode == 1, done.stderr
    assert "STILL LOCKED" in done.stdout and "Fix the TODO at" in done.stdout
    assert "Traceback" not in done.stdout + done.stderr
    assert (tmp_path / "traces" / "latest.json").is_file()


def test_hints_drop_uv_run_when_the_kit_was_not_started_through_uv(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Installed with pip into an activated environment, the command is plain ``escape``."""
    monkeypatch.delenv("UV_RUN_RECURSION_DEPTH")
    locked = flat(escape("run", "--offline").output)
    assert "said: escape trace" in locked and "trace saved to traces/" in locked
    assert "uv run" not in locked
    no_key = flat(escape("run").output)
    assert "`escape run --offline` plays the room with a stand-in" in no_key
    assert "uv run" not in no_key
    assert "uv run" not in escape("doctor", "--offline").output


# -- escape trace --------------------------------------------------------------------------------------


def test_trace_before_any_run() -> None:
    result = escape("trace")
    assert result.exit_code == 1 and "No saved run in traces/ yet" in result.output
    listed = escape("trace", "--list")
    assert listed.exit_code == 0 and "No saved runs in traces/ yet" in listed.output


def test_trace_reads_the_last_run_step_by_step(fixed_agent: str) -> None:
    assert escape("run", fixed_agent, "--offline", "--seed", "7").exit_code == 0
    result = escape("trace")
    assert result.exit_code == 0
    text = flat(result.output)
    assert "Room 1: The Locked Office ESCAPED" in text
    assert "1 model offline-stand-in" in text and "2 tool look_around()" in text
    assert 'examine(item="corkboard")' in text and "DOOR CODE (new, from Monday)" in text
    assert "OpenTelemetry spans · trace id" in text
    assert "as a web page traces/latest.html (--open opens it)" in text
    assert "sent to the model" not in text

    one = flat(escape("trace", "--step", "3").output)
    assert "sent to the model: 4 messages" in one and FIXED_INSTRUCTIONS.splitlines()[0] in one
    assert "2 tool look_around()" not in one
    full = flat(escape("trace", "--full").output)
    assert "sent to the model: 2 messages" in full and "sent to the model: 12 messages" in full
    assert "There is no step 99 in this run." in escape("trace", "-s", "99").output


def test_trace_finds_older_runs(fixed_agent: str) -> None:
    assert escape("run", "--offline").exit_code == 1
    assert escape("run", fixed_agent, "--offline").exit_code == 0
    listed = escape("trace", "--list")
    assert listed.exit_code == 0
    rows = [line for line in listed.output.splitlines() if "room_1" in line and "│" in line]
    assert len(rows) == 2 and "ESCAPED" in rows[0] and "STILL LOCKED" in rows[1]  # newest first
    # Two runs in the same second get ids that differ only in their random tail: go by file time.
    older = min(Path("traces").glob("2*.json"), key=lambda p: p.stat().st_mtime_ns).stem
    by_id = escape("trace", older)
    assert by_id.exit_code == 0 and "STILL LOCKED" in by_id.output
    assert escape("trace", f"traces/{older}.json").exit_code == 0
    nothing = escape("trace", "no-such-run")
    assert nothing.exit_code == 1 and "No saved run called 'no-such-run'" in nothing.output


def test_trace_open_falls_back_to_printing_the_path(monkeypatch: pytest.MonkeyPatch) -> None:
    assert escape("run", "--offline").exit_code == 1
    opened: list[str] = []
    monkeypatch.setattr("webbrowser.open", lambda url: opened.append(url) or True)
    assert escape("trace", "--open").exit_code == 0
    assert opened and opened[0].startswith("file://") and opened[0].endswith("/traces/latest.html")
    monkeypatch.setattr("webbrowser.open", lambda url: False)
    headless = escape("trace", "--open")
    assert headless.exit_code == 0
    assert "Could not start a browser from here. Open this file yourself:" in headless.output
    assert "traces/latest.html" in headless.output


# -- escape serve --------------------------------------------------------------------------------------


def test_serve_refuses_a_port_that_is_taken() -> None:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as taken:
        taken.bind(("127.0.0.1", 0))
        taken.listen(1)
        busy = escape("serve", "--port", str(taken.getsockname()[1]))
    assert busy.exit_code == 2 and "COULD NOT START" in busy.output
    assert "is not available" in flat(busy.output)


# -- escape doctor -------------------------------------------------------------------------------------


def test_doctor_offline_checks_the_kit_and_the_room_only() -> None:
    result = escape("doctor", "--offline")
    assert result.exit_code == 0, result.output
    text = flat(result.output)
    assert "ok starter kit → version 0.1.0" in text
    assert "ok practice room → room_1" in text and "the offline self-test escaped" in text
    assert "skip model access → not checked (--offline)" in text
    assert "all checks passed" in text
    assert not Path("traces").exists()  # the self-test leaves nothing behind


def test_doctor_warns_about_a_key_left_in_the_template(tmp_path: Path) -> None:
    """Even when everything works: the key in .env.example is one `git commit -a` from public."""
    (tmp_path / ".env.example").write_text(f"OPENROUTER_API_KEY={FAKE_KEY}\n", encoding="utf-8")
    result = escape("doctor", "--offline")
    text = flat(result.output)
    assert result.exit_code == 0 and "all checks passed" in text  # a warning, not a failure
    assert "warn .env.example" in text and "git tracks .env.example" in text
    assert FAKE_KEY not in result.output


@respx.mock
def test_doctor_without_a_key_fails_on_exactly_that() -> None:
    respx.get(MODEL_URL).mock(return_value=TOOLS_OK)
    result = escape("doctor")
    assert result.exit_code == 1
    text = flat(result.output)
    assert "FAIL model key → not set." in text and "OPENROUTER_API_KEY=sk-or-v1-..." in text
    assert "ok model → anthropic/claude-haiku-5.5 · calls tools" in text
    assert "1 check(s) failed" in text and "all checks passed" not in text


@respx.mock
def test_doctor_with_a_working_key_says_what_to_do_next(tmp_path: Path) -> None:
    (tmp_path / ".env").write_text(f"OPENROUTER_API_KEY={FAKE_KEY}\n")
    key_route = respx.get(f"{OPENROUTER}/key").mock(
        return_value=httpx.Response(200, json={"data": {"limit": 10, "limit_remaining": 9.5}})
    )
    respx.get(MODEL_URL).mock(return_value=TOOLS_OK)
    result = escape("doctor")
    assert result.exit_code == 0, result.output
    text = flat(result.output)
    assert "ok model key → 1 OpenRouter key in the environment" in text
    assert (
        "ok key 1 → sk-or-v1-…ab12: accepted by OpenRouter · $9.50 left of a $10.00 limit" in text
    )
    assert "all checks passed" in text and "Next: uv run escape run" in text
    assert key_route.called and FAKE_KEY not in result.output


# -- help ----------------------------------------------------------------------------------------------


def test_help_lists_the_four_commands_in_the_order_you_use_them() -> None:
    result = escape("--help")
    assert result.exit_code == 0
    text = result.output
    assert "escape doctor" in text and "escape run" in text and "escape trace" in text
    assert list(typer.main.get_command(app).commands) == ["doctor", "run", "trace", "serve"]
    positions = [text.index(f" {command} ") for command in ("doctor", "run", "trace", "serve")]
    assert positions == sorted(positions)
    run_help = escape("run", "--help").output
    for option in ("--model", "--offline", "--seed"):
        assert option in run_help
    assert "Exit code 0: escaped. 1: the room stayed locked. 2: the run could not happen." in flat(
        run_help
    )


def test_help_shows_every_description_whole() -> None:
    """The help renderer reads square brackets as markup and drops them without a word (a
    description ending in "[default: room_1]" lost its ending), so every option and argument
    description is compared with what ``--help`` really prints."""

    def commands(command: Any, path: tuple[str, ...] = ()) -> Any:
        yield path, command
        for name, sub in (getattr(command, "commands", None) or {}).items():  # a command group
            yield from commands(sub, (*path, name))

    checked = 0
    for path, command in commands(typer.main.get_command(app)):
        shown = flat(escape(*path, "--help").output)
        for param in command.params:
            description = getattr(param, "help", None)
            if description:
                assert flat(description) in shown, f"escape {' '.join(path)}: {description!r}"
                checked += 1
    assert checked == 12
    assert "Default: agents/agent_101/agent.py" in flat(escape("run", "--help").output)
    assert "Default: the latest run" in flat(escape("trace", "--help").output)
