"""Running an agent in a practice room, end to end: the room over MCP, the model (the offline
stand-in, a scripted one, or the real client against a mocked OpenRouter), the verdict, the
advice, and the saved trace.

The first two tests are the kit's promise: Agent 101 as shipped fails gracefully and points at
its TODO; with the instructions rewritten, the same file escapes.
"""

import contextlib
import difflib
import json
import re
import time
from pathlib import Path
from typing import Any

import httpx
import pytest
import respx
from conftest import (
    AGENT_101,
    FAKE_KEY,
    FIXED_INSTRUCTIONS,
    OPENROUTER,
    Output,
    careful_model,
    completion,
    provider_error,
    tool_call,
    with_instructions,
)

from escape_kit import AgentLoadError, ChatModel, Model, ModelError, load_agent, play, run
from escape_kit.rooms import LockedOffice
from escape_kit.runner import find_todos

CHAT = f"{OPENROUTER}/chat/completions"


def todo_line(path: Path) -> int:
    lines = path.read_text(encoding="utf-8").splitlines()
    return 1 + next(i for i, line in enumerate(lines) if line.startswith("# TODO"))


def fixed_agent(tmp_path: Path, **replace: str) -> Path:
    """A copy of Agent 101 with working instructions (and optional other edits)."""
    source = with_instructions(AGENT_101.read_text(encoding="utf-8"), FIXED_INSTRUCTIONS)
    for old, new in replace.items():
        assert old in source, old
        source = source.replace(old, new)
    path = tmp_path / "agent.py"
    path.write_text(source, encoding="utf-8")
    return path


def write_agent(tmp_path: Path, body: str, name: str = "my_agent.py") -> Path:
    path = tmp_path / name
    path.write_text(body, encoding="utf-8")
    return path


def saved(result: Any) -> dict[str, Any]:
    return json.loads(Path(result.trace["json"]).read_text(encoding="utf-8"))


class Scripted(ChatModel):
    """A model that replays canned assistant turns: ``(text, [(tool, arguments), ...])``."""

    provider = "scripted"

    def __init__(self, turns: list[tuple[str | None, list[tuple[str, Any]]]], cost: float = 0.0):
        super().__init__("scripted-model")
        self.turns = turns
        self.cost = cost
        self.requests: list[dict[str, Any]] = []

    def _complete(self, payload: dict[str, Any], timeout_s: float) -> dict[str, Any]:
        self.requests.append(payload)
        text, calls = self.turns[min(self.calls, len(self.turns) - 1)]
        tool_calls = [
            tool_call(name, arguments, f"call_{self.calls}_{i}")
            for i, (name, arguments) in enumerate(calls)
        ]
        return completion(text, tool_calls=tool_calls or None, cost=self.cost)


# -- the promise ---------------------------------------------------------------------------------------


def test_agent_101_as_shipped_stays_locked_and_points_at_its_todo(out: Output) -> None:
    result = run(
        load_agent(AGENT_101), offline=True, seed=7, agent_path=AGENT_101, console=out.console
    )

    assert result.outcome == "no_answer" and not result.escaped
    assert result.exit_code == 1
    assert result.headline == "STILL LOCKED"
    assert (result.model_calls, result.tool_calls) == (1, 0)
    assert result.error is None and result.score is None

    # The advice names the file and the line of the TODO, and quotes it.
    line = todo_line(AGENT_101)
    assert result.todos[0]["line"] == line
    assert result.next_steps[0].startswith("Fix the TODO at ")
    assert f"agent.py:{line}." in result.next_steps[0]
    assert "Rewrite them" in result.next_steps[0]
    assert "uv run escape trace" in result.next_steps[1]

    # The explanation is about what happened, in plain words.
    assert "never asked for a tool" in result.diagnosis[0]
    assert "answered from memory" in result.diagnosis[1]
    assert not any(done for _, done in result.milestones)

    text = out.text
    for expected in (
        "STILL LOCKED",
        "OFFLINE STAND-IN",
        "What happened",
        "How far it got",
        "Fix the TODO at",
    ):
        assert expected in text
    assert "Traceback" not in text and "Error" not in text  # graceful: no stack trace
    assert "score " not in text  # nothing to score


def test_agent_101_escapes_once_the_instructions_are_rewritten(tmp_path: Path, out: Output) -> None:
    path = fixed_agent(tmp_path)
    result = run(load_agent(path), offline=True, seed=7, agent_path=path, console=out.console)

    assert result.escaped and result.outcome == "escaped" and result.exit_code == 0
    assert result.headline == "ESCAPED"
    assert result.answer == result.solution == LockedOffice(7).code
    assert (result.model_calls, result.tool_calls) == (6, 6)
    assert all(done for _, done in result.milestones)
    assert result.diagnosis == [] and result.error is None
    assert "ESCAPED" in out.text and f"The code {result.answer} is correct" in out.text
    # The stand-in is free and instant, so there is no score to brag about.
    assert result.score is None and any("No score" in note for note in result.notes)
    # The leftover TODO comment gets a friendly nudge, not a failure.
    assert result.next_steps[0].startswith("Tidy up: the TODO at")


def test_the_only_difference_between_failing_and_escaping_is_the_instructions() -> None:
    shipped = AGENT_101.read_text(encoding="utf-8").splitlines()
    fixed = with_instructions(
        AGENT_101.read_text(encoding="utf-8"), FIXED_INSTRUCTIONS
    ).splitlines()
    edits = [
        op for op in difflib.SequenceMatcher(None, shipped, fixed).get_opcodes() if op[0] != "equal"
    ]
    assert len(edits) == 1, "the fix is one edit"
    _, first, last, _, _ = edits[0]
    opening = shipped.index('INSTRUCTIONS = """\\')
    closing = shipped.index('"""', opening + 1)
    assert opening < first and last <= closing, "and it is inside the INSTRUCTIONS text"
    assert last - first <= 4, "a few lines, as the workshop promises"


def test_the_shipped_file_has_exactly_one_todo_right_above_the_instructions() -> None:
    source = AGENT_101.read_text(encoding="utf-8")
    assert source.count("TODO:") == 1
    lines = source.splitlines()
    todo, instructions = todo_line(AGENT_101), 1 + lines.index('INSTRUCTIONS = """\\')
    assert todo < instructions
    assert all(line.startswith("#") for line in lines[todo - 1 : instructions - 1])
    assert find_todos(AGENT_101) == [
        {
            "path": str(AGENT_101),
            "line": todo,
            "text": "Agent 101 cannot escape with these instructions. Rewrite them.",
        }
    ]


# -- with a real model client (mocked provider) --------------------------------------------------------


@respx.mock
def test_a_full_run_with_a_key_escapes_and_scores(
    tmp_path: Path, out: Output, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("OPENROUTER_API_KEY", FAKE_KEY)
    route = respx.post(CHAT).mock(side_effect=careful_model)
    path = fixed_agent(tmp_path)
    result = run(load_agent(path), seed=21, agent_path=path, console=out.console)

    assert result.escaped and result.exit_code == 0
    assert result.model == {
        "name": "anthropic/claude-haiku-5.5",
        "provider": "openrouter",
        "offline": False,
    }
    assert (result.model_calls, result.tool_calls) == (5, 5) and route.call_count == 5
    assert result.cost_usd == pytest.approx(0.005)
    assert (result.prompt_tokens, result.completion_tokens) == (600, 150)

    score = result.score
    assert score is not None and score["scoring_mode"] == "local" and score["quality"] == 100.0
    assert 79.0 < score["final"] <= 100.0  # 70 for being right, plus speed and cost
    assert score["correct_points"] == 70.0
    parts = score["correct_points"] + score["speed_points"] + score["cost_points"]
    assert parts == pytest.approx(score["final"])
    assert "score " in out.text and "practice score, not a competition result" in out.text
    assert "OFFLINE" not in out.text

    # The system prompt the model was sent is the agent's instructions; then the briefing.
    first = json.loads(route.calls[0].request.content)
    assert first["messages"][0] == {"role": "system", "content": FIXED_INSTRUCTIONS}
    assert first["messages"][1]["content"].startswith("ROOM 1: THE LOCKED OFFICE")
    assert [tool["function"]["name"] for tool in first["tools"]] == [
        "look_around",
        "examine",
        "submit_answer",
    ]
    # Each tool result went back to the model with the id of the call it answers.
    last = json.loads(route.calls[-1].request.content)["messages"]
    assert [m["role"] for m in last] == ["system", "user"] + ["assistant", "tool"] * 4
    assert last[3]["tool_call_id"] == last[2]["tool_calls"][0]["id"] == "call_1"


@respx.mock
def test_the_saved_trace_has_the_run_the_steps_and_the_spans_and_no_key(
    tmp_path: Path, out: Output, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("OPENROUTER_API_KEY", FAKE_KEY)
    respx.post(CHAT).mock(side_effect=careful_model)
    path = fixed_agent(tmp_path)
    result = run(load_agent(path), seed=21, agent_path=path, console=out.console)

    assert result.trace == {
        "json": f"traces/{result.run_id}.json",
        "html": f"traces/{result.run_id}.html",
    }
    assert re.fullmatch(r"\d{8}-\d{6}-room_1-[0-9a-f]{4}", result.run_id)
    assert sorted(p.name for p in (tmp_path / "traces").iterdir()) == sorted(
        [f"{result.run_id}.json", f"{result.run_id}.html", "latest.json", "latest.html"]
    )
    document = saved(result)
    assert document["format"] == "agent-escape-run/1"
    assert document["run"]["escaped"] is True and document["run"]["scoring_mode"] == "local"
    assert document["run"]["trace_id"] == result.trace_id

    steps = document["steps"]
    assert [step["kind"] for step in steps] == ["model", "tool"] * 5
    assert [step["n"] for step in steps] == list(range(1, 11))
    assert steps[0]["text"] == "Step 1." and steps[0]["tool_calls"] == [
        {"name": "look_around", "arguments": {}}
    ]
    assert steps[0]["prompt_tokens"] == 120 and steps[0]["cost_usd"] == pytest.approx(0.001)
    assert steps[0]["messages"][0]["role"] == "system"
    assert steps[3] == {**steps[3], "name": "examine", "arguments": {"item": "corkboard"}}
    assert steps[-1]["name"] == "submit_answer" and steps[-1]["result"].startswith("CORRECT")
    assert steps[1]["protocol"] == ["tools/call look_around"]  # the MCP span under the tool call

    spans = document["spans"]
    assert {span["trace_id"] for span in spans} == {result.trace_id}
    kinds = [span["kind"] for span in spans]
    assert kinds.count("AGENT") == 1 and kinds.count("LLM") == 5
    assert kinds.count("TOOL") == 5 and kinds.count("MCP") == 5
    root = spans[0]
    assert root["kind"] == "AGENT" and root["parent_span_id"] is None
    assert root["attributes"]["escape.outcome"] == "escaped"
    assert root["attributes"]["escape.scoring_mode"] == "local"
    assert root["attributes"]["session.id"] == result.run_id

    for name in ("json", "html"):
        text = Path(result.trace[name]).read_text(encoding="utf-8")
        assert FAKE_KEY not in text and "Bearer" not in text and "ab12ab12" not in text
    assert (tmp_path / "traces" / "latest.json").read_text() == Path(
        result.trace["json"]
    ).read_text()


@respx.mock
def test_a_model_failure_in_the_middle_of_a_run_is_explained(
    tmp_path: Path, out: Output, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("OPENROUTER_API_KEY", FAKE_KEY)
    look = completion(None, tool_calls=[tool_call("look_around", {})], cost=0.001)
    respx.post(CHAT).mock(
        side_effect=[httpx.Response(200, json=look), provider_error(402, "Insufficient credits.")]
    )
    path = fixed_agent(tmp_path)
    result = run(load_agent(path), agent_path=path, console=out.console)

    assert result.outcome == "error" and result.exit_code == 2
    assert result.headline == "COULD NOT FINISH"
    assert (
        result.error["code"] == "no_credit" and result.error["message"] == "Insufficient credits."
    )
    assert "openrouter.ai/credits" in result.error["hint"]
    assert (result.model_calls, result.tool_calls) == (1, 1)
    assert result.score is None
    assert result.next_steps == ["See what happened before it stopped: uv run escape trace"]
    assert "[no_credit] Insufficient credits." in out.text and "Traceback" not in out.text
    assert "looked around" in out.text  # it still shows how far the agent got
    steps = saved(result)["steps"]
    assert [step["kind"] for step in steps] == ["model", "tool", "model"]
    assert steps[2]["failed"] and steps[2]["error"] == "[no_credit] Insufficient credits."


def test_without_a_key_the_run_is_refused_with_instructions(tmp_path: Path, out: Output) -> None:
    result = run(load_agent(AGENT_101), agent_path=AGENT_101, console=out.console)
    assert result.outcome == "error" and result.exit_code == 2
    assert result.headline == "COULD NOT RUN"
    assert result.error["code"] == "no_key"
    hint = result.error["hint"]
    assert hint.startswith("There is no .env file in this folder")
    assert "OPENROUTER_API_KEY=sk-or-v1-..." in hint and "https://openrouter.ai/keys" in hint
    assert "`uv run escape run --offline` plays the room with a stand-in." in hint
    text = out.text
    assert "COULD NOT RUN" in text and "No model key is configured." in text
    assert "OPENROUTER_API_KEY=sk-or-v1-..." in text and "Traceback" not in text
    assert not (tmp_path / "traces").exists()  # nothing ran, so nothing is saved


def test_a_key_for_another_provider_is_refused_before_anything_is_sent(
    out: Output, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("OPENROUTER_API_KEY", "sk-proj-" + "Qq7" * 20)
    result = run(
        load_agent(AGENT_101), agent_path=AGENT_101, console=out.console
    )  # no mock: no request
    assert result.exit_code == 2 and result.error["code"] == "wrong_key_type"
    assert "Qq7Qq7" not in out.text and "sk-or-" in out.text


# -- how runs end --------------------------------------------------------------------------------------


def test_a_bug_in_the_agent_shows_its_own_traceback_and_nothing_else(
    tmp_path: Path, out: Output
) -> None:
    path = write_agent(
        tmp_path,
        "def escape(room, model):\n    room.call('look_around')\n    return helper(room)\n\n\n"
        "def helper(room):\n    return room.no_such_thing\n",
    )
    result = run(load_agent(path), offline=True, agent_path=path, console=out.console)
    assert result.outcome == "error" and result.exit_code == 2
    assert result.headline == "COULD NOT FINISH"
    assert result.error["code"] == "agent_error"
    assert result.error["message"].startswith("AttributeError: 'Room' object has no attribute")
    text = out.text
    assert "Your agent raised an error:" in text
    assert 'my_agent.py", line 3, in escape' in text and 'my_agent.py", line 7, in helper' in text
    assert "runner.py" not in text  # the kit's own frames are trimmed away
    assert Path(result.trace["json"]).is_file()  # what did happen is still saved


def test_an_agent_that_never_calls_the_model(out: Output) -> None:
    result = run(lambda room, model: None, offline=True, console=out.console, save=False)
    assert result.outcome == "no_answer" and result.exit_code == 1
    assert result.diagnosis == [
        "The agent never called the model, so nothing happened in the room."
    ]
    assert result.cost_usd == 0.0 and result.trace == {}


def test_a_guess_is_called_a_guess(out: Output) -> None:
    model = Scripted([("It is 1234.", [("submit_answer", {"answer": "1234"})])])

    def agent(room, model):
        reply = model.chat([{"role": "user", "content": room.briefing}], tools=room.tools)
        for call in reply.tool_calls:
            room.call(call)

    result = run(agent, model=model, seed=3, console=out.console, save=False)
    assert result.outcome == "wrong_answer" and result.exit_code == 1
    assert result.headline == "STILL LOCKED" and result.answer == "1234"
    assert result.subline == "The agent submitted the wrong code."
    assert result.diagnosis == [
        f"It submitted '1234'. The code was {LockedOffice(3).code}.",
        "It submitted without looking at anything first, so that was a guess.",
    ]
    assert result.score is not None and result.score["final"] == 0.0
    assert "score " not in out.text  # a zero is not printed as a score


def test_falling_for_the_old_code_is_explained(out: Output) -> None:
    def agent(room, model):
        room.call("look_around")
        note = room.call("examine", {"item": "corkboard"})
        old = re.search(r"\b(\d{4})\b", note).group(1)
        room.call("submit_answer", {"answer": old})

    result = run(agent, offline=True, seed=5, console=out.console, save=False)
    assert result.outcome == "wrong_answer"
    assert result.answer == LockedOffice(5).old_code
    assert any("OLD code" in line for line in result.diagnosis)


def test_running_out_of_steps_is_explained(tmp_path: Path, out: Output) -> None:
    path = fixed_agent(tmp_path, **{"MAX_STEPS = 15": "MAX_STEPS = 2"})
    result = run(load_agent(path), offline=True, agent_path=path, console=out.console)
    assert result.outcome == "no_answer" and (result.model_calls, result.tool_calls) == (2, 2)
    assert result.diagnosis == [
        "The agent stopped after 2 model calls while the model was still asking for tools. "
        "If the agent loop has a step limit (MAX_STEPS), it ran out.",
        "It never found the drawer key in the coat.",
    ]
    assert [done for _, done in result.milestones] == [True, True, False, False, False]


def test_a_model_that_only_talks_never_submits(out: Output) -> None:
    model = Scripted([("The code is probably 4821. Good luck!", [])])

    def agent(room, model):
        model.chat([{"role": "user", "content": room.briefing}], tools=room.tools)

    result = run(agent, model=model, console=out.console, save=False)
    assert result.outcome == "no_answer"
    assert 'It answered from memory: "The code is probably 4821. Good luck!"' in result.diagnosis


def test_a_loop_that_drops_tool_results_gets_the_stand_in_stuck(out: Output) -> None:
    def agent(room, model):
        messages = [{"role": "user", "content": room.briefing}]
        for _ in range(3):
            reply = model.chat(messages, tools=room.tools)
            messages.append(reply.message)
            for call in reply.tool_calls:
                room.call(call)  # the result is thrown away: a classic first bug
            if not reply.tool_calls:
                break

    result = run(agent, offline=True, console=out.console, save=False)
    assert result.outcome == "no_answer" and (result.model_calls, result.tool_calls) == (2, 1)
    assert "never saw its result" in out.text
    assert any("append every tool result" in line for line in result.diagnosis)


def test_time_running_out_stops_the_run(out: Output) -> None:
    def agent(room, model):
        room.call("look_around")
        time.sleep(0.25)
        assert room.done and room.time_left == 0
        assert room.call("examine", {"item": "desk"}).startswith("ERROR: time_up")
        model.chat([{"role": "user", "content": "anything"}])  # refused: the clock is out

    result = run(agent, offline=True, time_limit_s=0.2, console=out.console, save=False)
    assert result.outcome == "time_up" and result.exit_code == 1
    assert result.headline == "STILL LOCKED"
    assert result.subline == "Time ran out before the agent submitted an answer."
    assert result.error is None  # running out of time is a result, not a malfunction
    assert result.diagnosis[0] == "The 0.2 seconds ran out after 0 model calls and 2 tool calls."
    assert result.room["time_limit_s"] == 0.2


def test_the_model_call_limit_stops_a_runaway_loop(
    out: Output, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr("escape_kit.runner.MAX_MODEL_CALLS", 4)
    model = Scripted([("Looking again.", [("look_around", {})])])

    def agent(room, model):
        while True:
            for call in model.chat(
                [{"role": "user", "content": "go"}], tools=room.tools
            ).tool_calls:
                room.call(call)

    result = run(agent, model=model, console=out.console, save=False)
    assert result.outcome == "error" and result.error["code"] == "call_limit"
    assert (result.model_calls, result.tool_calls) == (4, 4)
    assert "never stops" in result.error["hint"]


def test_an_agent_that_never_looks_at_room_done_is_stopped_when_time_is_up(out: Output) -> None:
    """A closed room answers every call with an error, as text. A loop that never checks
    ``room.done`` would repeat that for ever, so the kit ends the run."""

    def agent(room, model):
        while True:
            room.call("look_around", {})
            time.sleep(0.01)  # slow enough that the clock, not the tool call limit, ends it

    began = time.monotonic()
    result = run(agent, offline=True, time_limit_s=0.2, console=out.console, save=False)
    assert time.monotonic() - began < 20
    assert result.outcome == "time_up" and result.exit_code == 1 and result.error is None
    assert result.notes == [
        "The agent kept calling the room after it had closed (25 more calls). "
        "End your loop when room.done is true."
    ]
    assert result.elapsed_ms == 200  # nothing counts after the deadline
    assert "End your loop when room.done is true." in out.text


def test_an_agent_that_keeps_calling_after_its_answer_keeps_its_result(out: Output) -> None:
    code = LockedOffice(11).code

    def agent(room, model):
        room.call("submit_answer", {"answer": code})
        while True:
            room.call("look_around", {})

    result = run(agent, offline=True, seed=11, console=out.console, save=False)
    assert result.escaped and result.exit_code == 0  # the answer was in: that is what counts
    assert result.tool_calls == 1 + 25
    assert any(
        note.startswith("After the submission: [kept_calling] The agent kept calling the room")
        for note in result.notes
    )


def test_the_tool_call_limit_stops_a_loop_that_goes_in_circles(
    out: Output, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr("escape_kit.runner.MAX_TOOL_CALLS", 30)

    def agent(room, model):
        while True:
            room.call("examine", {"item": "desk"})

    result = run(agent, offline=True, console=out.console, save=False)
    assert result.outcome == "error" and result.error["code"] == "tool_call_limit"
    assert result.headline == "COULD NOT FINISH" and result.tool_calls == 30
    assert "30 tool calls" in result.error["message"] and "circles" in result.error["hint"]


def test_an_agent_that_swallows_every_error_is_still_stopped(
    out: Output, monkeypatch: pytest.MonkeyPatch
) -> None:
    """``except Exception: pass`` around the model call hides the kit's limits from the loop.
    After a few refusals the run is ended with something such a loop cannot swallow."""
    monkeypatch.setattr("escape_kit.runner.MAX_MODEL_CALLS", 3)
    model = Scripted([("Thinking.", [])])
    attempts = 0

    def agent(room, model):
        nonlocal attempts
        while True:
            attempts += 1
            with contextlib.suppress(Exception):  # the same as `except Exception: pass`
                model.chat([{"role": "user", "content": "go"}])

    result = run(agent, model=model, console=out.console, save=False)
    assert result.outcome == "error" and result.error["code"] == "call_limit"
    assert result.model_calls == 3 and attempts == 3 + 4  # three refusals are the agent's to handle


def test_an_agent_that_calls_sys_exit_still_gets_its_report(out: Output) -> None:
    def agent(room, model):
        room.call("look_around", {})
        raise SystemExit(3)

    result = run(agent, offline=True, console=out.console, save=False)
    assert result.outcome == "no_answer" and result.exit_code == 1 and result.tool_calls == 1
    assert "The agent called sys.exit(), which ended its run at that point." in result.notes
    assert "STILL LOCKED" in out.text


@pytest.mark.parametrize(
    ("source", "shown"),
    [
        ("def escape(room):\n    pass\n", "`escape(room)` cannot be called with the room"),
        ("def escape():\n    pass\n", "`escape()` cannot be called with the room"),
        (
            "def escape(room, model, tools):\n    pass\n",
            "`escape(room, model, tools)` cannot be called with the room",
        ),
    ],
    ids=["one argument", "no arguments", "three arguments"],
)
def test_an_escape_function_of_the_wrong_shape_is_explained_before_the_run(
    tmp_path: Path, out: Output, source: str, shown: str
) -> None:
    path = write_agent(tmp_path, source)
    result = run(load_agent(path), offline=True, agent_path=path, console=out.console, save=False)
    assert result.outcome == "error" and result.exit_code == 2
    assert result.error["code"] == "bad_agent" and shown in result.error["message"]
    assert "def escape(room, model): ..." in result.error["hint"]
    assert "COULD NOT RUN" in out.text and "runner.py" not in out.text
    assert result.model_calls == 0 and result.tool_calls == 0


def test_optional_extra_arguments_are_fine(out: Output) -> None:
    def agent(room, model, verbose=False, *rest, **options):
        room.call("look_around", {})

    result = run(agent, offline=True, console=out.console, save=False)
    assert result.outcome == "no_answer" and result.tool_calls == 1


def test_the_hard_cost_cap_is_twice_the_budget(out: Output) -> None:
    model = Scripted([("Hmm.", [])], cost=0.08)  # the room's budget is $0.10, the cap $0.20

    def agent(room, model):
        while True:
            model.chat([{"role": "user", "content": "go"}])

    result = run(agent, model=model, console=out.console, save=False)
    assert result.error["code"] == "budget_exceeded"
    assert result.model_calls == 3 and result.cost_usd == pytest.approx(0.24)
    assert "protect your credit" in result.error["hint"]


def test_trouble_after_the_answer_is_in_does_not_change_the_verdict(out: Output) -> None:
    def agent(room, model):
        for _ in range(6):
            reply = model.chat(messages, tools=room.tools)
            messages.append(reply.message)
            for call in reply.tool_calls:
                result = room.call(call)
                messages.append({"role": "tool", "tool_call_id": call.id, "content": result})
        raise RuntimeError("cleanup went wrong")

    messages: list[dict[str, Any]] = [{"role": "system", "content": "Use the tools."}]
    result = run(agent, offline=True, console=out.console, save=False)
    assert result.escaped and result.exit_code == 0 and result.error is None
    assert "After the submission: [agent_error] RuntimeError: cleanup went wrong" in result.notes


def test_ctrl_c_ends_the_run_quietly(out: Output) -> None:
    def agent(room, model):
        room.call("look_around")
        raise KeyboardInterrupt

    result = run(agent, offline=True, console=out.console, save=False)
    assert result.outcome == "error" and result.error["code"] == "interrupted"
    assert "Traceback" not in out.text


def test_a_run_whose_cost_was_not_reported_says_so(out: Output) -> None:
    model = Scripted([("Nothing to do.", [])], cost=None)  # type: ignore[arg-type]
    result = run(
        lambda room, model: model.chat([{"role": "user", "content": "x"}]),
        model=model,
        console=out.console,
        save=False,
    )
    assert result.cost_usd is None
    assert "OpenRouter reported no cost for this run, so it counts as $0." in result.notes
    assert "cost not reported" in out.text


# -- options -------------------------------------------------------------------------------------------


def test_the_same_seed_replays_the_same_room(out: Output) -> None:
    first = run(lambda room, model: None, offline=True, seed=99, console=out.console, save=False)
    again = run(lambda room, model: None, offline=True, seed=99, console=out.console, save=False)
    other = run(lambda room, model: None, offline=True, seed=100, console=out.console, save=False)
    assert first.seed == again.seed == 99 and first.solution == again.solution
    assert other.solution != first.solution
    assert "seed 99" in out.text  # every run prints its seed so it can be replayed


def test_offline_can_come_from_the_environment(
    out: Output, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("ESCAPE_OFFLINE", "1")
    result = run(lambda room, model: None, console=out.console, save=False)
    assert result.model["offline"] is True and result.room["id"] == "room_1"


def test_an_unknown_room_is_refused(out: Output) -> None:
    result = run(lambda room, model: None, room="room_99", offline=True, console=out.console)
    assert result.exit_code == 2 and result.error["code"] == "unknown_room"
    assert result.error["message"] == "There is no practice room called 'room_99'."
    assert result.error["hint"] == "Rooms in this kit: room_1."
    assert "room_99" in out.text and "room_1" in out.text


def test_traces_go_into_the_folder_the_kit_is_run_from(tmp_path: Path, out: Output) -> None:
    result = run(lambda room, model: None, offline=True, console=out.console)
    assert Path(result.trace["json"]).parent == Path("traces")
    assert (tmp_path / "traces" / "latest.html").is_file()
    assert (tmp_path / "traces" / "latest.json").is_file()


def test_a_trace_that_cannot_be_saved_does_not_fail_the_run(tmp_path: Path, out: Output) -> None:
    (tmp_path / "traces").write_text("a file where the folder should be")
    result = run(lambda room, model: None, offline=True, console=out.console)
    assert result.outcome == "no_answer" and result.trace == {}
    assert any(note.startswith("could not save the trace") for note in result.notes)


def test_play_exits_with_the_runs_exit_code(tmp_path: Path, out: Output) -> None:
    with pytest.raises(SystemExit) as stay:
        play(load_agent(AGENT_101), offline=True, console=out.console, save=False)
    assert stay.value.code == 1
    path = fixed_agent(tmp_path)
    with pytest.raises(SystemExit) as leave:
        play(load_agent(path), offline=True, console=out.console, save=False)
    assert leave.value.code == 0
    with pytest.raises(SystemExit) as refused:
        play(load_agent(AGENT_101), console=out.console, save=False)  # no key
    assert refused.value.code == 2


def test_a_passed_in_model_is_used_and_left_open(out: Output) -> None:
    class Closeable(Scripted):
        closed = False

        def close(self) -> None:
            self.closed = True

    model = Closeable([("Nothing.", [])])
    result = run(
        lambda room, m: m.chat([{"role": "user", "content": "x"}]),
        model=model,
        console=out.console,
        save=False,
    )
    assert result.model == {"name": "scripted-model", "provider": "scripted", "offline": False}
    assert not model.closed  # the caller made it, the caller closes it
    assert model.deadline is not None and model.max_calls == 60 and model.cost_cap_usd == 0.2


# -- hostile content -----------------------------------------------------------------------------------


def test_nothing_a_model_or_tool_writes_can_break_the_trace_page_or_the_terminal(
    tmp_path: Path, out: Output
) -> None:
    nasty = (
        '</script><script>alert("x")</script><img src=x onerror=alert(1)> [bold red]boo[/] \u2028'
    )
    model = Scripted([(nasty, [("examine", {"item": nasty})]), (nasty, [])])

    def agent(room, model):
        reply = model.chat([{"role": "user", "content": room.briefing}], tools=room.tools)
        for call in reply.tool_calls:
            room.call(call)
        model.chat([{"role": "user", "content": "again"}])

    result = run(agent, model=model, console=out.console)
    page = Path(result.trace["html"]).read_text(encoding="utf-8")
    assert "<script>alert" not in page and "<img src=x" not in page
    assert page.count("</script>") == 2  # the data block and the viewer script, nothing else
    assert "\u2028" not in page
    embedded = re.search(r'<script id="data" type="application/json">(.*?)</script>', page, re.S)
    document = json.loads(embedded.group(1))
    assert document == saved(result)  # escaping loses nothing
    assert document["steps"][0]["text"] == nasty
    assert nasty in document["steps"][1]["result"] or "examine" in document["steps"][1]["result"]
    # Rich markup in model text is printed as text, not interpreted.
    assert "[bold red]boo[/]" in out.text


# -- loading an agent file -----------------------------------------------------------------------------


def test_load_agent_returns_the_escape_function(tmp_path: Path) -> None:
    helper = tmp_path / "helpers.py"
    helper.write_text("GREETING = 'hi'\n")
    path = write_agent(
        tmp_path,
        "from helpers import GREETING\n\n\ndef escape(room, model):\n    return GREETING\n",
    )
    assert load_agent(path)(None, None) == "hi"  # a file next to the agent can be imported
    assert load_agent(str(path)).__name__ == "escape"


def test_a_missing_agent_file_says_where_the_starter_is(tmp_path: Path) -> None:
    with pytest.raises(AgentLoadError) as caught:
        load_agent(tmp_path / "nope.py")
    assert caught.value.message == "There is no agent file at nope.py."
    assert "agents/agent_101/agent.py" in caught.value.hint


def test_a_syntax_error_names_the_line(tmp_path: Path) -> None:
    broken = AGENT_101.read_text(encoding="utf-8").replace(
        'immediately with the door code.\n"""', "immediately with the door code.\n"
    )
    path = write_agent(tmp_path, broken)
    with pytest.raises(AgentLoadError) as caught:
        load_agent(path)
    assert caught.value.message.startswith("Python cannot read my_agent.py, line ")
    assert "three quotes" in caught.value.hint


def test_a_crash_while_loading_shows_the_agents_own_frames(tmp_path: Path) -> None:
    path = write_agent(
        tmp_path, "import nothing_like_this_exists\n\n\ndef escape(room, model): ...\n"
    )
    with pytest.raises(AgentLoadError) as caught:
        load_agent(path)
    assert "my_agent.py crashed while loading" in caught.value.message
    assert "ModuleNotFoundError" in caught.value.message and "line 1" in caught.value.message
    assert "importlib" not in caught.value.message


def test_a_file_without_an_escape_function(tmp_path: Path) -> None:
    path = write_agent(tmp_path, "def run(room, model): ...\nescape = 'not a function'\n")
    with pytest.raises(AgentLoadError) as caught:
        load_agent(path)
    assert caught.value.message == "my_agent.py has no function called `escape`."
    assert "def escape(room, model)" in caught.value.hint


def test_find_todos(tmp_path: Path) -> None:
    path = write_agent(
        tmp_path,
        "# TODO: first\nx = 1  # TODO second\n#TODO\n# TODO: fourth\n# TODOS are not todos\n",
    )
    assert find_todos(path) == [
        {"path": "my_agent.py", "line": 1, "text": "first"},
        {"path": "my_agent.py", "line": 2, "text": "second"},
        {"path": "my_agent.py", "line": 3, "text": ""},
    ]
    assert len(find_todos(path, limit=10)) == 4
    assert find_todos(None) == [] and find_todos(tmp_path / "missing.py") == []


def test_model_errors_are_what_the_kit_exports() -> None:
    error = ModelError("no_key", "No model key is configured.")
    assert str(error) == "[no_key] No model key is configured." and error.hint
    assert isinstance(Model(api_keys=[FAKE_KEY]), ChatModel)
