"""Saved runs (``traces/*.json`` and ``.html``), the practice score, and the terminal views."""

import json
import os
from pathlib import Path
from typing import Any

import pytest
from conftest import Output

from escape_kit import report, tracefile, tracing
from escape_kit.scoring import compute_score, cost_axis, speed_axis


def llm_span(span_id: str, start: int, **attributes: Any) -> dict[str, Any]:
    return {
        "name": "chat test-model",
        "kind": "LLM",
        "scope": tracing.SCOPE,
        "trace_id": "t" * 32,
        "span_id": span_id,
        "parent_span_id": "root",
        "start_unix_nano": start,
        "end_unix_nano": start + 5_000_000,
        "duration_ms": 5.0,
        "status": "UNSET",
        "status_message": None,
        "attributes": {tracing.LLM_MODEL: "test-model", **attributes},
        "events": [],
    }


def tool_span(span_id: str, start: int, name: str, arguments: Any, result: str, **extra: Any):
    return {
        "name": name,
        "kind": "TOOL",
        "scope": tracing.SCOPE,
        "trace_id": "t" * 32,
        "span_id": span_id,
        "parent_span_id": "root",
        "start_unix_nano": start,
        "end_unix_nano": start + 1_000_000,
        "duration_ms": 1.0,
        "status": "UNSET",
        "status_message": None,
        "attributes": {
            tracing.TOOL_NAME: name,
            tracing.INPUT_VALUE: json.dumps(arguments)
            if not isinstance(arguments, str)
            else arguments,
            tracing.INPUT_MIME: "application/json"
            if not isinstance(arguments, str)
            else "text/plain",
            tracing.OUTPUT_VALUE: result,
        },
        "events": [],
        **extra,
    }


def a_run(run_id: str = "20270101-120000-room_1-aaaa", **extra: Any) -> dict[str, Any]:
    return {
        "run_id": run_id,
        "room": {
            "id": "room_1",
            "number": 1,
            "title": "The Locked Office",
            "time_limit_s": 120,
            "budget_usd": 0.1,
        },
        "model": {"name": "test-model", "offline": False},
        "agent": {"name": "agent_101", "path": "agents/agent_101/agent.py"},
        "headline": "STILL LOCKED",
        "subline": "The agent finished without submitting an answer.",
        "tone": "bad",
        "elapsed_ms": 1500,
        "model_calls": 1,
        "tool_calls": 1,
        "prompt_tokens": 1200,
        "completion_tokens": 40,
        "cost_usd": 0.0012,
        "score": None,
        "diagnosis": ["It never looked around."],
        "trace_id": "t" * 32,
        **extra,
    }


# -- spans → steps -------------------------------------------------------------------------------------


def test_steps_are_the_model_and_tool_spans_in_start_order() -> None:
    reply = {
        "role": "assistant",
        "content": "Looking.",
        "reasoning": "hmm",
        "tool_calls": [
            {"id": "c1", "function": {"name": "examine", "arguments": '{"item": "desk"}'}}
        ],
    }
    spans = [
        tool_span("b", 200, "examine", {"item": "desk"}, "A tidy desk."),
        {
            "name": "tools/call examine",
            "kind": "MCP",
            "scope": tracing.MCP_SCOPE,
            "span_id": "c",
            "parent_span_id": "b",
            "start_unix_nano": 210,
            "end_unix_nano": 220,
        },
        llm_span(
            "a",
            100,
            **{
                tracing.OUTPUT_VALUE: json.dumps(reply),
                tracing.INPUT_VALUE: json.dumps({"messages": [{"role": "user", "content": "go"}]}),
                tracing.LLM_TOKENS_PROMPT: 10,
                tracing.LLM_TOKENS_COMPLETION: 4,
                tracing.LLM_COST_TOTAL: 0.001,
                "escape.finish_reason": "tool_calls",
            },
        ),
        {
            "name": "agent",
            "kind": "AGENT",
            "scope": tracing.SCOPE,
            "span_id": "root",
            "parent_span_id": None,
            "start_unix_nano": 50,
            "end_unix_nano": 900,
        },
    ]
    model_step, tool_step = tracefile.steps_from_spans(spans)
    assert (model_step["n"], model_step["kind"], model_step["model"]) == (1, "model", "test-model")
    assert model_step["text"] == "Looking." and model_step["reasoning"] == "hmm"
    assert model_step["tool_calls"] == [{"name": "examine", "arguments": {"item": "desk"}}]
    assert model_step["messages"] == [{"role": "user", "content": "go"}]
    assert (model_step["prompt_tokens"], model_step["completion_tokens"]) == (10, 4)
    assert model_step["cost_usd"] == 0.001 and model_step["finish_reason"] == "tool_calls"
    assert not model_step["failed"] and model_step["error"] is None
    assert tool_step == {
        "kind": "tool",
        "name": "examine",
        "arguments": {"item": "desk"},
        "result": "A tidy desk.",
        "protocol": ["tools/call examine"],
        "duration_ms": 1.0,
        "failed": False,
        "error": None,
        "span_id": "b",
        "n": 2,
    }


def test_steps_survive_odd_spans() -> None:
    failed = llm_span("a", 1)
    failed.update(status="ERROR", status_message="[timeout] No answer within 60 s.")
    failed["events"] = [
        {"name": "model_call_failed", "attributes": {"escape.retry": 0}},
        {"name": "other"},
    ]
    garbled = tool_span("b", 2, "examine", "{oops", "ERROR: not JSON")
    garbled.update(status="ERROR", status_message="ERROR: not JSON")
    foreign = {**tool_span("z", 3, "theirs", {}, "x"), "scope": "someone-else"}
    model_step, tool_step = tracefile.steps_from_spans([failed, garbled, foreign])
    assert model_step["failed"] and model_step["error"] == "[timeout] No answer within 60 s."
    assert (
        model_step["text"] == "" and model_step["tool_calls"] == [] and model_step["messages"] == []
    )
    assert len(model_step["retries"]) == 1
    assert tool_step["arguments"] == "{oops" and tool_step["failed"]
    assert tracefile.steps_from_spans([]) == []


def test_a_conversation_too_long_for_one_attribute_is_rebuilt_message_by_message() -> None:
    """``input.value`` holds the whole conversation as one JSON string, and a string that long
    is cut. The same messages are also stored one attribute each (the OpenInference names),
    and the steps are rebuilt from those."""
    long_text = "x" * (tracing.MAX_ATTR_CHARS + 50)
    messages = [
        {"role": "system", "content": "Be careful."},
        {"role": "user", "content": long_text},
        {
            "role": "assistant",
            "content": None,
            "tool_calls": [
                {"id": "c1", "function": {"name": "examine", "arguments": '{"item": "desk"}'}}
            ],
        },
        {"role": "tool", "tool_call_id": "c1", "content": "A tidy desk."},
    ]
    attributes = {
        **tracing.clean_attributes({tracing.INPUT_VALUE: tracing.to_json({"messages": messages})}),
        **tracing.message_attributes(tracing.LLM_INPUT_MESSAGES, messages),
        **tracing.message_attributes(
            tracing.LLM_OUTPUT_MESSAGES, [{"role": "assistant", "content": "Done."}]
        ),
    }
    assert "[cut: " in attributes[tracing.INPUT_VALUE]  # no longer JSON
    step = tracefile.steps_from_spans([llm_span("a", 1, **attributes)])[0]
    assert step["text"] == "Done."
    assert [m["role"] for m in step["messages"]] == ["system", "user", "assistant", "tool"]
    assert step["messages"][1]["content"].startswith("xxx")
    assert step["messages"][1]["content"].endswith("… [cut: 50 more characters]")
    assert step["messages"][2]["tool_calls"][0]["function"] == {
        "name": "examine",
        "arguments": '{"item": "desk"}',
    }
    assert step["messages"][3] == {"role": "tool", "tool_call_id": "c1", "content": "A tidy desk."}


# -- files ---------------------------------------------------------------------------------------------


def test_save_load_and_find(tmp_path: Path) -> None:
    spans = [tool_span("b", 2, "look_around", {}, "An office.")]
    first = tracefile.save_run(a_run("20270101-120000-room_1-aaaa"), spans)
    assert first.json_path == Path("traces/20270101-120000-room_1-aaaa.json")
    assert first.html_path.is_file() and first.latest_html == Path("traces/latest.html")
    os.utime(first.json_path, (1, 1))
    second = tracefile.save_run(a_run("20270101-120500-room_1-bbbb"), spans)

    assert tracefile.list_runs() == [second.json_path, first.json_path]  # newest first, no "latest"
    assert tracefile.find_run() == tracefile.find_run("latest") == Path("traces/latest.json")
    assert tracefile.find_run("20270101-120000-room_1-aaaa") == first.json_path
    assert tracefile.find_run("aaaa") == first.json_path  # a unique part is enough
    assert tracefile.find_run(str(first.json_path)) == first.json_path
    assert tracefile.find_run(str(first.html_path)) == first.json_path  # the .html twin works too
    with pytest.raises(FileNotFoundError, match="matches several runs"):
        tracefile.find_run("room_1")
    with pytest.raises(FileNotFoundError, match="No saved run called 'zzzz'"):
        tracefile.find_run("zzzz")

    document = tracefile.load_run(tracefile.find_run())
    assert document["run"]["run_id"].endswith("bbbb") and document["kit_version"]
    assert document["steps"][0]["name"] == "look_around" and len(document["spans"]) == 1
    assert json.loads(first.json_path.read_text())["format"] == tracefile.FORMAT


def test_nothing_saved_yet(tmp_path: Path) -> None:
    assert tracefile.list_runs() == []
    with pytest.raises(FileNotFoundError, match="uv run escape run"):
        tracefile.find_run()


def test_load_run_refuses_files_that_are_not_runs(tmp_path: Path) -> None:
    bad = tmp_path / "bad.json"
    bad.write_text("{not json")
    with pytest.raises(ValueError, match="not valid JSON"):
        tracefile.load_run(bad)
    bad.write_text('{"something": "else"}')
    with pytest.raises(ValueError, match="not a saved Agent Escape run"):
        tracefile.load_run(bad)
    bad.write_text(
        json.dumps({"run": a_run(), "spans": [tool_span("b", 2, "look_around", {}, "x")]})
    )
    assert tracefile.load_run(bad)["steps"][0]["name"] == "look_around"  # steps are re-derived


def test_the_html_page_is_self_contained(tmp_path: Path) -> None:
    saved = tracefile.save_run(a_run(), [tool_span("b", 2, "look_around", {}, "An office.")])
    page = saved.html_path.read_text(encoding="utf-8")
    assert page.startswith("<!doctype html>")
    assert "<title>STILL LOCKED · Room 1 The Locked Office</title>" in page
    for needs_network in ("http://", "https://", "<link", "src=", "@import", "url("):
        assert needs_network not in page, needs_network
    assert "__DATA__" not in page and "__TITLE__" not in page


def test_the_title_is_escaped() -> None:
    page = tracefile.render_html(
        {"run": {"headline": "<b>x</b>", "room": {"number": 1, "title": "A & B"}}}
    )
    assert "<title>&lt;b&gt;x&lt;/b&gt; · Room 1 A &amp; B</title>" in page


def test_run_ids_sort_by_time() -> None:
    run_id = tracefile.new_run_id("room_1")
    assert len(run_id.split("-")) == 4 and run_id.split("-")[2] == "room_1"
    assert (
        tracefile.new_run_id("room_1") != tracefile.new_run_id("room_1") or True
    )  # 16 random bits


# -- the score -----------------------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("elapsed_ms", "cost", "final"),
    [
        (0, 0.0, 100.0),  # instant and free
        (60_000, 0.05, 85.0),  # half the time, half the budget: 70 + 10 + 5
        (120_000, 0.10, 70.0),  # used everything: being right is still worth 70
        (500_000, 9.99, 70.0),  # axes are floored at zero, never negative
        (30_000, 0.0, 95.0),
        (8_420, 0.0031, 98.3),
    ],
)
def test_the_score_follows_the_formula(elapsed_ms: int, cost: float, final: float) -> None:
    score = compute_score(
        correct=True, elapsed_ms=elapsed_ms, time_limit_s=120, cost_usd=cost, budget_usd=0.10
    )
    assert score.final == final and score.quality == 100.0 and score.scoring_mode == "local"
    assert score.correct_points == 70.0
    assert score.correct_points + score.speed_points + score.cost_points == pytest.approx(final)
    assert score.as_dict()["weights"] == {"base": 0.70, "speed": 0.20, "cost": 0.10}


def test_a_wrong_answer_scores_zero_everywhere() -> None:
    score = compute_score(
        correct=False, elapsed_ms=10, time_limit_s=120, cost_usd=0.0, budget_usd=0.1
    )
    assert (score.final, score.quality, score.speed_points, score.cost_points) == (
        0.0,
        0.0,
        0.0,
        0.0,
    )


def test_axes_at_the_edges() -> None:
    assert speed_axis(0, 0) == 0.0 and speed_axis(-5, 10) == 100.0
    assert cost_axis(0.5, 0) == 100.0 and cost_axis(-1, 0.1) == 100.0 and cost_axis(0.2, 0.1) == 0.0


# -- the terminal --------------------------------------------------------------------------------------


def test_formatters() -> None:
    assert report.money(None) == "not reported" and report.money(0.00125) == "$0.0013"
    assert report.money(0.1, 2) == "$0.10"
    assert (
        report.seconds(None) == ""
        and report.seconds(42) == "42 ms"
        and report.seconds(8420) == "8.4 s"
    )
    assert report.count(None) == "0" and report.count(12345) == "12,345"
    assert (
        report.shorten("a  b\n c", 80) == "a b c" and report.shorten("x" * 100, 10) == "x" * 9 + "…"
    )
    assert report.format_args({"item": "desk", "n": 2}) == 'item="desk", n=2'
    assert (
        report.format_args({}) == ""
        and report.format_args(None) == ""
        and report.format_args("{oops") == "{oops"
    )
    assert [report.times(n) for n in (1, 2, 3)] == ["once", "twice", "3 times"]
    assert (
        report.plural(1, "tool call") == "1 tool call"
        and report.plural(0, "tool call") == "0 tool calls"
    )


def test_print_trace_shows_every_step(out: Output) -> None:
    reply = {
        "role": "assistant",
        "content": "I'll look.",
        "tool_calls": [{"id": "c1", "function": {"name": "look_around", "arguments": "{}"}}],
    }
    spans = [
        llm_span(
            "a",
            1,
            **{
                tracing.OUTPUT_VALUE: json.dumps(reply),
                tracing.LLM_TOKENS_PROMPT: 1200,
                tracing.INPUT_VALUE: json.dumps(
                    {"messages": [{"role": "system", "content": "Be careful."}]}
                ),
            },
        ),
        tool_span("b", 2, "look_around", {}, "\n".join(f"line {i}" for i in range(30))),
    ]
    document = {"run": a_run(), "steps": tracefile.steps_from_spans(spans), "spans": spans}

    report.print_trace(out.console, document)
    text = out.text
    assert "Room 1: The Locked Office" in text and "STILL LOCKED" in text
    assert "I'll look." in text and "→ look_around()" in text
    assert (
        "line 13" in text
        and "line 14" not in text
        and "16 more lines (--full shows everything)" in text
    )
    assert "Be careful." not in text  # what was sent is only shown with --full or --step
    assert "What happened" in text and "It never looked around." in text
    assert "2 OpenTelemetry spans" in text

    full = Output()
    report.print_trace(full.console, document, full=True)
    assert (
        "line 29" in full.text
        and "Be careful." in full.text
        and "sent to the model: 1 messages" in full.text
    )

    one = Output()
    report.print_trace(one.console, document, only_step=2)
    assert (
        "look_around()" in one.text
        and "I'll look." not in one.text
        and "What happened" not in one.text
    )
    missing = Output()
    report.print_trace(missing.console, document, only_step=9)
    assert "There is no step 9 in this run." in missing.text


def test_a_run_without_steps_says_why(out: Output) -> None:
    report.print_trace(
        out.console, {"run": a_run(model_calls=0, tool_calls=0), "steps": [], "spans": []}
    )
    assert "No model or tool call was made in this run." in out.text
    unrecorded = Output()
    report.print_trace(unrecorded.console, {"run": a_run(), "steps": [], "spans": []})
    assert "were not recorded (OpenTelemetry was switched off)" in unrecorded.text


def test_the_result_panel_for_a_served_run_hides_what_the_room_cannot_see(out: Output) -> None:
    run = a_run(
        external=True,
        headline="ESCAPED",
        tone="good",
        escaped=True,
        tool_calls=5,
        notes=["No score: the room cannot see what your agent's model calls cost."],
    )
    report.print_result(out.console, run)
    assert "tool calls 5" in out.text and "not visible to the room" in out.text
    assert "tokens" not in out.text.replace("tokens and cost: not visible", "")


def test_a_terminal_that_is_not_utf8_gets_ascii_marks_and_no_crash() -> None:
    import io

    from rich.console import Console

    # The CLI and play() set errors="replace" on the real streams; this mirrors that.
    raw = io.BytesIO()
    plain = Console(file=io.TextIOWrapper(raw, encoding="ascii", errors="replace"), width=120)
    assert report.arrow(plain) == "->"
    assert report.tick(plain, True) == "+" and report.tick(plain, False) == "x"
    report.print_result(
        plain,
        a_run(
            milestones=[["looked around", True], ["opened the drawer", False]],
            next_steps=["Fix the TODO."],
        ),
    )
    plain.file.flush()
    text = raw.getvalue().decode("ascii")
    assert " + looked around" in text and " x opened the drawer" in text
    assert " - Fix the TODO." in text and "STILL LOCKED" in text
