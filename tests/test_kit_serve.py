"""``escape serve``: a practice room over Streamable HTTP, for agents built without the kit.

The room really listens on a loopback port here, and a real MCP client plays it.
"""

import asyncio
import json
import re
import socket
import threading
import time
from pathlib import Path
from typing import Any

import pytest
from conftest import Output
from mcp import Client

from escape_kit import serve as serve_module
from escape_kit.rooms import LockedOffice
from escape_kit.serve import HOST, serve

Calls = list[tuple[str, dict[str, Any]]]


class Served:
    """One ``serve()`` call on a background thread; the test plays the agent."""

    def __init__(self, **options: Any) -> None:
        self.options = {"port": 0, **options}
        self.out = Output()
        self.url = ""
        self.result: Any = None
        self._ready = threading.Event()
        self._thread = threading.Thread(target=self._serve, daemon=True)

    def _serve(self) -> None:
        self.result = serve(console=self.out.console, on_ready=self._on_ready, **self.options)

    def _on_ready(self, url: str) -> None:
        self.url = url
        self._ready.set()

    def __enter__(self) -> "Served":
        self._thread.start()
        assert self._ready.wait(15), "the room never came up"
        return self

    def __exit__(self, *exc: object) -> None:
        self._thread.join(20)
        assert not self._thread.is_alive(), "serve() did not return after the run ended"

    @property
    def port(self) -> int:
        return int(self.url.rsplit(":", 1)[1].split("/")[0])


def play(url: str, calls: Calls) -> tuple[str, list[str], list[tuple[bool, str]]]:
    """Connect like any MCP client would: ``(instructions, tool names, [(is_error, text)])``."""

    async def session() -> tuple[str, list[str], list[tuple[bool, str]]]:
        async with Client(url) as client:
            listing = await client.list_tools()
            answers = []
            for name, arguments in calls:
                result = await client.call_tool(name, arguments)
                answers.append((bool(result.is_error), result.content[0].text))
            return client.instructions or "", [tool.name for tool in listing.tools], answers

    return asyncio.run(session())


def solve(url: str) -> list[tuple[bool, str]]:
    """Walk the trail and submit the code read from the card."""

    async def session() -> list[tuple[bool, str]]:
        async with Client(url) as client:
            answers = []
            for item in (None, "corkboard", "coat", "drawer"):
                name, arguments = (
                    ("look_around", {}) if item is None else ("examine", {"item": item})
                )
                result = await client.call_tool(name, arguments)
                answers.append((bool(result.is_error), result.content[0].text))
            code = re.search(r"DOOR CODE[^\d]*(\d{4})", answers[-1][1]).group(1)
            final = await client.call_tool("submit_answer", {"answer": code})
            answers.append((bool(final.is_error), final.content[0].text))
            return answers

    return asyncio.run(session())


@pytest.fixture(autouse=True)
def _short_grace(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(serve_module, "GRACE_S", 0.05)


def test_an_agent_built_without_the_kit_can_escape_a_served_room(tmp_path: Path) -> None:
    with Served(seed=7) as served:
        assert served.url.startswith(f"http://{HOST}:") and served.url.endswith("/mcp")
        instructions, tools, _ = play(served.url, [])
        assert instructions == LockedOffice(7).briefing()  # the briefing is the MCP instructions
        assert tools == ["look_around", "examine", "submit_answer"]
        answers = solve(served.url)
        assert answers[-1][0] is False and answers[-1][1].startswith("CORRECT.")
    result = served.result

    assert result.escaped and result.exit_code == 0 and result.external
    assert result.answer == result.solution == LockedOffice(7).code
    assert result.tool_calls == 5 and result.model_calls == 0
    assert result.model == {"name": "your own agent", "provider": "external", "offline": False}
    assert result.score is None and any(note.startswith("No score") for note in result.notes)

    text = served.out.text
    assert "ROOM 1 · The Locked Office · open for one run" in text and served.url in text
    assert "The clock (120 s) starts at its first tool call" in text
    assert 'examine(item="coat")' in text and "ESCAPED" in text  # each call is shown live
    assert "model calls, tokens and cost: not visible to the room" in text

    document = json.loads(Path(result.trace["json"]).read_text(encoding="utf-8"))
    assert document["run"]["external"] is True
    steps = document["steps"]
    assert [step["kind"] for step in steps] == ["tool"] * 5
    assert [step["name"] for step in steps] == [
        "look_around",
        "examine",
        "examine",
        "examine",
        "submit_answer",
    ]
    assert steps[2]["arguments"] == {"item": "coat"} and "brass key" in steps[2]["result"]
    root = next(span for span in document["spans"] if span["kind"] == "AGENT")
    assert root["attributes"]["escape.served"] is True
    assert all(
        s["parent_span_id"] == root["span_id"] for s in document["spans"] if s["kind"] == "TOOL"
    )


def test_the_room_stops_listening_when_the_run_is_over() -> None:
    with Served(seed=1) as served:
        play(served.url, [("submit_answer", {"answer": "0000"})])
        port = served.port
    with pytest.raises(OSError), socket.create_connection((HOST, port), timeout=2):
        pass


def test_the_rules_hold_over_http(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(serve_module, "GRACE_S", 0.5)  # three more calls follow the answer
    with Served(seed=3) as served:
        _, _, answers = play(
            served.url,
            [
                ("look_around", {}),
                ("open_sesame", {}),
                ("examine", {}),
                ("submit_answer", {"answer": "1234"}),
                ("submit_answer", {"answer": " 1234 "}),
                ("submit_answer", {"answer": "4321"}),
                ("examine", {"item": "desk"}),
            ],
        )
    look, unknown, bad_arguments, first, replay, conflict, closed = answers
    assert look[0] is False and "office" in look[1]
    assert unknown[0] is True and "Unknown tool" in unknown[1]
    assert bad_arguments[0] is True and "item" in bad_arguments[1]
    assert first[0] is False and first[1].startswith("WRONG")
    assert replay == first  # the same answer again: the same verdict
    assert conflict[0] is True and "answer_conflict" in conflict[1]
    assert closed[0] is True and "room_closed" in closed[1]

    result = served.result
    assert result.outcome == "wrong_answer" and result.exit_code == 1
    assert result.diagnosis[0] == f"It submitted '1234'. The code was {LockedOffice(3).code}."
    assert "STILL LOCKED" in served.out.text
    assert "ERROR: answer_conflict" in served.out.text  # refused calls are shown too


def test_a_served_room_stays_up_while_the_agent_is_still_talking(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The room leaves after a quiet moment, not a fixed moment after the answer: calls that
    keep arriving for longer than the grace period all get a proper reply."""
    monkeypatch.setattr(serve_module, "GRACE_S", 0.4)

    async def session(url: str) -> list[str]:
        async with Client(url) as client:
            first = await client.call_tool("submit_answer", {"answer": "0000"})
            replies = [first.content[0].text]
            for _ in range(6):  # 0.9 s in all: more than twice the grace period
                await asyncio.sleep(0.15)
                late = await client.call_tool("examine", {"item": "desk"})
                replies.append(late.content[0].text)
            return replies

    with Served(seed=3) as served:
        replies = asyncio.run(session(served.url))
    assert replies[0].startswith("WRONG")
    assert len(replies) == 7 and all("room_closed" in reply for reply in replies[1:])
    assert served.result.outcome == "wrong_answer" and served.result.tool_calls == 7


def test_a_served_room_leaves_even_if_the_agent_never_stops(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(serve_module, "GRACE_S", 0.3)
    monkeypatch.setattr(serve_module, "LINGER_MAX_S", 0.6)

    async def session(url: str) -> int:
        answered = 0
        try:
            async with Client(url) as client:
                await client.call_tool("submit_answer", {"answer": "0000"})
                for _ in range(200):  # ten seconds of calls, if nothing stopped them
                    await asyncio.sleep(0.05)
                    await client.call_tool("examine", {"item": "desk"})
                    answered += 1
        except (Exception, BaseExceptionGroup):  # the room has left: connection refused
            pass
        return answered

    with Served(seed=3) as served:
        started = time.monotonic()
        answered = asyncio.run(session(served.url))
        served._thread.join(10)
        took = time.monotonic() - started
    assert not served._thread.is_alive() and took < 8
    assert 1 <= answered < 200
    assert served.result.outcome == "wrong_answer"


def test_a_served_room_closes_when_its_time_is_up() -> None:
    with Served(seed=3, time_limit_s=0.4) as served:
        play(served.url, [("look_around", {})])
    result = served.result
    assert result.outcome == "time_up" and result.exit_code == 1
    assert result.diagnosis == [
        "The 0.4 seconds ran out after 1 tool call.",
        "It never read the note on the corkboard.",
    ]


def test_an_unknown_room_is_refused(out: Output) -> None:
    result = serve("room_99", console=out.console, port=0)
    assert result.exit_code == 2 and result.error["code"] == "unknown_room" and result.external
    assert "COULD NOT START" in out.text and "room_1" in out.text


def test_a_busy_port_is_explained(out: Output) -> None:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as taken:
        taken.bind((HOST, 0))
        taken.listen(1)
        port = taken.getsockname()[1]
        result = serve(console=out.console, port=port)
    assert result.exit_code == 2 and result.error["code"] == "port_in_use"
    text = " ".join(out.text.split())
    assert f"Port {port} on 127.0.0.1 is not available" in text
    assert f"uv run escape serve --port {port + 1}" in text
