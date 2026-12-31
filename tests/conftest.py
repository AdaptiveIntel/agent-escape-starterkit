"""Shared fixtures for the starter-kit tests (the model provider is mocked; no network)."""

import io
import json
import re
import socket
from pathlib import Path
from typing import Any

import httpx
import pytest
from rich.console import Console

#: Everything the kit reads from the environment; each test starts with none of it set.
ENV_VARS = (
    "OPENROUTER_API_KEY",
    "OPENROUTER_API_KEYS",
    "ESCAPE_MODEL",
    "ESCAPE_OFFLINE",
    "OTEL_SDK_DISABLED",
)

#: A syntactically plausible OpenRouter key. It is made up; no test sends it anywhere real.
FAKE_KEY = "sk-or-v1-" + "ab12" * 16
OTHER_FAKE_KEY = "sk-or-v1-" + "cd34" * 16
OPENROUTER = "https://openrouter.ai/api/v1"


KIT = Path(__file__).resolve().parents[1]
AGENT_101 = KIT / "agents" / "agent_101" / "agent.py"

#: Instructions that fix Agent 101. The README prints the same text; a docs test keeps them equal.
FIXED_INSTRUCTIONS = """\
You are locked in a room and have to find the door code.
Use your tools: look around first, then examine anything that might hold a clue,
and follow each clue to the next one. Never guess.
Call submit_answer only when you have found the current code. You get one try.
"""

_INSTRUCTIONS_BLOCK = re.compile(r'INSTRUCTIONS = """\\\n.*?"""', re.DOTALL)


def with_instructions(source: str, instructions: str) -> str:
    """Agent 101's source with its ``INSTRUCTIONS`` replaced: what an attendee does by hand."""
    block = 'INSTRUCTIONS = """\\\n' + instructions + '"""'
    changed, count = _INSTRUCTIONS_BLOCK.subn(lambda _: block, source)
    assert count == 1, "agent.py should have exactly one INSTRUCTIONS block"
    return changed


class Output:
    """A console that prints into memory, wide enough that nothing wraps."""

    def __init__(self, width: int = 250) -> None:
        self.console = Console(file=io.StringIO(), width=width, force_terminal=False)

    @property
    def text(self) -> str:
        return self.console.file.getvalue()  # type: ignore[attr-defined]


@pytest.fixture
def out() -> Output:
    return Output()


def completion(
    content: Any = "hello",
    *,
    tool_calls: list[dict[str, Any]] | None = None,
    cost: float | None = 0.0002,
    model: str = "anthropic/claude-haiku-5.5",
    **message_extra: Any,
) -> dict[str, Any]:
    """A chat-completion response body, the way OpenRouter sends one."""
    message: dict[str, Any] = {"role": "assistant", "content": content, **message_extra}
    if tool_calls is not None:
        message["tool_calls"] = tool_calls
    usage: dict[str, Any] = {"prompt_tokens": 120, "completion_tokens": 30, "total_tokens": 150}
    if cost is not None:
        usage["cost"] = cost
    return {
        "id": "gen-1",
        "object": "chat.completion",
        "model": model,
        "choices": [
            {
                "index": 0,
                "message": message,
                "finish_reason": "tool_calls" if tool_calls else "stop",
            }
        ],
        "usage": usage,
    }


def tool_call(name: str, arguments: Any, call_id: str = "call_a") -> dict[str, Any]:
    wire = arguments if isinstance(arguments, str) else json.dumps(arguments)
    return {"id": call_id, "type": "function", "function": {"name": name, "arguments": wire}}


def provider_error(status: int, message: str, **metadata: Any) -> httpx.Response:
    """An OpenRouter error response: ``{"error": {"code", "message", "metadata"}}``."""
    error: dict[str, Any] = {"code": status, "message": message}
    if metadata:
        error["metadata"] = metadata
    return httpx.Response(status, json={"error": error})


def careful_model(request: httpx.Request) -> httpx.Response:
    """A stand-in for a model that plays Room 1 properly, for mocked chat-completion routes.

    It reads only what a model could: the tool results in the request.
    """
    body = json.loads(request.content)
    results = [m.get("content") or "" for m in body["messages"] if m.get("role") == "tool"]
    script = [
        ("look_around", {}),
        ("examine", {"item": "corkboard"}),
        ("examine", {"item": "coat"}),
        ("examine", {"item": "drawer"}),
    ]
    step = len(results)
    if step < len(script):
        name, arguments = script[step]
    elif step == len(script):
        found = re.search(r"DOOR CODE[^\d]*(\d{4})", results[-1])
        name, arguments = "submit_answer", {"answer": found.group(1) if found else "0000"}
    else:
        return httpx.Response(200, json=completion("I am out.", cost=0.001))
    call = tool_call(name, arguments, f"call_{step + 1}")
    return httpx.Response(200, json=completion(f"Step {step + 1}.", tool_calls=[call], cost=0.001))


@pytest.fixture(autouse=True)
def _isolated_env(monkeypatch: pytest.MonkeyPatch, tmp_path) -> None:
    for name in ENV_VARS:
        # Set-then-delete, so the teardown puts back the pre-test state even when the code under
        # test loads a .env file straight into os.environ.
        monkeypatch.setenv(name, "")
        monkeypatch.delenv(name)
    # Hints name commands the way the user started the kit; the tests expect the `uv run` form.
    monkeypatch.setenv("UV_RUN_RECURSION_DEPTH", "1")
    monkeypatch.chdir(tmp_path)  # the CLI loads ./.env; never pick up a developer's file
    # ...nor the .env in the kit folder, which may hold a real model key.
    monkeypatch.setattr("escape_kit.config.env_files", lambda: [Path.cwd() / ".env"])


_LOOPBACK = ("127.0.0.1", "::1", "localhost")


@pytest.fixture(autouse=True)
def _no_real_network(monkeypatch: pytest.MonkeyPatch) -> None:
    """A forgotten mock must fail loudly, not call a real service (or spend a real key)."""
    real_connect = socket.socket.connect
    real_getaddrinfo = socket.getaddrinfo

    def connect(self: socket.socket, address: Any, *args: Any) -> Any:
        if isinstance(address, tuple) and address[0] not in _LOOPBACK:
            raise RuntimeError(f"a test tried to reach the network: {address!r}")
        return real_connect(self, address, *args)

    def getaddrinfo(host: Any, *args: Any, **kwargs: Any) -> Any:
        name = host.decode() if isinstance(host, bytes) else host
        if name is not None and name not in _LOOPBACK:
            raise RuntimeError(f"a test tried to look up a network host: {name!r}")
        return real_getaddrinfo(host, *args, **kwargs)

    monkeypatch.setattr(socket.socket, "connect", connect)
    monkeypatch.setattr(socket, "getaddrinfo", getaddrinfo)
