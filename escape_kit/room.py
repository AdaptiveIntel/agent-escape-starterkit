"""The room as your agent sees it: a briefing, a list of tools, and a way to call them.

::

    room.briefing            # what the room is and what to submit
    room.tools               # the room's tools, ready to hand to model.chat(tools=...)
    room.call(name, args)    # run one tool, get its result as text
    room.done                # True once an answer was submitted or time ran out
    room.time_left           # seconds on the clock

Under the hood this is a Model Context Protocol client talking to the room's
MCP server: ``room.tools`` is what ``tools/list`` returned and ``room.call``
sends ``tools/call``. The agent side is plain synchronous Python; the protocol
work happens on a background event loop.

``room.call`` never raises for something the model can fix. An unknown tool,
bad arguments, a closed room: each comes back as text starting with ``ERROR:``,
so you can hand it straight to the model and let it try again.
"""

import json
import re
from contextlib import ExitStack
from typing import Any

from anyio.from_thread import BlockingPortal, start_blocking_portal
from mcp import Client

from . import tracing
from .model import RunStopped, ToolCall
from .rooms.base import PracticeRoom, RoomInfo

__all__ = ["Room"]

_SDK_ERROR_PREFIX = re.compile(r"^Error executing tool [^:]+: ")
_PYDANTIC_FOOTER = re.compile(r"\n\s*For further information visit \S+")
_UNSAFE_NAME = re.compile(r"[^A-Za-z0-9_-]")
_VALIDATION_HEADER = re.compile(r"^\d+ validation errors? for \S+\n")
_VALIDATION_TYPE = re.compile(r"\s*\[type=[^\]]*\]\s*$")


def _strip_titles(schema: Any) -> Any:
    """Drop the ``title`` annotations pydantic adds; they cost tokens and say nothing new."""
    if isinstance(schema, dict):
        return {
            key: _strip_titles(value)
            for key, value in schema.items()
            if not (key == "title" and isinstance(value, str))
        }
    if isinstance(schema, list):
        return [_strip_titles(item) for item in schema]
    return schema


def _openai_name(name: str, taken: set[str]) -> str:
    """MCP tool names may contain dots; chat-completions function names may not."""
    safe = _UNSAFE_NAME.sub("_", name)[:64] or "tool"
    candidate, n = safe, 2
    while candidate in taken:
        suffix = f"_{n}"
        candidate, n = safe[: 64 - len(suffix)] + suffix, n + 1
    taken.add(candidate)
    return candidate


def _parse_arguments(arguments: Any) -> tuple[dict[str, Any], str | None]:
    """``(arguments, problem)``: models send a dict, a JSON string, or now and then garbage."""
    if arguments is None or arguments == "":
        return {}, None
    if isinstance(arguments, dict):
        return arguments, None
    if isinstance(arguments, str):
        try:
            parsed = json.loads(arguments)
        except ValueError as exc:
            return {}, f"the arguments were not valid JSON ({exc}). Send a JSON object."
        if parsed is None:
            return {}, None
        if isinstance(parsed, dict):
            return parsed, None
    return {}, 'the arguments must be a JSON object, for example {"item": "desk"}.'


def _tidy_validation(text: str) -> str:
    """Pydantic's report on bad arguments, as one line a model (and a person) can act on.

    ``1 validation error for examineArguments / item / Field required [type=missing]``
    becomes ``bad arguments: item: Field required``.
    """
    if not _VALIDATION_HEADER.match(text):
        return text
    problems: list[str] = []
    field = ""
    for line in _VALIDATION_HEADER.sub("", text, count=1).splitlines():
        if not line.strip():
            continue
        if line[:1].isspace():
            message = _VALIDATION_TYPE.sub("", line.strip())
            problems.append(f"{field}: {message}" if field else message)
            field = ""
        else:
            field = line.strip()
    return "bad arguments: " + "; ".join(problems) if problems else text


def _result_text(result: Any) -> str:
    parts = []
    for block in getattr(result, "content", None) or []:
        text = getattr(block, "text", None)
        parts.append(text if isinstance(text, str) else f"[{getattr(block, 'type', 'content')}]")
    return "\n".join(parts)


class Room:
    """A practice room, opened for one run. Use it as a context manager, or call ``close()``."""

    def __init__(self, backend: PracticeRoom) -> None:
        self.backend = backend
        self.info: RoomInfo = backend.info
        self.briefing: str = ""
        #: The tools in chat-completions format: ``{"type": "function", "function": {...}}``.
        self.tools: list[dict[str, Any]] = []
        #: The same tools exactly as the MCP server listed them.
        self.mcp_tools: list[Any] = []
        #: Tool calls made through this object.
        self.calls = 0
        # Limits for one run; the runner sets them. ``None`` means no limit.
        #: The most tool calls one run may make.
        self.max_calls: int | None = None
        #: How many calls a room that has closed still answers before the run is ended.
        self.max_calls_after_close: int | None = None
        self._calls_after_close = 0
        self._mcp_names: dict[str, str] = {}
        self._stack: ExitStack | None = None
        self._portal: BlockingPortal | None = None
        self._client: Client | None = None

    # -- lifecycle -----------------------------------------------------------------------------

    def open(self) -> "Room":
        """Connect to the room's MCP server and discover its tools."""
        if self._stack is not None:
            return self
        stack = ExitStack()
        try:
            portal = stack.enter_context(start_blocking_portal())
            client = stack.enter_context(
                portal.wrap_async_context_manager(Client(self.backend.mcp_server()))
            )
            listing = portal.call(client.list_tools)
        except BaseException:
            stack.close()
            raise
        self._stack, self._portal, self._client = stack, portal, client
        self.mcp_tools = list(listing.tools)
        self.briefing = client.instructions or self.backend.briefing()
        taken: set[str] = set()
        self.tools = []
        for mcp_tool in self.mcp_tools:
            name = _openai_name(mcp_tool.name, taken)
            self._mcp_names[name] = mcp_tool.name
            parameters = _strip_titles(dict(mcp_tool.input_schema or {}))
            parameters.setdefault("type", "object")
            parameters.setdefault("properties", {})
            self.tools.append(
                {
                    "type": "function",
                    "function": {
                        "name": name,
                        "description": mcp_tool.description or "",
                        "parameters": parameters,
                    },
                }
            )
        return self

    def close(self) -> None:
        stack, self._stack, self._portal, self._client = self._stack, None, None, None
        if stack is not None:
            stack.close()

    def __enter__(self) -> "Room":
        return self.open()

    def __exit__(self, *exc: object) -> None:
        self.close()

    # -- what an agent uses --------------------------------------------------------------------

    @property
    def tool_names(self) -> list[str]:
        return [tool["function"]["name"] for tool in self.tools]

    @property
    def done(self) -> bool:
        """True once an answer was submitted or the time ran out. Nothing more can be done."""
        return self.backend.closed

    @property
    def time_left(self) -> float:
        """Seconds left on the room's clock."""
        return self.backend.time_left

    def _stop_a_runaway_loop(self) -> None:
        """End the run when the agent is plainly going round in circles.

        A closed room answers every call with ``ERROR: ...``, which a loop that never looks at
        ``room.done`` would repeat for ever. So would a loop that asks for the same tools
        again and again without submitting.
        """
        if self.backend.closed:
            self._calls_after_close += 1
            limit = self.max_calls_after_close
            if limit is not None and self._calls_after_close > limit:
                raise RunStopped(
                    "kept_calling",
                    f"The agent kept calling the room after it had closed ({limit} more calls).",
                    hint="End your loop when room.done is true.",
                )
        elif self.max_calls is not None and self.calls >= self.max_calls:
            raise RunStopped(
                "tool_call_limit",
                f"This run already made {self.calls} tool calls, the kit's limit, "
                "without submitting an answer.",
                hint="An agent that calls its tools over and over is going in circles. "
                "The trace shows what it kept asking for.",
            )

    def call(self, name: str | ToolCall, arguments: Any = None) -> str:
        """Run one tool and return its result as text.

        ``arguments`` is the dict (or JSON string) the model produced. You can
        also pass the model's :class:`~escape_kit.ToolCall` on its own:
        ``room.call(call)``. Problems the model can fix come back as text that
        starts with ``ERROR:``.
        """
        if isinstance(name, ToolCall):
            name, arguments = name.name, name.arguments
        name = str(name)
        if self._portal is None or self._client is None:
            raise RuntimeError(
                "The room is not open. Use `with Room(...) as room:` or room.open()."
            )
        self._stop_a_runaway_loop()
        self.calls += 1
        parsed, problem = _parse_arguments(arguments)
        attributes = {
            tracing.SPAN_KIND: tracing.KIND_TOOL,
            tracing.TOOL_NAME: name,
            tracing.TOOL_PARAMETERS: tracing.to_json(parsed),
            tracing.INPUT_VALUE: tracing.to_json(parsed) if not problem else str(arguments),
            tracing.INPUT_MIME: tracing.MIME_JSON if not problem else tracing.MIME_TEXT,
        }
        with tracing.tracer().start_as_current_span(
            name or "tool", attributes=tracing.clean_attributes(attributes)
        ) as span:
            failed = True
            if problem:
                text = f"ERROR: {name}: {problem}"
            else:
                try:
                    result = self._portal.call(
                        self._client.call_tool, self._mcp_names.get(name, name), parsed
                    )
                except Exception as exc:  # a protocol failure; the model may still recover
                    text = f"ERROR: the call to {name} failed: {type(exc).__name__}: {exc}"
                else:
                    text = _result_text(result)
                    failed = bool(result.is_error)
                    if failed:
                        text = _PYDANTIC_FOOTER.sub("", _SDK_ERROR_PREFIX.sub("", text))
                        tidied = _tidy_validation(text)
                        if tidied != text:
                            text = f"{name}: {tidied}"
                        elif text.startswith("Unknown tool"):
                            text = f"{text}. Your tools are: {', '.join(self.tool_names)}."
                        text = f"ERROR: {text}"
            if failed:
                tracing.mark_error(span, text)
            span.set_attributes(
                tracing.clean_attributes(
                    {tracing.OUTPUT_VALUE: text, tracing.OUTPUT_MIME: tracing.MIME_TEXT}
                )
            )
        return text
