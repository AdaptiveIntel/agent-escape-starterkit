"""OpenTelemetry tracing for local runs.

Every run is one trace: a root ``AGENT`` span, with an ``LLM`` span for each
model call and a ``TOOL`` span for each tool call. Attribute names follow the
OpenInference conventions.

The kit collects each run's spans itself: they are what ``escape trace`` and
the saved ``traces/*.json`` show. Nothing is sent anywhere.

The MCP SDK emits its own spans through the global tracer. They join the same
trace as children of the ``TOOL`` span that caused them, tagged ``MCP``.
"""

import json
import logging
import threading
from collections.abc import Callable, Iterator, Mapping
from contextlib import contextmanager
from datetime import UTC, datetime
from typing import Any

from opentelemetry import trace
from opentelemetry.context import Context
from opentelemetry.sdk.resources import Resource
from opentelemetry.sdk.trace import ReadableSpan, SpanProcessor, TracerProvider
from opentelemetry.sdk.trace.sampling import ALWAYS_ON, ParentBased
from opentelemetry.trace import Span, Status, StatusCode, Tracer

#: Instrumentation scope of the spans the kit creates.
SCOPE = "agent-escape-starterkit"
#: Instrumentation scope of the spans the MCP SDK creates.
MCP_SCOPE = "mcp-python-sdk"

# OpenInference attribute names (https://github.com/Arize-ai/openinference).
SPAN_KIND = "openinference.span.kind"
KIND_AGENT, KIND_LLM, KIND_TOOL, KIND_MCP = "AGENT", "LLM", "TOOL", "MCP"
INPUT_VALUE, INPUT_MIME = "input.value", "input.mime_type"
OUTPUT_VALUE, OUTPUT_MIME = "output.value", "output.mime_type"
MIME_JSON, MIME_TEXT = "application/json", "text/plain"
SESSION_ID = "session.id"
AGENT_NAME = "agent.name"
LLM_MODEL = "llm.model_name"
LLM_PROVIDER = "llm.provider"
LLM_INVOCATION_PARAMETERS = "llm.invocation_parameters"
LLM_INPUT_MESSAGES = "llm.input_messages"
LLM_OUTPUT_MESSAGES = "llm.output_messages"
LLM_TOOLS = "llm.tools"
LLM_TOKENS_PROMPT = "llm.token_count.prompt"
LLM_TOKENS_COMPLETION = "llm.token_count.completion"
LLM_TOKENS_TOTAL = "llm.token_count.total"
LLM_TOKENS_REASONING = "llm.token_count.completion_details.reasoning"
LLM_COST_TOTAL = "llm.cost.total"
TOOL_NAME = "tool.name"
TOOL_PARAMETERS = "tool.parameters"
#: The cost attribute a live event's server uses (same value as ``llm.cost.total``).
ESCAPE_COST_USD = "escape.cost_usd"

#: Longest string stored in one span attribute; longer values are cut with a note.
MAX_ATTR_CHARS = 32_000

SpanDict = dict[str, Any]
SpanCallback = Callable[[SpanDict], None]


class Recorder:
    """The spans of one run, in the order they ended."""

    def __init__(self, on_span: SpanCallback | None = None) -> None:
        self.trace_id: int | None = None
        #: False when OpenTelemetry is switched off (``OTEL_SDK_DISABLED=true``).
        self.recording = True
        self.spans: list[SpanDict] = []
        self.on_span = on_span
        self._lock = threading.Lock()

    def add(self, span: SpanDict) -> None:
        with self._lock:
            self.spans.append(span)
        if self.on_span is not None:
            try:
                self.on_span(span)
            except Exception:  # a display problem must never break the agent's run
                logging.getLogger(__name__).debug("span callback failed", exc_info=True)

    def sorted(self) -> list[SpanDict]:
        """The spans in start order (parents before their children)."""
        with self._lock:
            return sorted(self.spans, key=lambda s: (s["start_unix_nano"], s["end_unix_nano"]))


class _Collector(SpanProcessor):
    """Hands each finished span to the :class:`Recorder` of its trace, if there is one."""

    def __init__(self) -> None:
        self._recorders: dict[int, Recorder] = {}
        self._lock = threading.Lock()

    def register(self, recorder: Recorder) -> None:
        if recorder.trace_id is not None:
            with self._lock:
                self._recorders[recorder.trace_id] = recorder

    def unregister(self, recorder: Recorder) -> None:
        with self._lock:
            self._recorders.pop(recorder.trace_id or 0, None)

    def on_end(self, span: ReadableSpan) -> None:
        context = span.get_span_context()
        if context is None:
            return
        with self._lock:
            recorder = self._recorders.get(context.trace_id)
        if recorder is not None:
            recorder.add(span_to_dict(span))


_lock = threading.Lock()
_provider: TracerProvider | None = None
_collector = _Collector()


def setup() -> TracerProvider:
    """Create (once) the tracer provider the kit records through.

    If your own code already installed an OpenTelemetry SDK provider, the kit
    adds its collector to that one, so your exporters see the kit's spans too.
    Otherwise the kit creates a provider and makes it the global one, which is
    how the MCP SDK's spans end up in the same trace.
    """
    global _provider
    with _lock:
        if _provider is not None:
            return _provider
        existing = trace.get_tracer_provider()
        if isinstance(existing, TracerProvider):
            existing.add_span_processor(_collector)
            _provider = existing
            return _provider

        provider = TracerProvider(
            resource=Resource.create({"service.name": SCOPE}), sampler=ParentBased(ALWAYS_ON)
        )
        provider.add_span_processor(_collector)
        trace.set_tracer_provider(provider)
        _provider = provider
        return _provider


def tracer() -> Tracer:
    from . import __version__

    return setup().get_tracer(SCOPE, __version__)


@contextmanager
def record_run(
    name: str, attributes: Mapping[str, Any], on_span: SpanCallback | None = None
) -> Iterator[tuple[Span, Recorder]]:
    """Open the root span of a run and collect every span of its trace."""
    recorder = Recorder(on_span)
    # A fresh context: each run is its own trace, whatever span happens to be active.
    with tracer().start_as_current_span(
        name, context=Context(), attributes=clean_attributes(attributes)
    ) as span:
        recorder.trace_id = span.get_span_context().trace_id
        recorder.recording = span.is_recording()
        _collector.register(recorder)
        try:
            yield span, recorder
        except BaseException as exc:
            span.set_status(Status(StatusCode.ERROR, f"{type(exc).__name__}: {exc}"[:500]))
            raise
    _collector.unregister(recorder)


# -- attribute helpers -----------------------------------------------------------------------


def clip(text: str, limit: int = MAX_ATTR_CHARS) -> str:
    if len(text) <= limit:
        return text
    return f"{text[:limit]}… [cut: {len(text) - limit} more characters]"


def to_json(value: Any) -> str:
    return json.dumps(value, ensure_ascii=False, default=str)


def clean_attributes(attributes: Mapping[str, Any]) -> dict[str, Any]:
    """Drop ``None`` values and clip long strings (OpenTelemetry attributes cannot be ``None``)."""
    cleaned: dict[str, Any] = {}
    for key, value in attributes.items():
        if value is None:
            continue
        if isinstance(value, str):
            cleaned[key] = clip(value)
        elif isinstance(value, bool | int | float):
            cleaned[key] = value
        else:
            cleaned[key] = clip(to_json(value))
    return cleaned


def message_attributes(prefix: str, messages: list[Mapping[str, Any]]) -> dict[str, Any]:
    """Flatten chat messages the OpenInference way: ``<prefix>.<i>.message.role`` and so on."""
    out: dict[str, Any] = {}
    for i, message in enumerate(messages):
        base = f"{prefix}.{i}.message"
        out[f"{base}.role"] = str(message.get("role", ""))
        content = message.get("content")
        if content is not None:
            out[f"{base}.content"] = content if isinstance(content, str) else to_json(content)
        if message.get("tool_call_id"):
            out[f"{base}.tool_call_id"] = str(message["tool_call_id"])
        for j, call in enumerate(message.get("tool_calls") or []):
            function = call.get("function") or {}
            call_base = f"{base}.tool_calls.{j}.tool_call"
            out[f"{call_base}.id"] = str(call.get("id", ""))
            out[f"{call_base}.function.name"] = str(function.get("name", ""))
            arguments = function.get("arguments", "")
            out[f"{call_base}.function.arguments"] = (
                arguments if isinstance(arguments, str) else to_json(arguments)
            )
    return clean_attributes(out)


def tool_schema_attributes(tools: list[Mapping[str, Any]] | None) -> dict[str, Any]:
    return clean_attributes(
        {f"{LLM_TOOLS}.{i}.tool.json_schema": to_json(tool) for i, tool in enumerate(tools or [])}
    )


def mark_error(span: Span, message: str) -> None:
    span.set_status(Status(StatusCode.ERROR, message[:500]))


# -- serialising -----------------------------------------------------------------------------


def _iso(nanos: int | None) -> str | None:
    if not nanos:
        return None
    moment = datetime.fromtimestamp(nanos / 1e9, tz=UTC)
    return moment.isoformat(timespec="milliseconds").replace("+00:00", "Z")


def _plain(value: Any) -> Any:
    if isinstance(value, tuple | list):
        return [_plain(v) for v in value]
    if isinstance(value, bytes):
        return value.decode("utf-8", "replace")
    return value


def span_to_dict(span: ReadableSpan) -> SpanDict:
    """One finished span as plain JSON-able data (the shape saved in ``traces/*.json``)."""
    context = span.get_span_context()
    attributes = {key: _plain(value) for key, value in (span.attributes or {}).items()}
    scope = span.instrumentation_scope.name if span.instrumentation_scope else ""
    start, end = span.start_time or 0, span.end_time or span.start_time or 0
    return {
        "name": span.name,
        "kind": attributes.get(SPAN_KIND) or (KIND_MCP if scope == MCP_SCOPE else span.kind.name),
        "scope": scope,
        "trace_id": f"{context.trace_id:032x}",
        "span_id": f"{context.span_id:016x}",
        "parent_span_id": f"{span.parent.span_id:016x}" if span.parent else None,
        "start_time": _iso(start),
        "end_time": _iso(end),
        "start_unix_nano": start,
        "end_unix_nano": end,
        "duration_ms": round((end - start) / 1e6, 1),
        "status": span.status.status_code.name,
        "status_message": span.status.description,
        "attributes": attributes,
        "events": [
            {
                "name": event.name,
                "time": _iso(event.timestamp),
                "attributes": {k: _plain(v) for k, v in (event.attributes or {}).items()},
            }
            for event in span.events
        ],
    }
