"""A small model client: one method, ``chat``, over the OpenAI chat-completions wire format.

It talks to OpenRouter, so one key reaches every model. The client does the
dull parts an agent needs and nothing else::

    model = Model()                                 # key(s) and model id from .env
    reply = model.chat(messages, tools=room.tools)
    reply.text          # what the model said ("" when it only asked for tools)
    reply.tool_calls    # the tools it asked for: .id, .name, .arguments
    reply.message       # the assistant message, ready to append to `messages`

What it takes care of:

* **Keys.** Read from ``OPENROUTER_API_KEY`` (several keys, comma-separated, are
  fine). When a key is rejected, out of credit or rate-limited the client moves
  on to the next one. Keys are sent to OpenRouter and nowhere else, and are
  never logged, traced or put in error messages.
* **Failures.** Everything that can go wrong is raised as :class:`ModelError`
  with a stable ``code`` and a ``hint`` that says what to do about it.
* **Limits.** A run's deadline, hard cost cap and call limit stop a runaway loop
  before it spends your credit.
* **Traces.** Every call is an OpenTelemetry ``LLM`` span with the messages, the
  tool calls, the token counts and the cost.

No sampling parameters are sent unless you pass them (``model.chat(..., temperature=0)``):
several current models reject them.
"""

import json
import time
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any
from urllib.parse import urlparse

import httpx
from opentelemetry import trace

from . import config, tracing

__all__ = ["ChatModel", "Model", "ModelError", "Reply", "RunStopped", "ToolCall", "Usage"]

#: Seconds a single request may take when the room's clock allows it.
DEFAULT_TIMEOUT_S = 60.0
#: Extra attempts after a timeout, a network error or a 5xx from the provider.
DEFAULT_MAX_RETRIES = 2
#: The longest the client will sleep before a retry; a longer wait is reported instead.
MAX_WAIT_S = 15.0
#: How often a run limit (time, cost, calls) may refuse a call before the run is ended.
REFUSALS_BEFORE_STOP = 3
_RATE_LIMIT_DEFAULT_WAIT_S = 10.0

_KEY_ERRORS = {401: "invalid_key", 402: "no_credit", 403: "forbidden", 429: "rate_limited"}
_TRANSIENT_STATUSES = frozenset({408, 500, 502, 503, 504, 520, 522, 524, 529})


def _hints() -> dict[str, str]:
    """What to do about each error code, with commands written the way this user types them."""
    return {
        "no_key": (
            f"{config.env_file_status()}\n"
            "Put your OpenRouter key in .env:  OPENROUTER_API_KEY=sk-or-v1-...\n"
            f"Create a key at {config.OPENROUTER_KEYS_URL}\n"
            f"No key yet? `{config.cmd('escape run --offline')}` plays the room with a stand-in."
        ),
        "wrong_key_type": (
            "OpenRouter keys start with sk-or-. This one does not (it may be a key for "
            "another provider), so the kit did not send it anywhere. "
            f"Create an OpenRouter key at {config.OPENROUTER_KEYS_URL}."
        ),
        "invalid_key": (
            "The key was not accepted. Check OPENROUTER_API_KEY in .env for a typo or a "
            f"missing character, or create a new key at {config.OPENROUTER_KEYS_URL}."
        ),
        "no_credit": (
            "This key has no credit left. Add credit at https://openrouter.ai/credits, "
            "add a second key, or use a free model:  ESCAPE_MODEL=openrouter/free"
        ),
        "forbidden": (
            "The provider refused this request for this key (a spending limit, a model the "
            "key may not use, or a content filter). The message above says which."
        ),
        "rate_limited": (
            "Wait a minute and run again, add a second key (comma-separated in "
            "OPENROUTER_API_KEY), or switch model with ESCAPE_MODEL."
        ),
        "bad_model": (
            "Check ESCAPE_MODEL: it must be a model id that supports tool calling "
            f"(browse {config.OPENROUTER_MODELS_URL}; "
            f"`{config.cmd('escape doctor')}` checks it for you)."
        ),
        "bad_request": "OpenRouter rejected the request. The message above is its reason.",
        "model_unavailable": (
            "The model's provider is having trouble. Run again, or pick another model with "
            "ESCAPE_MODEL."
        ),
        "timeout": (
            "The model took too long to answer. Run again, or pick a faster model with ESCAPE_MODEL."
        ),
        "network": (
            "Could not reach OpenRouter. Check your connection, then run again. "
            f"`{config.cmd('escape run --offline')}` works without a network."
        ),
        "bad_response": "OpenRouter answered with something that is not a chat completion.",
        "time_up": "The room's clock ran out. A faster model or fewer steps will get you there.",
        "budget_exceeded": (
            "The run hit its hard cost cap (twice the room's budget) and was stopped to "
            "protect your credit."
        ),
        "call_limit": (
            "The run hit the kit's safety limit on model calls. An agent loop that never "
            "stops is the usual cause."
        ),
    }


class ModelError(Exception):
    """A model call that could not be completed.

    ``code`` is stable and safe to branch on; ``message`` is what happened;
    ``hint`` is what to do about it. Neither ever contains a key.
    """

    def __init__(
        self, code: str, message: str, *, hint: str | None = None, status: int | None = None
    ) -> None:
        super().__init__(f"[{code}] {message}")
        self.code = code
        self.message = message
        self.hint = hint if hint is not None else _hints().get(code)
        self.status = status


class RunStopped(BaseException):  # noqa: N818
    """Ends a run that can no longer get anywhere, even through an ``except Exception``.

    Raised when an agent keeps calling a room that has closed, makes far more tool calls
    than any room needs, or keeps calling the model after a run limit refused it. It is not
    an ``Exception`` on purpose: a loop that swallows every error and carries on is exactly
    the loop that has to be stopped. The runner catches it and reports the run as usual.
    """

    def __init__(self, code: str, message: str, *, hint: str | None = None) -> None:
        super().__init__(f"[{code}] {message}")
        self.code = code
        self.message = message
        self.hint = hint


@dataclass(frozen=True, slots=True)
class ToolCall:
    """One tool the model asked for.

    ``arguments`` is a dict. On the rare occasion a model writes invalid JSON
    it is the raw string instead; ``room.call`` reports that back to the model
    as an error so it can try again.
    """

    id: str
    name: str
    arguments: dict[str, Any] | str


@dataclass(slots=True)
class Usage:
    """Token counts and cost. ``cost_usd`` is ``None`` when the endpoint does not report it."""

    prompt_tokens: int = 0
    completion_tokens: int = 0
    reasoning_tokens: int = 0
    cost_usd: float | None = None

    def add(self, other: "Usage") -> None:
        self.prompt_tokens += other.prompt_tokens
        self.completion_tokens += other.completion_tokens
        self.reasoning_tokens += other.reasoning_tokens
        if other.cost_usd is not None:
            self.cost_usd = (self.cost_usd or 0.0) + other.cost_usd


@dataclass(slots=True)
class Reply:
    """What one ``model.chat`` call returned."""

    #: The assistant message. Append it to your messages as it is.
    message: dict[str, Any]
    #: The assistant's text; ``""`` when it only asked for tools.
    text: str
    tool_calls: list[ToolCall]
    finish_reason: str | None = None
    usage: Usage = field(default_factory=Usage)
    #: The model that actually answered (a router such as ``openrouter/free`` picks one).
    model: str = ""
    #: The model's own reasoning text, when the provider returns it.
    reasoning: str = ""
    #: The provider's unmodified response body.
    raw: dict[str, Any] = field(default_factory=dict)


def _check_messages(messages: Any) -> None:
    """Catch the usual slips with ``messages`` before they turn into an obscure error."""
    example = "[{'role': 'user', 'content': '...'}]"
    if isinstance(messages, str | bytes | Mapping) or not isinstance(messages, Sequence):
        raise TypeError(
            f"model.chat(messages) takes a list of messages like {example}, "
            f"not a {type(messages).__name__}."
        )
    for index, message in enumerate(messages):
        if isinstance(message, Reply):
            raise TypeError(
                f"messages[{index}] is the Reply object itself. "
                "Append reply.message (the dict), not reply."
            )
        if not isinstance(message, Mapping):
            raise TypeError(
                f"messages[{index}] is a {type(message).__name__}; "
                f"every message is a dict like {example[1:-1]}."
            )


# -- parsing ---------------------------------------------------------------------------------


def _text_of(content: Any) -> str:
    if isinstance(content, str):
        return content
    if isinstance(content, list):  # some providers answer with a list of content parts
        return "".join(
            str(part.get("text", ""))
            for part in content
            if isinstance(part, dict) and part.get("type", "text") == "text"
        )
    return ""


def _int(value: Any) -> int:
    try:
        return max(0, int(value))
    except (TypeError, ValueError):
        return 0


def parse_usage(raw: Any) -> Usage:
    if not isinstance(raw, dict):
        return Usage()
    details = raw.get("completion_tokens_details")
    cost = raw.get("cost")
    return Usage(
        prompt_tokens=_int(raw.get("prompt_tokens")),
        completion_tokens=_int(raw.get("completion_tokens")),
        reasoning_tokens=_int(details.get("reasoning_tokens")) if isinstance(details, dict) else 0,
        cost_usd=float(cost)
        if isinstance(cost, int | float) and not isinstance(cost, bool)
        else None,
    )


def parse_reply(body: Mapping[str, Any], requested_model: str = "") -> Reply:
    """Turn a chat-completion response body into a :class:`Reply`."""
    choices = body.get("choices")
    if not isinstance(choices, list) or not choices or not isinstance(choices[0], dict):
        raise ModelError("bad_response", "The response has no choices.")
    choice = choices[0]
    raw_message = choice.get("message")
    if not isinstance(raw_message, dict):
        raise ModelError("bad_response", "The response has no assistant message.")

    wire_calls: list[dict[str, Any]] = []
    tool_calls: list[ToolCall] = []
    for index, call in enumerate(raw_message.get("tool_calls") or []):
        if not isinstance(call, dict):
            continue
        function = call.get("function") if isinstance(call.get("function"), dict) else {}
        name = str(function.get("name") or "")
        call_id = str(call.get("id") or f"call_{index}")
        raw_args = function.get("arguments")
        arguments: dict[str, Any] | str
        if isinstance(raw_args, dict):  # a few servers hand back an object instead of a string
            arguments, wire_args = raw_args, json.dumps(raw_args)
        else:
            wire_args = raw_args if isinstance(raw_args, str) else ""
            try:
                parsed = json.loads(wire_args) if wire_args.strip() else {}
            except ValueError:
                parsed = None
            arguments = parsed if isinstance(parsed, dict) else wire_args
        tool_calls.append(ToolCall(call_id, name, arguments))
        wire_calls.append(
            {"id": call_id, "type": "function", "function": {"name": name, "arguments": wire_args}}
        )

    # Only fields a chat-completions endpoint accepts back are kept. `reasoning_details`
    # must go back unchanged for models that reason between tool calls.
    message: dict[str, Any] = {"role": "assistant", "content": raw_message.get("content")}
    if wire_calls:
        message["tool_calls"] = wire_calls
    if raw_message.get("reasoning_details"):
        message["reasoning_details"] = raw_message["reasoning_details"]

    reasoning = raw_message.get("reasoning") or raw_message.get("reasoning_content") or ""
    finish = choice.get("finish_reason")
    return Reply(
        message=message,
        text=_text_of(raw_message.get("content")),
        tool_calls=tool_calls,
        finish_reason=str(finish) if finish is not None else None,
        usage=parse_usage(body.get("usage")),
        model=str(body.get("model") or requested_model),
        reasoning=reasoning if isinstance(reasoning, str) else "",
        raw=dict(body),
    )


# -- the shared part of every model ----------------------------------------------------------


class ChatModel:
    """Limits, accounting and tracing shared by the real client and the offline stand-in.

    Subclasses implement :meth:`_complete`, which returns one chat-completion
    response body for a request payload.
    """

    provider = "custom"

    def __init__(self, name: str) -> None:
        self.name = name
        #: Completed model calls.
        self.calls = 0
        #: Running totals for every call so far.
        self.usage = Usage()
        self.last_reply: Reply | None = None
        # Limits for one run; the runner sets them. ``None`` means no limit.
        self.deadline: float | None = None  # a time.monotonic() value
        self.cost_cap_usd: float | None = None
        self.max_calls: int | None = None
        self._refusals = 0
        self._clock: Callable[[], float] = time.monotonic

    # -- to implement ------------------------------------------------------------------------

    def _complete(self, payload: dict[str, Any], timeout_s: float) -> dict[str, Any]:
        raise NotImplementedError

    def preflight(self) -> None:
        """Raise :class:`ModelError` now if a call could not possibly succeed (no key, say)."""

    def close(self) -> None:
        """Release connections. Safe to call more than once."""

    def describe(self) -> str:
        """A short label for the run header."""
        return self.name

    # -- the public call ---------------------------------------------------------------------

    def time_left(self) -> float | None:
        return None if self.deadline is None else self.deadline - self._clock()

    def chat(
        self,
        messages: Sequence[Mapping[str, Any]],
        tools: Sequence[Mapping[str, Any]] | None = None,
        **params: Any,
    ) -> Reply:
        """Send the conversation, get the model's next message.

        ``messages`` and ``tools`` use the OpenAI chat-completions format
        (``room.tools`` is already in it). Extra keyword arguments such as
        ``temperature`` or ``parallel_tool_calls`` are passed through unchanged.
        Raises :class:`ModelError` when the call cannot be completed.
        """
        _check_messages(messages)
        try:
            self._check_limits()
        except ModelError as exc:
            # The first refusals are an error the agent may handle. An agent that swallows
            # them and keeps asking would spin for ever, so after a few the run is ended.
            self._refusals += 1
            if self._refusals > REFUSALS_BEFORE_STOP:
                raise RunStopped(exc.code, exc.message, hint=exc.hint) from None
            raise
        payload: dict[str, Any] = {"model": self.name, "messages": [dict(m) for m in messages]}
        payload.update(params)
        if tools:
            payload["tools"] = [dict(tool) for tool in tools]

        attributes: dict[str, Any] = {
            tracing.SPAN_KIND: tracing.KIND_LLM,
            tracing.LLM_MODEL: str(payload["model"]),
            tracing.LLM_PROVIDER: self.provider,
            tracing.LLM_INVOCATION_PARAMETERS: tracing.to_json(params) if params else None,
            tracing.INPUT_VALUE: tracing.to_json({"messages": payload["messages"]}),
            tracing.INPUT_MIME: tracing.MIME_JSON,
        }
        attributes.update(
            tracing.message_attributes(tracing.LLM_INPUT_MESSAGES, payload["messages"])
        )
        attributes.update(tracing.tool_schema_attributes(payload.get("tools")))
        with tracing.tracer().start_as_current_span(
            f"chat {payload['model']}", attributes=tracing.clean_attributes(attributes)
        ) as span:
            try:
                left = self.time_left()
                timeout_s = DEFAULT_TIMEOUT_S if left is None else max(1.0, left)
                body = self._complete(payload, timeout_s)
                reply = parse_reply(body, str(payload["model"]))
            except ModelError as exc:
                span.set_attribute("escape.error_code", exc.code)
                tracing.mark_error(span, f"[{exc.code}] {exc.message}")
                raise
            self.calls += 1
            self.usage.add(reply.usage)
            self.last_reply = reply
            shown = dict(reply.message)
            shown.pop("reasoning_details", None)
            if reply.reasoning:
                shown["reasoning"] = reply.reasoning
            done: dict[str, Any] = {
                tracing.LLM_MODEL: reply.model,
                tracing.OUTPUT_VALUE: tracing.to_json(shown),
                tracing.OUTPUT_MIME: tracing.MIME_JSON,
                tracing.LLM_TOKENS_PROMPT: reply.usage.prompt_tokens,
                tracing.LLM_TOKENS_COMPLETION: reply.usage.completion_tokens,
                tracing.LLM_TOKENS_TOTAL: reply.usage.prompt_tokens + reply.usage.completion_tokens,
                tracing.LLM_TOKENS_REASONING: reply.usage.reasoning_tokens or None,
                tracing.LLM_COST_TOTAL: reply.usage.cost_usd,
                tracing.ESCAPE_COST_USD: reply.usage.cost_usd,
                "escape.finish_reason": reply.finish_reason,
            }
            done.update(tracing.message_attributes(tracing.LLM_OUTPUT_MESSAGES, [reply.message]))
            span.set_attributes(tracing.clean_attributes(done))
        return reply

    def _check_limits(self) -> None:
        if self.max_calls is not None and self.calls >= self.max_calls:
            raise ModelError(
                "call_limit", f"This run already made {self.calls} model calls, the kit's limit."
            )
        spent = self.usage.cost_usd or 0.0
        if self.cost_cap_usd is not None and spent >= self.cost_cap_usd > 0:
            raise ModelError(
                "budget_exceeded",
                f"This run has spent ${spent:.4f}; the hard cap is ${self.cost_cap_usd:.2f}.",
            )
        left = self.time_left()
        if left is not None and left <= 0:
            raise ModelError("time_up", "The room's time limit has passed.")


# -- the real client -------------------------------------------------------------------------


@dataclass(slots=True)
class _Key:
    value: str
    #: Why this key will not be tried again in this process (``None``: still usable).
    dead: str | None = None
    #: ``time.monotonic()`` value before which a rate-limited key is left alone.
    resting_until: float = 0.0


class _Failure(Exception):
    """One failed HTTP attempt, classified so the retry loop knows what to do with it."""

    def __init__(
        self,
        code: str,
        message: str,
        *,
        status: int | None = None,
        scope: str = "fatal",  # "key" | "transient" | "fatal"
        retry_after_s: float | None = None,
    ) -> None:
        super().__init__(message)
        self.code = code
        self.message = message
        self.status = status
        self.scope = scope
        self.retry_after_s = retry_after_s


def _retry_after(response: httpx.Response) -> float | None:
    value = response.headers.get("retry-after", "").strip()
    try:
        return max(0.0, float(value))
    except ValueError:
        return None


def _error_text(error: Any) -> str:
    """The human message inside a provider error object, including OpenRouter's upstream detail."""
    if isinstance(error, str):
        return error
    if not isinstance(error, dict):
        return ""
    message = str(error.get("message") or "")
    metadata = error.get("metadata")
    if isinstance(metadata, dict):
        raw = metadata.get("raw")
        provider = metadata.get("provider_name")
        if isinstance(raw, str) and raw and raw not in message:
            message = f"{message} ({provider}: {raw})" if provider else f"{message} ({raw})"
    return message.strip()


def _classify(status: int, message: str, retry_after_s: float | None = None) -> _Failure:
    text = message or f"HTTP {status}"
    if status in _KEY_ERRORS:
        return _Failure(
            _KEY_ERRORS[status], text, status=status, scope="key", retry_after_s=retry_after_s
        )
    if status in _TRANSIENT_STATUSES:
        return _Failure(
            "model_unavailable", text, status=status, scope="transient", retry_after_s=retry_after_s
        )
    lowered = text.lower()
    if status == 404 or "not a valid model" in lowered or "no endpoints found" in lowered:
        return _Failure("bad_model", text, status=status)
    return _Failure("bad_request", text, status=status)


class Model(ChatModel):
    """A chat model on OpenRouter.

    With no arguments everything comes from the environment (and ``.env``):
    the model id from ``ESCAPE_MODEL``, the key or keys from
    ``OPENROUTER_API_KEY``.
    """

    provider = "openrouter"

    def __init__(
        self,
        name: str | None = None,
        *,
        api_keys: Sequence[str] | None = None,
        timeout_s: float = DEFAULT_TIMEOUT_S,
        max_retries: int = DEFAULT_MAX_RETRIES,
        transport: httpx.BaseTransport | None = None,
    ) -> None:
        super().__init__(config.model_name(name))
        self.base_url = config.OPENROUTER_BASE_URL
        if api_keys is None:
            api_keys = config.openrouter_keys()
        #: Values that cannot be OpenRouter keys (those start with ``sk-or-``; OpenRouter answers
        #: anything else with "Missing Authentication header"). Most likely a key for another
        #: provider, so it is never sent.
        self.rejected_keys = 0
        self._keys: list[_Key] = []
        for key in api_keys:
            if key.startswith("sk-or-"):
                self._keys.append(_Key(key))
            else:
                self.rejected_keys += 1
        self.timeout_s = timeout_s
        self.max_retries = max(0, max_retries)
        self._transport = transport
        self._http: httpx.Client | None = None
        self._sleep: Callable[[float], None] = time.sleep
        #: The provider's last complaint about a key, kept so later calls can repeat it.
        self._key_failure: _Failure | None = None

    # -- introspection -----------------------------------------------------------------------

    @property
    def key_count(self) -> int:
        return len(self._keys)

    def masked_keys(self) -> list[str]:
        return [config.mask_key(key.value) for key in self._keys]

    def describe(self) -> str:
        return self.name

    def _no_key(self) -> ModelError:
        if self.rejected_keys:
            return ModelError("wrong_key_type", "OPENROUTER_API_KEY is not an OpenRouter key.")
        return ModelError("no_key", "No model key is configured.")

    def preflight(self) -> None:
        if not self._keys:
            raise self._no_key()

    def close(self) -> None:
        if self._http is not None:
            self._http.close()
            self._http = None

    def __enter__(self) -> "Model":
        return self

    def __exit__(self, *exc: object) -> None:
        self.close()

    # -- one request -------------------------------------------------------------------------

    def _client(self) -> httpx.Client:
        if self._http is None:
            self._http = httpx.Client(transport=self._transport)
        return self._http

    def _post(self, payload: dict[str, Any], key: _Key, timeout_s: float) -> dict[str, Any]:
        headers = {"Content-Type": "application/json", "Authorization": f"Bearer {key.value}"}
        started = self._clock()
        try:
            # Streamed so the *total* time can be capped: httpx timeouts only bound the gaps
            # between bytes, and a provider may trickle keep-alive bytes for a long while.
            with self._client().stream(
                "POST",
                f"{self.base_url}/chat/completions",
                json=payload,
                headers=headers,
                timeout=httpx.Timeout(timeout_s, connect=min(10.0, timeout_s)),
            ) as response:
                chunks: list[bytes] = []
                for chunk in response.iter_bytes():
                    chunks.append(chunk)
                    if self._clock() - started > timeout_s:
                        raise httpx.ReadTimeout("total time exceeded")
                status_code = response.status_code
                retry_after_s = _retry_after(response)
        except httpx.TimeoutException as exc:
            raise _Failure(
                "timeout", f"No answer within {timeout_s:.0f} s.", scope="transient"
            ) from exc
        except httpx.HTTPError as exc:
            raise _Failure(
                "network",
                f"Could not reach {urlparse(self.base_url).netloc}: {type(exc).__name__}.",
                scope="transient",
            ) from exc

        try:
            body = json.loads(b"".join(chunks))
        except ValueError:
            body = None
        if status_code >= 400:
            message = _error_text(body.get("error")) if isinstance(body, dict) else ""
            raise _classify(status_code, message, retry_after_s)
        if not isinstance(body, dict):
            raise _Failure(
                "bad_response", "OpenRouter did not answer with JSON.", scope="transient"
            )
        # Providers can report an error inside a 200: at the top level, or in the first choice.
        error = body.get("error")
        if not error:
            choices = body.get("choices")
            if isinstance(choices, list) and choices and isinstance(choices[0], dict):
                error = choices[0].get("error")
        if error:
            code = error.get("code") if isinstance(error, dict) else None
            status = code if isinstance(code, int) and not isinstance(code, bool) else 502
            raise _classify(status, _error_text(error))
        return body

    # -- keys, retries and failover ----------------------------------------------------------

    def _usable_key(self) -> tuple[_Key, float]:
        """The key to try next and how long to wait for it (``0`` when it is ready now)."""
        if not self._keys:
            raise self._no_key()
        alive = [key for key in self._keys if key.dead is None]
        if not alive:
            raise self._final(
                self._key_failure
                or _Failure("invalid_key", "None of the configured keys can be used.", scope="key")
            )
        now = self._clock()
        ready = [key for key in alive if key.resting_until <= now]
        if ready:
            return ready[0], 0.0
        soonest = min(alive, key=lambda key: key.resting_until)
        return soonest, soonest.resting_until - now

    def _wait(self, seconds: float, failure: _Failure) -> None:
        """Sleep before a retry, unless that would be too long or run past the deadline."""
        left = self.time_left()
        if seconds > MAX_WAIT_S or (left is not None and seconds >= left):
            raise self._final(failure)
        if seconds > 0:
            self._sleep(seconds)

    def _final(self, failure: _Failure) -> ModelError:
        left = self.time_left()
        if left is not None and left <= 0:
            return ModelError(
                "time_up", "The room's time limit passed while waiting for the model."
            )
        tried = sum(1 for key in self._keys if key.dead is not None or key.resting_until > 0)
        message = failure.message
        if failure.scope == "key" and len(self._keys) > 1:
            message = f"{message} (tried {max(tried, 1)} of {len(self._keys)} keys)"
        return ModelError(failure.code, message, status=failure.status)

    def _complete(self, payload: dict[str, Any], timeout_s: float) -> dict[str, Any]:
        span = trace.get_current_span()
        retries = 0
        while True:
            key, wait_s = self._usable_key()
            if wait_s > 0:  # every usable key is rate-limited: wait for the first one back
                self._wait(
                    wait_s,
                    self._key_failure
                    or _Failure("rate_limited", "Every key is rate-limited.", scope="key"),
                )
            left = self.time_left()
            if left is not None and left <= 0:
                raise ModelError("time_up", "The room's time limit has passed.")
            budget_s = min(self.timeout_s, timeout_s if left is None else max(1.0, left))
            try:
                return self._post(payload, key, budget_s)
            except _Failure as failure:
                span.add_event(
                    "model_call_failed",
                    {
                        "escape.error_code": failure.code,
                        "http.status_code": failure.status or 0,
                        "escape.key_number": self._keys.index(key) + 1,
                        "escape.retry": retries,
                    },
                )
                if failure.scope == "key":
                    self._key_failure = failure
                    if failure.code == "rate_limited":
                        rest = failure.retry_after_s
                        key.resting_until = self._clock() + (
                            rest if rest is not None else _RATE_LIMIT_DEFAULT_WAIT_S
                        )
                    else:
                        key.dead = failure.code
                    now = self._clock()
                    if any(k.dead is None and k.resting_until <= now for k in self._keys):
                        continue  # another key is ready right now
                    if failure.code == "rate_limited" and retries < self.max_retries:
                        retries += 1
                        continue  # the top of the loop waits for the key to come back
                    raise self._final(failure) from None
                if failure.scope == "transient" and retries < self.max_retries:
                    retries += 1
                    backoff = failure.retry_after_s
                    self._wait(
                        backoff if backoff is not None else 0.5 * 3 ** (retries - 1), failure
                    )
                    continue
                raise self._final(failure) from None
