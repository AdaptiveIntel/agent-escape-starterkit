"""The model client against a mocked OpenRouter: keys, failover, retries, limits, parsing.

No test here reaches the network (conftest blocks it) and every key is made up.
"""

import json
from typing import Any

import httpx
import pytest
import respx
from conftest import FAKE_KEY, OPENROUTER, OTHER_FAKE_KEY, completion, provider_error, tool_call

from escape_kit import Model, ModelError, tracing
from escape_kit.model import MAX_WAIT_S, ChatModel, parse_reply, parse_usage

CHAT = f"{OPENROUTER}/chat/completions"
MESSAGES = [{"role": "user", "content": "hi"}]
TOOLS = [
    {
        "type": "function",
        "function": {
            "name": "look_around",
            "description": "Look.",
            "parameters": {"type": "object"},
        },
    }
]


class FakeClock:
    """A clock that only moves when something sleeps on it."""

    def __init__(self) -> None:
        self.now = 1000.0
        self.sleeps: list[float] = []

    def __call__(self) -> float:
        return self.now

    def sleep(self, seconds: float) -> None:
        self.sleeps.append(seconds)
        self.now += seconds


def make_model(*keys: str, **options: Any) -> tuple[Model, FakeClock]:
    model = Model(api_keys=list(keys), **options)
    clock = FakeClock()
    model._clock = clock
    model._sleep = clock.sleep
    return model, clock


def sent(route: respx.Route, index: int = -1) -> dict[str, Any]:
    return json.loads(route.calls[index].request.content)


def bearer(route: respx.Route, index: int = -1) -> str:
    return route.calls[index].request.headers.get("authorization", "")


# -- the happy path ------------------------------------------------------------------------------------


@respx.mock
def test_chat_sends_a_plain_chat_completion_and_parses_the_reply() -> None:
    route = respx.post(CHAT).mock(
        return_value=httpx.Response(
            200, json=completion(None, tool_calls=[tool_call("examine", {"item": "desk"})])
        )
    )
    model, _ = make_model(FAKE_KEY)
    reply = model.chat(MESSAGES, tools=TOOLS)

    body = sent(route)
    assert body == {"model": "anthropic/claude-haiku-5.5", "messages": MESSAGES, "tools": TOOLS}
    request = route.calls[0].request
    assert bearer(route) == f"Bearer {FAKE_KEY}"
    # Nothing identifies the user or the project to the provider.
    assert "http-referer" not in request.headers and "x-title" not in request.headers
    assert request.headers["user-agent"].startswith("python-httpx/")

    assert reply.text == "" and reply.finish_reason == "tool_calls"
    assert reply.tool_calls[0].id == "call_a"
    assert reply.tool_calls[0].name == "examine"
    assert reply.tool_calls[0].arguments == {"item": "desk"}
    # The message to append is in wire format: arguments as a JSON string.
    assert reply.message == {
        "role": "assistant",
        "content": None,
        "tool_calls": [tool_call("examine", {"item": "desk"})],
    }
    assert reply.model == "anthropic/claude-haiku-5.5"
    assert reply.usage.prompt_tokens == 120 and reply.usage.completion_tokens == 30
    assert reply.usage.cost_usd == pytest.approx(0.0002)
    assert reply.raw["id"] == "gen-1"
    assert model.calls == 1 and model.last_reply is reply


@respx.mock
def test_no_sampling_parameters_unless_asked_for() -> None:
    route = respx.post(CHAT).mock(return_value=httpx.Response(200, json=completion()))
    model, _ = make_model(FAKE_KEY)
    model.chat(MESSAGES)
    assert set(sent(route)) == {"model", "messages"}  # no temperature, no tools key
    model.chat(MESSAGES, temperature=0, parallel_tool_calls=False)
    assert sent(route)["temperature"] == 0 and sent(route)["parallel_tool_calls"] is False


@respx.mock
def test_usage_adds_up_across_calls() -> None:
    respx.post(CHAT).mock(
        side_effect=[
            httpx.Response(200, json=completion(cost=0.001)),
            httpx.Response(200, json=completion(cost=0.002)),
        ]
    )
    model, _ = make_model(FAKE_KEY)
    model.chat(MESSAGES)
    model.chat(MESSAGES)
    assert model.calls == 2
    assert model.usage.prompt_tokens == 240 and model.usage.completion_tokens == 60
    assert model.usage.cost_usd == pytest.approx(0.003)


@respx.mock
def test_the_model_id_comes_from_the_argument_then_the_environment(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    route = respx.post(CHAT).mock(return_value=httpx.Response(200, json=completion()))
    assert Model(api_keys=[FAKE_KEY]).name == "anthropic/claude-haiku-5.5"
    monkeypatch.setenv("ESCAPE_MODEL", "openrouter/free")
    assert Model(api_keys=[FAKE_KEY]).name == "openrouter/free"
    model = Model("openai/gpt-6-luna", api_keys=[FAKE_KEY])
    model.chat(MESSAGES)
    assert sent(route)["model"] == "openai/gpt-6-luna"
    assert model.describe() == "openai/gpt-6-luna" and model.provider == "openrouter"


# -- keys ----------------------------------------------------------------------------------------------


def test_keys_come_from_the_environment(monkeypatch: pytest.MonkeyPatch) -> None:
    assert Model().key_count == 0
    monkeypatch.setenv("OPENROUTER_API_KEY", f" {FAKE_KEY} ")
    assert Model().key_count == 1
    monkeypatch.setenv("OPENROUTER_API_KEY", f'"{FAKE_KEY}", {OTHER_FAKE_KEY}\n')
    model = Model()
    assert [key.value for key in model._keys] == [FAKE_KEY, OTHER_FAKE_KEY]
    monkeypatch.setenv(
        "OPENROUTER_API_KEYS", f"{OTHER_FAKE_KEY} {FAKE_KEY} sk-or-v1-third000000000000"
    )
    assert Model().key_count == 3  # the plural variable adds keys; duplicates are dropped
    assert model.masked_keys() == ["sk-or-v1-…ab12", "sk-or-v1-…cd34"]
    assert FAKE_KEY not in " ".join(model.masked_keys())


def test_a_key_in_dot_env_is_picked_up(tmp_path) -> None:
    from escape_kit import config

    (tmp_path / ".env").write_text(
        f"# my settings\nOPENROUTER_API_KEY={FAKE_KEY}\nexport ESCAPE_MODEL='openrouter/free'\n"
    )
    assert Model().key_count == 0
    config.load_env()
    model = Model()
    assert model.key_count == 1 and model.name == "openrouter/free"


def test_a_real_environment_variable_beats_dot_env(tmp_path, monkeypatch) -> None:
    from escape_kit import config

    (tmp_path / ".env").write_text(f"OPENROUTER_API_KEY={FAKE_KEY}\nESCAPE_MODEL=from/dotenv\n")
    monkeypatch.setenv("OPENROUTER_API_KEY", OTHER_FAKE_KEY)
    config.load_env()
    model = Model()
    assert model.masked_keys() == ["sk-or-v1-…cd34"] and model.name == "from/dotenv"


def test_an_empty_key_line_counts_as_no_key(tmp_path) -> None:
    """``.env.example`` ships with ``OPENROUTER_API_KEY=`` left blank."""
    from escape_kit import config

    (tmp_path / ".env").write_text("OPENROUTER_API_KEY=\nESCAPE_MODEL=\n")
    config.load_env()
    model = Model()
    assert model.key_count == 0 and model.name == config.DEFAULT_MODEL
    with pytest.raises(ModelError) as caught:
        model.preflight()
    assert caught.value.code == "no_key"


@respx.mock
def test_without_a_key_nothing_is_sent() -> None:
    route = respx.post(CHAT).mock(return_value=httpx.Response(200, json=completion()))
    model = Model()
    with pytest.raises(ModelError) as caught:
        model.preflight()
    assert caught.value.code == "no_key"
    assert "OPENROUTER_API_KEY" in caught.value.hint and "--offline" in caught.value.hint
    with pytest.raises(ModelError) as caught:
        model.chat(MESSAGES)
    assert caught.value.code == "no_key" and not route.called and model.calls == 0


def test_the_no_key_hint_says_what_is_wrong_with_the_env_file(tmp_path) -> None:
    """The usual mistakes: no file, a file with the wrong name, a file with the key left blank."""

    def hint() -> str:
        return ModelError("no_key", "No model key is configured.").hint

    assert hint().startswith(f"There is no .env file in this folder ({tmp_path}).")
    (tmp_path / ".env.example").write_text("OPENROUTER_API_KEY=\n")
    assert hint().startswith("There is no .env file here yet. Make one:  cp .env.example .env\n")
    (tmp_path / ".env.txt").write_text("OPENROUTER_API_KEY=sk-or-v1-whatever\n")
    assert hint().startswith("There is a file called .env.txt here: rename it to .env")
    (tmp_path / ".env").write_text("OPENROUTER_API_KEY=\n")
    assert hint().startswith("Your .env has no key in it yet.\nPut your OpenRouter key in .env:")
    assert "https://openrouter.ai/keys" in hint() and "escape run --offline" in hint()


def test_the_no_key_hint_notices_a_key_pasted_into_the_template(tmp_path) -> None:
    """Pasting the key into .env.example is easy to do and does nothing: that file is never
    read. It is also tracked by git, so the hint says to take the key out again."""

    def hint() -> str:
        return ModelError("no_key", "No model key is configured.").hint

    (tmp_path / ".env.example").write_text(f"# template\nOPENROUTER_API_KEY={FAKE_KEY}\n")
    assert Model().key_count == 0  # the template is not a place keys are read from
    first = hint().splitlines()[0]
    assert first.startswith("Your key is in .env.example, but only .env is read.")
    assert "cp .env.example .env" in first and "git tracks that file" in first
    assert FAKE_KEY not in hint()

    (tmp_path / ".env").write_text("OPENROUTER_API_KEY=\n")
    first = hint().splitlines()[0]
    assert first.startswith("Your key is in .env.example, but only .env is read. Move it to .env")
    assert "git tracks that file" in first and FAKE_KEY not in hint()


def test_the_copy_command_suits_the_shell(monkeypatch: pytest.MonkeyPatch) -> None:
    from escape_kit import config

    with monkeypatch.context() as patch:
        patch.setattr(config.os, "name", "posix")
        assert config.copy_command() == "cp"
        patch.setattr(config.os, "name", "nt")
        patch.delenv("MSYSTEM", raising=False)
        assert config.copy_command() == "copy"  # Command Prompt and PowerShell both have it
        patch.setenv("MSYSTEM", "MINGW64")
        assert config.copy_command() == "cp"  # Git Bash


@pytest.mark.parametrize(
    "encoding", ["utf-8-sig", "utf-16"], ids=["byte-order mark", "PowerShell UTF-16"]
)
def test_a_key_in_a_dot_env_saved_by_windows_tools_is_picked_up(tmp_path, encoding: str) -> None:
    from escape_kit import config

    (tmp_path / ".env").write_bytes(f"OPENROUTER_API_KEY={FAKE_KEY}\r\n".encode(encoding))
    config.load_env()
    assert Model().key_count == 1


def test_dot_env_is_read_the_way_people_write_it(tmp_path, monkeypatch) -> None:
    """Quotes, ``export``, comments and blank lines are understood; nothing is expanded; a line
    that is not ``NAME=value`` is skipped; the last line for a name wins."""
    from escape_kit import config

    file = tmp_path / ".env"
    file.write_text(
        "# a comment\n"
        "\n"
        "PLAIN=one\n"
        "  SPACED = two  \n"
        "export EXPORTED=three\n"
        'DOUBLE="four # kept"\n'
        "SINGLE='five'\n"
        "TRAILING=six # dropped\n"
        "NOT_EXPANDED=$HOME/${PLAIN}\n"
        "EMPTY=\n"
        "EQUALS=a=b\n"
        "TWICE=first\n"
        "TWICE=second\n"
        "no equals sign here\n"
        "BAD NAME=x\n"
        "=nameless\n",
        encoding="utf-8",
    )
    assert config.dotenv_values(file) == {
        "PLAIN": "one",
        "SPACED": "two",
        "EXPORTED": "three",
        "DOUBLE": "four # kept",
        "SINGLE": "five",
        "TRAILING": "six",
        "NOT_EXPANDED": "$HOME/${PLAIN}",
        "EMPTY": "",
        "EQUALS": "a=b",
        "TWICE": "second",
    }

    monkeypatch.setenv("PLAIN", "already set")
    monkeypatch.delenv("TWICE", raising=False)
    try:
        applied = config.load_dotenv(file)
        assert "PLAIN" not in applied and config.env("PLAIN") == "already set"
        assert applied["TWICE"] == "second" and config.env("TWICE") == "second"
    finally:
        for name in applied:
            monkeypatch.delenv(name, raising=False)

    assert config.dotenv_values(tmp_path / "missing.env") == {}
    assert config.dotenv_values(tmp_path) == {}  # a folder, not a file
    junk = tmp_path / "junk.env"
    junk.write_bytes(b"\xff\xfe\x00\xd8\nA=1\n" + bytes(range(128, 256)))
    assert isinstance(config.dotenv_values(junk), dict)  # never raises


@pytest.mark.parametrize(
    "other",
    [
        "sk-proj-" + "Zz9" * 20,
        "sk-ant-api03-" + "Qq7" * 20,
        "AIza" + "Sy0" * 12,
        "gsk_" + "Rr5" * 16,
        "Bearer " + FAKE_KEY,
        "my-key-goes-here",
    ],
    ids=["sk-proj", "sk-ant", "AIza", "gsk", "pasted with Bearer", "placeholder text"],
)
@respx.mock
def test_a_key_for_another_provider_is_never_sent(other: str) -> None:
    """Only a value with OpenRouter's own prefix is ever sent to OpenRouter. Anything else
    cannot work there, and may be somebody's key for another service."""
    route = respx.post(CHAT).mock(return_value=httpx.Response(200, json=completion()))
    model = Model(api_keys=[other])
    assert model.key_count == 0 and model.rejected_keys == 1
    with pytest.raises(ModelError) as caught:
        model.chat(MESSAGES)
    assert caught.value.code == "wrong_key_type"
    assert "did not send it anywhere" in caught.value.hint
    assert other not in str(caught.value) and other not in caught.value.hint
    assert not route.called


@respx.mock
def test_a_stray_value_next_to_a_real_key_is_left_out_and_the_real_key_is_used() -> None:
    route = respx.post(CHAT).mock(return_value=httpx.Response(200, json=completion("ok")))
    model = Model(api_keys=["AIza" + "Sy0" * 12, FAKE_KEY])
    assert (model.key_count, model.rejected_keys) == (1, 1)
    assert model.chat(MESSAGES).text == "ok"
    assert [call.request.headers["authorization"] for call in route.calls] == [f"Bearer {FAKE_KEY}"]


@respx.mock
def test_a_rejected_key_fails_over_to_the_next_one_and_stays_retired() -> None:
    def answer(request: httpx.Request) -> httpx.Response:
        if request.headers["authorization"] == f"Bearer {FAKE_KEY}":
            return provider_error(401, "User not found.")
        return httpx.Response(200, json=completion("ok"))

    route = respx.post(CHAT).mock(side_effect=answer)
    model, clock = make_model(FAKE_KEY, OTHER_FAKE_KEY)
    assert model.chat(MESSAGES).text == "ok"
    assert [bearer(route, i) for i in range(2)] == [
        f"Bearer {FAKE_KEY}",
        f"Bearer {OTHER_FAKE_KEY}",
    ]
    assert model.chat(MESSAGES).text == "ok"
    assert route.call_count == 3  # the dead key was not tried again
    assert clock.sleeps == []


@respx.mock
def test_one_rejected_key_is_a_clear_error_without_the_key_in_it() -> None:
    respx.post(CHAT).mock(return_value=provider_error(401, "User not found."))
    model, _ = make_model(FAKE_KEY)
    with pytest.raises(ModelError) as caught:
        model.chat(MESSAGES)
    error = caught.value
    assert error.code == "invalid_key" and error.status == 401
    assert error.message == "User not found."
    assert "OPENROUTER_API_KEY" in error.hint
    for text in (str(error), error.message, error.hint, repr(error)):
        assert FAKE_KEY not in text and "ab12ab12" not in text
    with pytest.raises(ModelError) as again:  # later calls repeat the reason, with no request
        model.chat(MESSAGES)
    assert again.value.code == "invalid_key" and again.value.message == "User not found."
    assert respx.calls.call_count == 1


@respx.mock
def test_all_keys_rejected_says_how_many_were_tried() -> None:
    respx.post(CHAT).mock(return_value=provider_error(401, "User not found."))
    model, _ = make_model(FAKE_KEY, OTHER_FAKE_KEY)
    with pytest.raises(ModelError) as caught:
        model.chat(MESSAGES)
    assert caught.value.code == "invalid_key"
    assert caught.value.message == "User not found. (tried 2 of 2 keys)"


@pytest.mark.parametrize(
    ("status", "code", "hint_word"),
    [(402, "no_credit", "credit"), (403, "forbidden", "refused")],
)
@respx.mock
def test_out_of_credit_and_forbidden(status: int, code: str, hint_word: str) -> None:
    respx.post(CHAT).mock(return_value=provider_error(status, "Nope."))
    model, clock = make_model(FAKE_KEY)
    with pytest.raises(ModelError) as caught:
        model.chat(MESSAGES)
    assert caught.value.code == code and hint_word in caught.value.hint
    assert respx.calls.call_count == 1 and clock.sleeps == []  # not retried


@respx.mock
def test_out_of_credit_on_one_key_uses_the_other() -> None:
    def answer(request: httpx.Request) -> httpx.Response:
        if request.headers["authorization"] == f"Bearer {FAKE_KEY}":
            return provider_error(402, "Insufficient credits.")
        return httpx.Response(200, json=completion("paid"))

    respx.post(CHAT).mock(side_effect=answer)
    model, _ = make_model(FAKE_KEY, OTHER_FAKE_KEY)
    assert model.chat(MESSAGES).text == "paid"


# -- rate limits ---------------------------------------------------------------------------------------


@respx.mock
def test_a_rate_limited_key_is_waited_for() -> None:
    respx.post(CHAT).mock(
        side_effect=[
            httpx.Response(
                429, headers={"retry-after": "2"}, json={"error": {"message": "Slow down"}}
            ),
            httpx.Response(200, json=completion("ok")),
        ]
    )
    model, clock = make_model(FAKE_KEY)
    assert model.chat(MESSAGES).text == "ok"
    assert clock.sleeps == [2.0]


@respx.mock
def test_a_rate_limited_key_fails_over_without_waiting() -> None:
    def answer(request: httpx.Request) -> httpx.Response:
        if request.headers["authorization"] == f"Bearer {FAKE_KEY}":
            return httpx.Response(
                429, headers={"retry-after": "30"}, json={"error": {"message": "x"}}
            )
        return httpx.Response(200, json=completion("ok"))

    route = respx.post(CHAT).mock(side_effect=answer)
    model, clock = make_model(FAKE_KEY, OTHER_FAKE_KEY)
    assert model.chat(MESSAGES).text == "ok"
    assert clock.sleeps == []
    model.chat(MESSAGES)  # the resting key is skipped while it rests...
    assert route.call_count == 3 and bearer(route) == f"Bearer {OTHER_FAKE_KEY}"
    clock.now += 31
    model.chat(MESSAGES)  # ...and tried again once its rest is over
    assert route.call_count == 5 and bearer(route, -2) == f"Bearer {FAKE_KEY}"
    assert clock.sleeps == []


@respx.mock
def test_a_long_rate_limit_is_reported_not_slept_through() -> None:
    respx.post(CHAT).mock(
        return_value=httpx.Response(
            429,
            headers={"retry-after": str(MAX_WAIT_S + 45)},
            json={"error": {"message": "Daily limit"}},
        )
    )
    model, clock = make_model(FAKE_KEY)
    with pytest.raises(ModelError) as caught:
        model.chat(MESSAGES)
    assert caught.value.code == "rate_limited" and caught.value.message == "Daily limit"
    assert "second key" in caught.value.hint
    assert clock.sleeps == [] and respx.calls.call_count == 1


@respx.mock
def test_rate_limit_retries_are_bounded() -> None:
    respx.post(CHAT).mock(
        return_value=httpx.Response(
            429, headers={"retry-after": "1"}, json={"error": {"message": "x"}}
        )
    )
    model, clock = make_model(FAKE_KEY, max_retries=2)
    with pytest.raises(ModelError) as caught:
        model.chat(MESSAGES)
    assert caught.value.code == "rate_limited"
    assert respx.calls.call_count == 3 and clock.sleeps == [1.0, 1.0]


@respx.mock
def test_a_rate_limit_without_retry_after_uses_a_default_wait() -> None:
    respx.post(CHAT).mock(
        side_effect=[
            httpx.Response(429, json={"error": {"message": "x"}}),
            httpx.Response(200, json=completion("ok")),
        ]
    )
    model, clock = make_model(FAKE_KEY)
    assert model.chat(MESSAGES).text == "ok"
    assert clock.sleeps == [10.0]


# -- transient failures --------------------------------------------------------------------------------


@respx.mock
def test_a_provider_hiccup_is_retried_with_backoff() -> None:
    respx.post(CHAT).mock(
        side_effect=[
            provider_error(502, "Provider returned error", raw="overloaded", provider_name="Acme"),
            provider_error(503, "Service unavailable"),
            httpx.Response(200, json=completion("third time lucky")),
        ]
    )
    model, clock = make_model(FAKE_KEY)
    assert model.chat(MESSAGES).text == "third time lucky"
    assert clock.sleeps == [0.5, 1.5]


@respx.mock
def test_a_provider_that_stays_down_is_reported_with_its_own_words() -> None:
    respx.post(CHAT).mock(
        return_value=provider_error(
            502, "Provider returned error", raw="overloaded", provider_name="Acme"
        )
    )
    model, clock = make_model(FAKE_KEY)
    with pytest.raises(ModelError) as caught:
        model.chat(MESSAGES)
    assert caught.value.code == "model_unavailable" and caught.value.status == 502
    assert caught.value.message == "Provider returned error (Acme: overloaded)"
    assert respx.calls.call_count == 3 and len(clock.sleeps) == 2
    assert model.calls == 0  # a failed call is not counted


@respx.mock
def test_timeouts_and_network_errors_are_retried_then_explained() -> None:
    respx.post(CHAT).mock(side_effect=httpx.ReadTimeout("slow"))
    model, _ = make_model(FAKE_KEY, max_retries=1)
    with pytest.raises(ModelError) as caught:
        model.chat(MESSAGES)
    assert caught.value.code == "timeout" and respx.calls.call_count == 2

    respx.post(CHAT).mock(side_effect=httpx.ConnectError("no route to host"))
    model, _ = make_model(FAKE_KEY, max_retries=0)
    with pytest.raises(ModelError) as caught:
        model.chat(MESSAGES)
    assert caught.value.code == "network"
    assert caught.value.message == "Could not reach openrouter.ai: ConnectError."
    assert "--offline" in caught.value.hint


@respx.mock
def test_max_retries_zero_means_one_attempt() -> None:
    respx.post(CHAT).mock(return_value=provider_error(500, "boom"))
    model, clock = make_model(FAKE_KEY, max_retries=0)
    with pytest.raises(ModelError):
        model.chat(MESSAGES)
    assert respx.calls.call_count == 1 and clock.sleeps == []


# -- requests the provider will never accept -----------------------------------------------------------


@pytest.mark.parametrize(
    ("status", "message", "code"),
    [
        (404, "No endpoints found for nope/nope.", "bad_model"),
        (400, "nope/nope is not a valid model ID", "bad_model"),
        (400, "No endpoints found that support tool use.", "bad_model"),
        (400, "messages: field required", "bad_request"),
        (422, "", "bad_request"),
    ],
)
@respx.mock
def test_bad_model_and_bad_request_are_not_retried(status: int, message: str, code: str) -> None:
    respx.post(CHAT).mock(return_value=provider_error(status, message))
    model, clock = make_model(FAKE_KEY, OTHER_FAKE_KEY)
    with pytest.raises(ModelError) as caught:
        model.chat(MESSAGES)
    assert caught.value.code == code and caught.value.status == status
    assert caught.value.message == (message or f"HTTP {status}")
    assert respx.calls.call_count == 1 and clock.sleeps == []  # no retry, no second key


@respx.mock
def test_an_error_inside_a_200_is_still_an_error() -> None:
    respx.post(CHAT).mock(
        side_effect=[
            httpx.Response(200, json={"error": {"code": 502, "message": "Upstream down"}}),
            httpx.Response(
                200,
                json={
                    "choices": [{"error": {"code": 429, "message": "Too fast"}, "message": None}]
                },
            ),
            httpx.Response(200, json=completion("fine")),
        ]
    )
    model, clock = make_model(FAKE_KEY)
    assert model.chat(MESSAGES).text == "fine"
    assert clock.sleeps == [0.5, 10.0]  # one transient retry, then one rate-limit wait


@respx.mock
def test_a_reply_that_is_not_a_chat_completion() -> None:
    respx.post(CHAT).mock(return_value=httpx.Response(200, text="<html>gateway</html>"))
    model, _ = make_model(FAKE_KEY, max_retries=0)
    with pytest.raises(ModelError) as caught:
        model.chat(MESSAGES)
    assert caught.value.code == "bad_response"

    respx.post(CHAT).mock(return_value=httpx.Response(200, json={"choices": []}))
    with pytest.raises(ModelError) as caught:
        model.chat(MESSAGES)
    assert caught.value.code == "bad_response" and "no choices" in caught.value.message


# -- the run's limits ----------------------------------------------------------------------------------


@respx.mock
def test_limits_stop_a_call_before_it_is_sent() -> None:
    route = respx.post(CHAT).mock(return_value=httpx.Response(200, json=completion(cost=0.15)))
    model, clock = make_model(FAKE_KEY)

    model.max_calls = 1
    model.chat(MESSAGES)
    with pytest.raises(ModelError) as caught:
        model.chat(MESSAGES)
    assert caught.value.code == "call_limit" and route.call_count == 1

    model.max_calls = None
    model.cost_cap_usd = 0.20
    model.chat(MESSAGES)  # spent 0.15 so far: still under the cap
    with pytest.raises(ModelError) as caught:
        model.chat(MESSAGES)  # 0.30 spent: over it
    assert caught.value.code == "budget_exceeded" and "$0.3000" in caught.value.message
    assert route.call_count == 2

    model.cost_cap_usd = None
    model.deadline = clock.now + 5
    assert model.time_left() == 5
    clock.now += 5
    with pytest.raises(ModelError) as caught:
        model.chat(MESSAGES)
    assert caught.value.code == "time_up" and route.call_count == 2


@respx.mock
def test_the_deadline_cuts_waiting_short() -> None:
    respx.post(CHAT).mock(
        return_value=httpx.Response(
            429, headers={"retry-after": "5"}, json={"error": {"message": "x"}}
        )
    )
    model, clock = make_model(FAKE_KEY)
    model.deadline = clock.now + 3  # the wait would outlast the room
    with pytest.raises(ModelError) as caught:
        model.chat(MESSAGES)
    assert caught.value.code == "rate_limited" and clock.sleeps == []


@respx.mock
def test_the_request_timeout_shrinks_to_the_time_left() -> None:
    route = respx.post(CHAT).mock(return_value=httpx.Response(200, json=completion()))
    model, clock = make_model(FAKE_KEY)
    model.chat(MESSAGES)
    assert route.calls[-1].request.extensions["timeout"]["read"] == 60.0
    model.deadline = clock.now + 7.5
    model.chat(MESSAGES)
    assert route.calls[-1].request.extensions["timeout"]["read"] == 7.5


# -- one destination -----------------------------------------------------------------------------------


@respx.mock
def test_the_key_goes_to_openrouter_and_nowhere_else(monkeypatch: pytest.MonkeyPatch) -> None:
    """The README promises it. No setting points the kit at another server, including the
    ones other tools read; a request to any other address would fail this test."""
    for name in ("ESCAPE_MODEL_BASE_URL", "OPENAI_BASE_URL", "OPENAI_API_BASE"):
        monkeypatch.setenv(name, "http://elsewhere.test/v1")
    monkeypatch.setenv("OPENAI_API_KEY", "sk-proj-" + "Zz9" * 20)
    monkeypatch.setenv("OPENROUTER_API_KEY", FAKE_KEY)
    route = respx.post(CHAT).mock(return_value=httpx.Response(200, json=completion("ok")))
    model = Model()
    assert (model.key_count, model.rejected_keys) == (1, 0) and model.provider == "openrouter"
    assert model.chat(MESSAGES).text == "ok"
    assert str(route.calls[0].request.url) == "https://openrouter.ai/api/v1/chat/completions"
    assert bearer(route) == f"Bearer {FAKE_KEY}"


# -- parsing -------------------------------------------------------------------------------------------


def test_parse_reply_handles_what_providers_really_send() -> None:
    body = completion(
        [{"type": "text", "text": "Let me "}, {"type": "text", "text": "look."}],
        tool_calls=[
            tool_call("examine", '{"item": "desk"', "call_1"),  # invalid JSON
            {"type": "function", "function": {"name": "look_around", "arguments": ""}},  # no id
            {
                "id": "c3",
                "function": {"name": "examine", "arguments": {"item": "coat"}},
            },  # an object
            "junk",
        ],
        reasoning="thinking...",
        reasoning_details=[{"type": "reasoning.text", "text": "thinking..."}],
        refusal=None,
        annotations=[],
    )
    reply = parse_reply(body)
    assert reply.text == "Let me look." and reply.reasoning == "thinking..."
    first, second, third = reply.tool_calls
    assert first.arguments == '{"item": "desk"'  # left as the model wrote it; room.call explains
    assert (second.id, second.name, second.arguments) == ("call_1", "look_around", {})
    assert third.arguments == {"item": "coat"}
    # Only fields an endpoint accepts back are echoed; reasoning_details must go back unchanged.
    assert set(reply.message) == {"role", "content", "tool_calls", "reasoning_details"}
    assert reply.message["tool_calls"][2]["function"]["arguments"] == '{"item": "coat"}'
    assert all(call["type"] == "function" for call in reply.message["tool_calls"])
    assert json.loads(json.dumps(reply.message)) == reply.message


def test_parse_reply_rejects_what_is_not_a_completion() -> None:
    for body in ({}, {"choices": "x"}, {"choices": [None]}, {"choices": [{"message": "text"}]}):
        with pytest.raises(ModelError) as caught:
            parse_reply(body)
        assert caught.value.code == "bad_response"


def test_parse_usage_is_forgiving() -> None:
    assert parse_usage(None).prompt_tokens == 0 and parse_usage(None).cost_usd is None
    usage = parse_usage(
        {
            "prompt_tokens": "12",
            "completion_tokens": -4,
            "completion_tokens_details": {"reasoning_tokens": 7},
            "cost": 0,
        }
    )
    assert (usage.prompt_tokens, usage.completion_tokens, usage.reasoning_tokens) == (12, 0, 7)
    assert usage.cost_usd == 0.0
    assert parse_usage({"cost": "free"}).cost_usd is None
    assert parse_usage({"cost": True}).cost_usd is None


# -- traces --------------------------------------------------------------------------------------------


@respx.mock
def test_a_model_call_is_an_llm_span_and_never_holds_a_key() -> None:
    respx.post(CHAT).mock(
        side_effect=[
            provider_error(401, "User not found."),
            httpx.Response(
                200,
                json=completion("Looking.", tool_calls=[tool_call("look_around", {})], cost=0.0004),
            ),
        ]
    )
    model, _ = make_model(FAKE_KEY, OTHER_FAKE_KEY)
    with tracing.record_run("test", {tracing.SPAN_KIND: tracing.KIND_AGENT}) as (_, recorder):
        model.chat(
            [{"role": "system", "content": "Be careful."}, *MESSAGES], tools=TOOLS, temperature=0
        )
    span = next(s for s in recorder.sorted() if s["kind"] == "LLM")
    a = span["attributes"]
    assert span["name"] == "chat anthropic/claude-haiku-5.5" and span["status"] != "ERROR"
    assert a[tracing.LLM_PROVIDER] == "openrouter"
    assert a[tracing.LLM_TOKENS_PROMPT] == 120 and a[tracing.LLM_TOKENS_COMPLETION] == 30
    assert a[tracing.LLM_TOKENS_TOTAL] == 150
    assert a[tracing.LLM_COST_TOTAL] == a[tracing.ESCAPE_COST_USD] == pytest.approx(0.0004)
    assert a[f"{tracing.LLM_INPUT_MESSAGES}.0.message.role"] == "system"
    assert a[f"{tracing.LLM_INPUT_MESSAGES}.0.message.content"] == "Be careful."
    assert a[f"{tracing.LLM_OUTPUT_MESSAGES}.0.message.content"] == "Looking."
    call = f"{tracing.LLM_OUTPUT_MESSAGES}.0.message.tool_calls.0.tool_call.function.name"
    assert a[call] == "look_around"
    assert json.loads(a[tracing.LLM_INVOCATION_PARAMETERS]) == {"temperature": 0}
    assert json.loads(a[f"{tracing.LLM_TOOLS}.0.tool.json_schema"]) == TOOLS[0]
    # The failed attempt is an event that names the key by position only.
    (event,) = span["events"]
    assert event["name"] == "model_call_failed"
    assert event["attributes"]["escape.key_number"] == 1
    assert event["attributes"]["escape.error_code"] == "invalid_key"
    dumped = json.dumps(span)
    assert FAKE_KEY not in dumped and OTHER_FAKE_KEY not in dumped and "Bearer" not in dumped


@respx.mock
def test_a_failed_call_is_an_error_span() -> None:
    respx.post(CHAT).mock(return_value=provider_error(404, "No endpoints found for x."))
    model, _ = make_model(FAKE_KEY)
    run = tracing.record_run("test", {tracing.SPAN_KIND: tracing.KIND_AGENT})
    with run as (_, recorder), pytest.raises(ModelError):
        model.chat(MESSAGES)
    span = next(s for s in recorder.sorted() if s["kind"] == "LLM")
    assert span["status"] == "ERROR"
    assert span["status_message"] == "[bad_model] No endpoints found for x."
    assert span["attributes"]["escape.error_code"] == "bad_model"


# -- the base class ------------------------------------------------------------------------------------


def test_any_chat_model_gets_limits_and_accounting() -> None:
    class Scripted(ChatModel):
        def _complete(self, payload: dict[str, Any], timeout_s: float) -> dict[str, Any]:
            return completion(f"turn {self.calls + 1}", cost=0.01)

    model = Scripted("scripted")
    assert model.chat(MESSAGES).text == "turn 1"
    assert model.chat(MESSAGES).text == "turn 2"
    assert model.usage.cost_usd == pytest.approx(0.02) and model.describe() == "scripted"
    model.preflight()
    model.close()
    with pytest.raises(NotImplementedError):
        ChatModel("abstract").chat(MESSAGES)


def test_closing_is_safe_at_any_time() -> None:
    model = Model(api_keys=[FAKE_KEY])
    model.close()
    with model as same:
        assert same is model
    model.close()


# -- slips with the arguments ----------------------------------------------------------------------


@respx.mock
@pytest.mark.parametrize(
    ("messages", "says"),
    [
        ("hello", "takes a list of messages like [{'role': 'user', 'content': '...'}], not a str"),
        ({"role": "user", "content": "hi"}, "not a dict"),
        (None, "not a NoneType"),
        ([{"role": "user", "content": "hi"}, "and then?"], "messages[1] is a str; every message"),
    ],
    ids=["a string", "one message, not a list", "None", "a string in the list"],
)
def test_a_slip_with_the_messages_is_named_plainly(messages: Any, says: str) -> None:
    route = respx.post(CHAT).mock(return_value=httpx.Response(200, json=completion()))
    model, _ = make_model(FAKE_KEY)
    with pytest.raises(TypeError) as caught:
        model.chat(messages)
    assert says in str(caught.value)
    assert not route.called and model.calls == 0


@respx.mock
def test_appending_the_reply_instead_of_its_message_is_named_plainly() -> None:
    respx.post(CHAT).mock(return_value=httpx.Response(200, json=completion("hi")))
    model, _ = make_model(FAKE_KEY)
    messages: list[Any] = list(MESSAGES)
    reply = model.chat(messages)
    messages.append(reply)  # the slip: it should be reply.message
    with pytest.raises(TypeError) as caught:
        model.chat(messages)
    assert "messages[1] is the Reply object itself. Append reply.message" in str(caught.value)


def test_a_tuple_of_messages_is_as_good_as_a_list() -> None:
    from escape_kit.model import _check_messages

    _check_messages(({"role": "user", "content": "hi"},))
    _check_messages([])
