"""The checks behind ``escape doctor``'s local section, against a mocked OpenRouter.

They use the provider's free lookups (``/key``, ``/models/<id>/endpoints``): no model is called.
"""

from typing import Any

import httpx
import pytest
import respx
from conftest import FAKE_KEY, OPENROUTER, OTHER_FAKE_KEY

from escape_kit.checks import (
    FAIL,
    OK,
    WARN,
    check_env_example,
    check_kit,
    check_model_access,
    check_room,
)

KEY_URL = f"{OPENROUTER}/key"
MODEL = "anthropic/claude-haiku-5.5"
MODEL_URL = f"{OPENROUTER}/models/{MODEL}/endpoints"


def endpoints(*supported: list[str], prompt: str = "0.0000001", completion: str = "0.0000005"):
    return httpx.Response(
        200,
        json={
            "data": {
                "id": MODEL,
                "endpoints": [
                    {
                        "provider_name": "Acme",
                        "supported_parameters": parameters,
                        "pricing": {"prompt": prompt, "completion": completion},
                    }
                    for parameters in supported
                ],
            }
        },
    )


def key_info(**data: Any) -> httpx.Response:
    body = {
        "label": "sk-or-v1-ab1...b12",
        "limit": None,
        "limit_remaining": None,
        "usage": 0.4,
        "is_free_tier": False,
    }
    body.update(data)
    return httpx.Response(200, json={"data": body})


def by_label(checks: list[Any]) -> dict[str, Any]:
    return {check.label: check for check in checks}


def test_the_kit_and_the_room_check_themselves_without_a_network() -> None:
    kit = check_kit()
    assert kit.status == OK and "version 0.1.0 on Python 3." in kit.detail
    room = check_room()
    assert room.status == OK
    assert room.detail == (
        'room_1 "The Locked Office": the offline self-test escaped (6 model turns, 6 tool calls)'
    )


def test_a_broken_room_fails_the_self_test(monkeypatch: pytest.MonkeyPatch) -> None:
    from escape_kit.rooms import LockedOffice

    monkeypatch.setattr(LockedOffice, "grade", lambda self, answer: False)
    check = check_room()
    assert check.status == FAIL and "did not escape" in check.detail

    monkeypatch.setattr("escape_kit.checks.selftest", lambda room: 1 / 0)
    crashed = check_room()
    assert crashed.status == FAIL and "the self-test crashed: ZeroDivisionError" in crashed.detail


@respx.mock
def test_no_key_fails_with_the_exact_line_to_add() -> None:
    respx.get(MODEL_URL).mock(return_value=endpoints(["tools", "temperature"]))
    checks = by_label(check_model_access())
    key = checks["model key"]
    assert key.status == FAIL
    assert (
        "OPENROUTER_API_KEY=sk-or-v1-..." in key.detail
        and "https://openrouter.ai/keys" in key.detail
    )
    assert "uv run escape run --offline" in key.detail
    # The model is still looked up: that needs no key.
    model = checks["model"]
    assert model.status == OK
    assert model.detail == f"{MODEL} · calls tools · $0.10 in / $0.50 out per million tokens"


@respx.mock
def test_an_accepted_key_is_shown_masked(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("OPENROUTER_API_KEY", FAKE_KEY)
    key_route = respx.get(KEY_URL).mock(return_value=key_info(limit=5, limit_remaining=4.6))
    respx.get(MODEL_URL).mock(return_value=endpoints(["tools"]))
    checks = check_model_access()
    assert [check.status for check in checks] == [OK, OK, OK]
    assert checks[0].detail == "1 OpenRouter key in the environment"
    assert checks[1].label == "key 1"
    assert (
        checks[1].detail == "sk-or-v1-…ab12: accepted by OpenRouter · $4.60 left of a $5.00 limit"
    )
    assert key_route.calls[0].request.headers["authorization"] == f"Bearer {FAKE_KEY}"
    assert all(FAKE_KEY not in check.detail for check in checks)


@respx.mock
def test_each_key_is_checked_and_a_rejected_one_is_named(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("OPENROUTER_API_KEY", f"{FAKE_KEY},{OTHER_FAKE_KEY}")

    def answer(request: httpx.Request) -> httpx.Response:
        if request.headers["authorization"] == f"Bearer {OTHER_FAKE_KEY}":
            return httpx.Response(401, json={"error": {"message": "User not found.", "code": 401}})
        return key_info()

    respx.get(KEY_URL).mock(side_effect=answer)
    respx.get(MODEL_URL).mock(return_value=endpoints(["tools"]))
    checks = by_label(check_model_access())
    assert checks["model key"].detail == "2 OpenRouter keys in the environment"
    assert (
        checks["key 1"].status == OK
        and checks["key 1"].detail == "sk-or-v1-…ab12: accepted by OpenRouter"
    )
    bad = checks["key 2"]
    assert bad.status == FAIL
    assert bad.detail.startswith("sk-or-v1-…cd34: OpenRouter rejected this key (User not found.)")
    assert OTHER_FAKE_KEY not in bad.detail


@respx.mock
def test_key_states_worth_a_warning_or_a_failure(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("OPENROUTER_API_KEY", FAKE_KEY)
    respx.get(MODEL_URL).mock(return_value=endpoints(["tools"]))

    respx.get(KEY_URL).mock(return_value=key_info(limit=5, limit_remaining=0))
    spent = by_label(check_model_access())["key 1"]
    assert spent.status == FAIL and "spending limit is used up ($5.00)" in spent.detail

    respx.get(KEY_URL).mock(return_value=key_info(is_free_tier=True))
    never_paid = by_label(check_model_access())["key 1"]
    assert never_paid.status == WARN and "ESCAPE_MODEL=openrouter/free" in never_paid.detail

    respx.get(KEY_URL).mock(return_value=httpx.Response(503, text="busy"))
    odd = by_label(check_model_access())["key 1"]
    assert odd.status == WARN and "HTTP 503" in odd.detail

    respx.get(KEY_URL).mock(side_effect=httpx.ConnectError("offline"))
    unreachable = by_label(check_model_access())["key 1"]
    assert (
        unreachable.status == FAIL
        and "could not reach openrouter.ai (ConnectError)" in unreachable.detail
    )


@respx.mock
def test_a_free_account_with_a_free_model_is_fine(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("OPENROUTER_API_KEY", FAKE_KEY)
    monkeypatch.setenv("ESCAPE_MODEL", "openrouter/free")
    respx.get(KEY_URL).mock(return_value=key_info(is_free_tier=True))
    respx.get(f"{OPENROUTER}/models/openrouter/free/endpoints").mock(
        return_value=httpx.Response(200, json={"data": {"id": "openrouter/free", "endpoints": []}})
    )
    checks = by_label(check_model_access())
    assert checks["key 1"].status == OK
    assert checks["model"].status == OK
    assert checks["model"].detail == (
        "openrouter/free (a router or alias: OpenRouter picks the model per request)"
    )


@respx.mock
def test_the_model_must_exist_and_call_tools(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("OPENROUTER_API_KEY", FAKE_KEY)
    respx.get(KEY_URL).mock(return_value=key_info())

    monkeypatch.setenv("ESCAPE_MODEL", "nope/not-a-model")
    respx.get(f"{OPENROUTER}/models/nope/not-a-model/endpoints").mock(
        return_value=httpx.Response(404, json={"error": {"message": "Not Found", "code": 404}})
    )
    unknown = by_label(check_model_access())["model"]
    assert (
        unknown.status == FAIL
        and "'nope/not-a-model' is not a model id OpenRouter knows" in unknown.detail
    )
    assert "https://openrouter.ai/models" in unknown.detail

    monkeypatch.setenv("ESCAPE_MODEL", MODEL)
    respx.get(MODEL_URL).mock(return_value=endpoints(["temperature", "max_tokens"]))
    no_tools = by_label(check_model_access())["model"]
    assert no_tools.status == FAIL and "cannot call tools" in no_tools.detail

    respx.get(MODEL_URL).mock(
        return_value=endpoints(["temperature"], ["tools"], prompt="0", completion="0")
    )
    free = by_label(check_model_access())["model"]
    assert free.status == OK and free.detail == f"{MODEL} · calls tools · free"

    respx.get(MODEL_URL).mock(return_value=httpx.Response(500, text="oops"))
    assert by_label(check_model_access())["model"].status == WARN
    respx.get(MODEL_URL).mock(side_effect=httpx.ReadTimeout("slow"))
    assert by_label(check_model_access())["model"].status == WARN


@respx.mock
def test_a_key_for_another_provider_is_never_sent(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("OPENROUTER_API_KEY", "sk-proj-" + "Zz9" * 20)
    key_route = respx.get(KEY_URL).mock(return_value=key_info())
    respx.get(MODEL_URL).mock(return_value=endpoints(["tools"]))
    key = by_label(check_model_access())["model key"]
    assert key.status == FAIL and "not an OpenRouter key" in key.detail and "Zz9" not in key.detail
    assert not key_route.called


def test_a_key_left_in_the_template_is_a_warning(tmp_path) -> None:
    assert check_env_example() is None  # no template here at all
    (tmp_path / ".env.example").write_text("OPENROUTER_API_KEY=\n# ESCAPE_MODEL=some/model\n")
    assert check_env_example() is None  # the template as shipped
    (tmp_path / ".env.example").write_text(f"OPENROUTER_API_KEY={FAKE_KEY}\n")
    check = check_env_example()
    assert check is not None and check.status == WARN and check.label == ".env.example"
    assert "git tracks .env.example" in check.detail and "move it to .env" in check.detail
    assert FAKE_KEY not in check.detail
