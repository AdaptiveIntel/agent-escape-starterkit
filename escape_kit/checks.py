"""The checks behind ``escape doctor``.

Each check returns a :class:`Check`: a status, a short label and one line of
detail that says what to do when something is wrong. The network checks use
OpenRouter's free endpoints (``/key`` and ``/models/<id>/endpoints``); no model
is called and nothing is spent.
"""

import platform
from dataclasses import dataclass
from typing import Any

import httpx

from . import __version__, config
from .model import Model
from .selftest import selftest

__all__ = ["Check", "check_env_example", "check_kit", "check_model_access", "check_room"]

OK, WARN, FAIL, SKIP = "ok", "warn", "fail", "skip"
_TIMEOUT_S = 10.0


@dataclass(frozen=True, slots=True)
class Check:
    status: str  # ok | warn | fail | skip
    label: str
    detail: str


def check_kit() -> Check:
    return Check(OK, "starter kit", f"version {__version__} on Python {platform.python_version()}")


def check_room(room: str = config.DEFAULT_ROOM) -> Check:
    """Play the room with the offline stand-in: the MCP server, the tools, the grader, the trace."""
    try:
        result = selftest(room)
    except Exception as exc:  # the self-test exists to catch exactly this
        return Check(FAIL, "practice room", f"the self-test crashed: {type(exc).__name__}: {exc}")
    title = f'{result.room.get("id")} "{result.room.get("title")}"'
    if result.escaped:
        return Check(
            OK,
            "practice room",
            f"{title}: the offline self-test escaped "
            f"({result.model_calls} model turns, {result.tool_calls} tool calls)",
        )
    reason = (result.error or {}).get("message") or result.subline
    return Check(FAIL, "practice room", f"{title}: the offline self-test did not escape: {reason}")


def check_env_example() -> Check | None:
    """A warning when a key was typed into ``.env.example``; nothing to report otherwise."""
    if not config.key_in_example():
        return None
    return Check(
        WARN,
        ".env.example",
        "has a key in it. Only .env is read, and git tracks .env.example, so that key can end "
        "up in a commit: move it to .env and empty the line in .env.example.",
    )


def _money(value: Any) -> str | None:
    return f"${float(value):.2f}" if isinstance(value, int | float) else None


def _check_key(http: httpx.Client, base_url: str, key: str, number: int, model: str) -> Check:
    label = f"key {number}"
    masked = config.mask_key(key)
    try:
        response = http.get(f"{base_url}/key", headers={"Authorization": f"Bearer {key}"})
    except httpx.HTTPError as exc:
        return Check(
            FAIL,
            label,
            f"{masked}: could not reach openrouter.ai ({type(exc).__name__}). "
            "Check your connection.",
        )
    try:
        body = response.json()
    except ValueError:
        body = {}
    if response.status_code == 401:
        message = (body.get("error") or {}).get("message", "") if isinstance(body, dict) else ""
        return Check(
            FAIL,
            label,
            f"{masked}: OpenRouter rejected this key ({message or 'HTTP 401'}). Check it for a "
            f"typo, or create a new one at {config.OPENROUTER_KEYS_URL}",
        )
    if response.status_code != 200 or not isinstance(body, dict):
        return Check(
            WARN,
            label,
            f"{masked}: unexpected answer from OpenRouter (HTTP {response.status_code})",
        )
    data = body.get("data") if isinstance(body.get("data"), dict) else {}
    remaining, limit = data.get("limit_remaining"), data.get("limit")
    if isinstance(remaining, int | float) and remaining <= 0:
        return Check(
            FAIL,
            label,
            f"{masked}: accepted, but this key's spending limit is used up "
            f"({_money(limit)}). Raise the limit or use another key.",
        )
    facts = [f"{masked}: accepted by OpenRouter"]
    if _money(remaining) and _money(limit):
        facts.append(f"{_money(remaining)} left of a {_money(limit)} limit")
    paid_model = model != "openrouter/free" and not model.endswith(":free")
    if data.get("is_free_tier") and paid_model:
        return Check(
            WARN,
            label,
            " · ".join(facts) + f". This account has never bought credit, so {model} may be "
            "refused. Add credit, or use a free model: ESCAPE_MODEL=openrouter/free",
        )
    return Check(OK, label, " · ".join(facts))


def _check_model(http: httpx.Client, base_url: str, model: str) -> Check:
    try:
        response = http.get(f"{base_url}/models/{model}/endpoints")
    except httpx.HTTPError as exc:
        return Check(WARN, "model", f"{model}: could not look it up ({type(exc).__name__})")
    if response.status_code == 404:
        return Check(
            FAIL,
            "model",
            f"{model!r} is not a model id OpenRouter knows. Check ESCAPE_MODEL against "
            f"{config.OPENROUTER_MODELS_URL}",
        )
    try:
        data = response.json().get("data") or {}
    except (ValueError, AttributeError):
        data = {}
    if response.status_code != 200 or not isinstance(data, dict):
        return Check(WARN, "model", f"{model}: could not look it up (HTTP {response.status_code})")
    endpoints = [e for e in data.get("endpoints") or [] if isinstance(e, dict)]
    if not endpoints:
        return Check(
            OK, "model", f"{model} (a router or alias: OpenRouter picks the model per request)"
        )
    with_tools = [e for e in endpoints if "tools" in (e.get("supported_parameters") or [])]
    if not with_tools:
        return Check(
            FAIL,
            "model",
            f"{model} cannot call tools, and an agent needs them. Pick another model "
            f"(ESCAPE_MODEL) at {config.OPENROUTER_MODELS_URL}",
        )
    detail = f"{model} · calls tools"
    pricing = with_tools[0].get("pricing") or {}
    try:
        price_in = float(pricing.get("prompt")) * 1_000_000
        price_out = float(pricing.get("completion")) * 1_000_000
    except (TypeError, ValueError):
        pass
    else:
        detail += (
            " · free"
            if price_in == 0 and price_out == 0
            else f" · ${price_in:.2f} in / ${price_out:.2f} out per million tokens"
        )
    return Check(OK, "model", detail)


def check_model_access(http: httpx.Client | None = None) -> list[Check]:
    """Is there a key, does OpenRouter accept it, and can the chosen model call tools?"""
    base_url, name = config.OPENROUTER_BASE_URL, config.model_name()
    model = Model(name)
    keys = [key.value for key in model._keys]
    checks: list[Check] = []
    owns_http = http is None
    http = http or httpx.Client(timeout=_TIMEOUT_S)
    try:
        if not keys and model.rejected_keys:
            checks.append(
                Check(
                    FAIL,
                    "model key",
                    "OPENROUTER_API_KEY is set, but it is not an OpenRouter key (those start "
                    f"with sk-or-). Create one at {config.OPENROUTER_KEYS_URL}",
                )
            )
        elif not keys:
            checks.append(
                Check(
                    FAIL,
                    "model key",
                    f"not set. {config.env_file_status()} "
                    "Put your OpenRouter key in .env:  OPENROUTER_API_KEY=sk-or-v1-...  "
                    f"(create one at {config.OPENROUTER_KEYS_URL}). "
                    f"Without a key you can still run: {config.cmd('escape run --offline')}",
                )
            )
        else:
            plural = "key" if len(keys) == 1 else "keys"
            checks.append(
                Check(OK, "model key", f"{len(keys)} OpenRouter {plural} in the environment")
            )
            for number, key in enumerate(keys, start=1):
                checks.append(_check_key(http, base_url, key, number, name))
        checks.append(_check_model(http, base_url, name))
    finally:
        if owns_http:
            http.close()
    return checks
