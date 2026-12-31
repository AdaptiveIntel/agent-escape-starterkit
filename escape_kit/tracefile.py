"""Saved runs: ``traces/<run id>.json`` and a self-contained ``.html`` page next to it.

The JSON file holds three things: ``run`` (the result and its numbers),
``steps`` (the model and tool calls in order, easy to read) and ``spans`` (the
raw OpenTelemetry spans the steps were derived from). The HTML page is the same
data with a small viewer; it loads nothing from the network, so it can be
opened from disk, attached to an email or dropped into a chat.

``latest.json`` and ``latest.html`` are copies of the newest run.
"""

import html
import json
import secrets
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any

from . import __version__, config, tracing

__all__ = [
    "FORMAT",
    "SavedRun",
    "find_run",
    "list_runs",
    "load_run",
    "new_run_id",
    "render_html",
    "run_paths",
    "save_run",
    "steps_from_spans",
]

FORMAT = "agent-escape-run/1"
LATEST = "latest"


def new_run_id(room_id: str) -> str:
    """Sortable and unique enough: ``20270616-101502-room_1-3fa9``."""
    return f"{datetime.now().strftime('%Y%m%d-%H%M%S')}-{room_id}-{secrets.token_hex(2)}"


# -- spans → steps ---------------------------------------------------------------------------


def _loads(value: Any) -> Any:
    if not isinstance(value, str):
        return value
    try:
        return json.loads(value)
    except ValueError:
        return None


def _content_text(content: Any) -> str:
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        return "".join(str(p.get("text", "")) for p in content if isinstance(p, dict))
    return ""


def _messages_from_attributes(attributes: dict[str, Any], prefix: str) -> list[dict[str, Any]]:
    """Rebuild chat messages from the flattened OpenInference attributes."""
    messages: dict[int, dict[str, Any]] = {}
    calls: dict[tuple[int, int], dict[str, Any]] = {}
    for key, value in attributes.items():
        if not key.startswith(prefix + "."):
            continue
        parts = key[len(prefix) + 1 :].split(".")
        if len(parts) < 3 or not parts[0].isdigit() or parts[1] != "message":
            continue
        index = int(parts[0])
        message = messages.setdefault(index, {})
        if parts[2] in ("role", "content", "tool_call_id") and len(parts) == 3:
            message[parts[2]] = value
        elif parts[2] == "tool_calls" and len(parts) >= 6 and parts[3].isdigit():
            call = calls.setdefault((index, int(parts[3])), {"function": {}})
            if parts[5] == "id":
                call["id"] = value
            elif parts[5] == "function" and len(parts) == 7:
                call["function"][parts[6]] = value
    for (index, _), call in sorted(calls.items()):
        messages[index].setdefault("tool_calls", []).append(call)
    return [messages[i] for i in sorted(messages)]


def _model_step(span: dict[str, Any]) -> dict[str, Any]:
    a = span.get("attributes") or {}
    output = _loads(a.get(tracing.OUTPUT_VALUE))
    if not isinstance(output, dict):
        rebuilt = _messages_from_attributes(a, tracing.LLM_OUTPUT_MESSAGES)
        output = rebuilt[0] if rebuilt else {}
    request = _loads(a.get(tracing.INPUT_VALUE))
    messages = request.get("messages") if isinstance(request, dict) else None
    if not isinstance(messages, list):
        messages = _messages_from_attributes(a, tracing.LLM_INPUT_MESSAGES)
    tool_calls = []
    for call in output.get("tool_calls") or []:
        function = call.get("function") or {} if isinstance(call, dict) else {}
        raw = function.get("arguments", "")
        parsed = _loads(raw) if isinstance(raw, str) and raw.strip() else ({} if raw == "" else raw)
        tool_calls.append(
            {"name": function.get("name", ""), "arguments": raw if parsed is None else parsed}
        )
    failed = span.get("status") == "ERROR"
    return {
        "kind": "model",
        "name": span.get("name", ""),
        "model": a.get(tracing.LLM_MODEL, ""),
        "text": _content_text(output.get("content")),
        "reasoning": output.get("reasoning") or "",
        "tool_calls": tool_calls,
        "finish_reason": a.get("escape.finish_reason"),
        "prompt_tokens": a.get(tracing.LLM_TOKENS_PROMPT),
        "completion_tokens": a.get(tracing.LLM_TOKENS_COMPLETION),
        "reasoning_tokens": a.get(tracing.LLM_TOKENS_REASONING),
        "cost_usd": a.get(tracing.LLM_COST_TOTAL),
        "messages": messages,
        "retries": [e for e in span.get("events") or [] if e.get("name") == "model_call_failed"],
        "duration_ms": span.get("duration_ms"),
        "failed": failed,
        "error": span.get("status_message") if failed else None,
        "span_id": span.get("span_id"),
    }


def _tool_step(span: dict[str, Any], children: list[dict[str, Any]]) -> dict[str, Any]:
    a = span.get("attributes") or {}
    raw_input = a.get(tracing.INPUT_VALUE, "")
    arguments = _loads(raw_input) if a.get(tracing.INPUT_MIME) == tracing.MIME_JSON else None
    failed = span.get("status") == "ERROR"
    return {
        "kind": "tool",
        "name": a.get(tracing.TOOL_NAME) or span.get("name", ""),
        "arguments": arguments if arguments is not None else raw_input,
        "result": a.get(tracing.OUTPUT_VALUE, ""),
        "protocol": [child.get("name", "") for child in children],
        "duration_ms": span.get("duration_ms"),
        "failed": failed,
        "error": span.get("status_message") if failed else None,
        "span_id": span.get("span_id"),
    }


def steps_from_spans(spans: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """The run as a numbered list of model calls and tool calls, in the order they started."""
    ordered = sorted(
        spans, key=lambda s: (s.get("start_unix_nano") or 0, s.get("end_unix_nano") or 0)
    )
    children: dict[str | None, list[dict[str, Any]]] = {}
    for span in ordered:
        children.setdefault(span.get("parent_span_id"), []).append(span)
    steps: list[dict[str, Any]] = []
    for span in ordered:
        if span.get("scope") != tracing.SCOPE:
            continue
        if span.get("kind") == tracing.KIND_LLM:
            steps.append(_model_step(span))
        elif span.get("kind") == tracing.KIND_TOOL:
            steps.append(_tool_step(span, children.get(span.get("span_id"), [])))
    for number, step in enumerate(steps, start=1):
        step["n"] = number
    return steps


# -- files -----------------------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class SavedRun:
    json_path: Path
    html_path: Path
    latest_html: Path


def run_paths(run_id: str, directory: Path | None = None) -> tuple[Path, Path]:
    """Where a run's ``.json`` and ``.html`` files live."""
    directory = directory or config.traces_dir()
    return directory / f"{run_id}.json", directory / f"{run_id}.html"


def save_run(
    run: dict[str, Any], spans: list[dict[str, Any]], directory: Path | None = None
) -> SavedRun:
    """Write ``<run id>.json`` and ``.html`` and refresh the ``latest.*`` copies."""
    directory = directory or config.traces_dir()
    directory.mkdir(parents=True, exist_ok=True)
    document = {
        "format": FORMAT,
        "kit_version": __version__,
        "run": run,
        "steps": steps_from_spans(spans),
        "spans": spans,
    }
    run_id = str(run.get("run_id") or new_run_id("run"))
    as_json = json.dumps(document, indent=2, ensure_ascii=False, default=str) + "\n"
    as_html = render_html(document)
    json_path, html_path = run_paths(run_id, directory)
    json_path.write_text(as_json, encoding="utf-8")
    html_path.write_text(as_html, encoding="utf-8")
    (directory / f"{LATEST}.json").write_text(as_json, encoding="utf-8")
    latest_html = directory / f"{LATEST}.html"
    latest_html.write_text(as_html, encoding="utf-8")
    return SavedRun(json_path, html_path, latest_html)


def list_runs(directory: Path | None = None) -> list[Path]:
    """Saved runs, newest first (the ``latest.json`` copy is not listed)."""
    directory = directory or config.traces_dir()
    if not directory.is_dir():
        return []
    return sorted(
        (p for p in directory.glob("*.json") if p.stem != LATEST),
        key=lambda p: (p.stat().st_mtime, p.name),
        reverse=True,
    )


def find_run(reference: str | None = None, directory: Path | None = None) -> Path:
    """Resolve ``latest``, a run id, a unique part of one, or a path to a saved run's JSON file."""
    directory = directory or config.traces_dir()
    if not reference or reference == LATEST:
        latest = directory / f"{LATEST}.json"
        if latest.is_file():
            return latest
        raise FileNotFoundError(
            f"No saved run in {config.display_path(directory)}/ yet. "
            f"Run one first: {config.cmd('escape run')}"
        )
    direct = Path(reference)
    for candidate in (direct, direct.with_suffix(".json"), directory / f"{reference}.json"):
        if candidate.is_file() and candidate.suffix == ".json":
            return candidate
    matches = [p for p in list_runs(directory) if reference in p.stem]
    if len(matches) == 1:
        return matches[0]
    if matches:
        names = ", ".join(p.stem for p in matches[:5])
        raise FileNotFoundError(f"{reference!r} matches several runs: {names}")
    raise FileNotFoundError(
        f"No saved run called {reference!r} in {config.display_path(directory)}/"
    )


def load_run(path: Path) -> dict[str, Any]:
    """Read a saved run. Raises ``ValueError`` when the file is not one."""
    try:
        document = json.loads(path.read_text(encoding="utf-8"))
    except ValueError as exc:
        raise ValueError(f"{config.display_path(path)} is not valid JSON: {exc}") from exc
    if not isinstance(document, dict) or not isinstance(document.get("run"), dict):
        raise ValueError(f"{config.display_path(path)} is not a saved Agent Escape run")
    document.setdefault("spans", [])
    if not isinstance(document.get("steps"), list):
        document["steps"] = steps_from_spans(document["spans"])
    return document


# -- the HTML page ---------------------------------------------------------------------------


def _embed(document: dict[str, Any]) -> str:
    """JSON that is safe inside a ``<script>`` element whatever a model or a tool wrote."""
    return (
        json.dumps(document, ensure_ascii=False, default=str)
        .replace("&", "\\u0026")
        .replace("<", "\\u003c")
        .replace(">", "\\u003e")
        .replace("\u2028", "\\u2028")
        .replace("\u2029", "\\u2029")
    )


def render_html(document: dict[str, Any]) -> str:
    run = document.get("run") or {}
    room = run.get("room") or {}
    title = f"{run.get('headline', 'Run')} · Room {room.get('number', '')} {room.get('title', '')}"
    return _PAGE.replace("__TITLE__", html.escape(title)).replace("__DATA__", _embed(document))


_PAGE = r"""<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>__TITLE__</title>
<style>
:root {
  --bg: #f6f7f9; --card: #ffffff; --ink: #1b1f24; --muted: #5d6673; --line: #dfe3e8;
  --good: #167c3a; --good-bg: #e3f5e9; --bad: #b3261e; --bad-bg: #fde8e6;
  --warn: #8a5a00; --warn-bg: #fff3d6; --model: #5b3fd1; --tool: #0b6e99; --code: #f0f2f5;
}
@media (prefers-color-scheme: dark) {
  :root {
    --bg: #14171c; --card: #1c2027; --ink: #e6e9ee; --muted: #9aa4b2; --line: #2e343d;
    --good: #5fd38a; --good-bg: #153222; --bad: #ff8a80; --bad-bg: #3a1917;
    --warn: #ffcf66; --warn-bg: #3a2c0b; --model: #b3a1ff; --tool: #6cc5ea; --code: #252a33;
  }
}
* { box-sizing: border-box; }
body { margin: 0; background: var(--bg); color: var(--ink);
  font: 15px/1.5 system-ui, -apple-system, "Segoe UI", Roboto, sans-serif; }
main { max-width: 940px; margin: 0 auto; padding: 28px 18px 64px; }
h1 { font-size: 24px; margin: 4px 0 2px; }
h2 { font-size: 13px; letter-spacing: .08em; text-transform: uppercase; color: var(--muted);
  margin: 30px 0 10px; }
.eyebrow { font-size: 12px; letter-spacing: .1em; text-transform: uppercase; color: var(--muted); }
.badge { display: inline-block; font-weight: 700; padding: 3px 12px; border-radius: 999px;
  margin-right: 10px; }
.good { color: var(--good); background: var(--good-bg); }
.bad { color: var(--bad); background: var(--bad-bg); }
.warn { color: var(--warn); background: var(--warn-bg); }
.card { background: var(--card); border: 1px solid var(--line); border-radius: 10px;
  padding: 14px 16px; margin: 10px 0; }
.facts { display: grid; grid-template-columns: repeat(auto-fit, minmax(150px, 1fr)); gap: 10px; }
.fact { background: var(--card); border: 1px solid var(--line); border-radius: 10px; padding: 9px 12px; }
.fact b { display: block; font-size: 17px; }
.fact span { color: var(--muted); font-size: 12px; }
ul { margin: 6px 0; padding-left: 20px; }
.miles { list-style: none; padding: 0; display: flex; flex-wrap: wrap; gap: 6px 16px; }
.miles .yes { color: var(--good); } .miles .no { color: var(--muted); }
.step { display: grid; grid-template-columns: 34px 1fr; gap: 0 12px; }
.num { color: var(--muted); text-align: right; padding-top: 15px; font-variant-numeric: tabular-nums; }
.head { display: flex; flex-wrap: wrap; align-items: baseline; gap: 8px; }
.chip { font-size: 11px; font-weight: 700; letter-spacing: .06em; padding: 1px 8px;
  border-radius: 4px; color: #fff; }
.chip.model { background: var(--model); } .chip.tool { background: var(--tool); }
.chip.err { background: var(--bad); }
@media (prefers-color-scheme: dark) { .chip { color: #111; } }
.meta { color: var(--muted); font-size: 12.5px; margin-left: auto; }
code, pre { font: 13px/1.45 ui-monospace, SFMono-Regular, Menlo, Consolas, monospace; }
pre { background: var(--code); border-radius: 7px; padding: 9px 11px; margin: 8px 0 2px;
  white-space: pre-wrap; overflow-wrap: anywhere; }
.said { border-left: 3px solid var(--model); padding: 2px 0 2px 11px; margin: 8px 0 2px;
  white-space: pre-wrap; overflow-wrap: anywhere; }
.call { display: block; margin: 6px 0 0; overflow-wrap: anywhere; }
.call::before { content: "→ "; color: var(--muted); }
details { margin-top: 8px; } summary { cursor: pointer; color: var(--muted); font-size: 13px; }
.msg { border-top: 1px dashed var(--line); padding: 6px 0; }
.role { font-size: 11px; font-weight: 700; letter-spacing: .06em; text-transform: uppercase;
  color: var(--muted); }
table { border-collapse: collapse; width: 100%; font-size: 13px; }
td, th { text-align: left; padding: 4px 8px; border-bottom: 1px solid var(--line); vertical-align: top; }
.err-text { color: var(--bad); }
footer { color: var(--muted); font-size: 12.5px; margin-top: 34px; }
</style>
</head>
<body>
<main id="app"></main>
<script id="data" type="application/json">__DATA__</script>
<script>
"use strict";
const doc = JSON.parse(document.getElementById("data").textContent);
const run = doc.run || {}, steps = doc.steps || [], spans = doc.spans || [];
const room = run.room || {}, model = run.model || {}, agent = run.agent || {};

// Everything below builds DOM nodes and sets text. Nothing from the run is parsed as HTML.
function el(tag, attrs, ...kids) {
  const node = document.createElement(tag);
  for (const [key, value] of Object.entries(attrs || {})) {
    if (value === null || value === undefined || value === false) continue;
    if (key === "class") node.className = value; else node.setAttribute(key, value);
  }
  for (const kid of kids.flat(Infinity)) {
    if (kid === null || kid === undefined || kid === false) continue;
    node.append(kid);
  }
  return node;
}
const ms = v => v == null ? "" : (v >= 1000 ? (v / 1000).toFixed(1) + " s" : Math.round(v) + " ms");
const usd = v => v == null ? "not reported" : "$" + Number(v).toFixed(4);
const num = v => v == null ? "0" : Number(v).toLocaleString("en-US");
const show = v => typeof v === "string" ? v : JSON.stringify(v, null, 2);
function args(value) {
  if (value == null || value === "") return "";
  if (typeof value === "string") return value;
  return Object.entries(value).map(([k, v]) => k + "=" + JSON.stringify(v)).join(", ");
}
function fold(label, ...kids) { return el("details", null, el("summary", null, label), kids); }
function fact(value, label) { return el("div", {class: "fact"}, el("b", null, value), el("span", null, label)); }

function messageView(message) {
  const calls = (message.tool_calls || []).map(call => {
    const fn = call.function || {};
    return el("code", {class: "call"}, (fn.name || "") + "(" + (fn.arguments || "") + ")");
  });
  const label = message.role + (message.tool_call_id ? "  (result for " + message.tool_call_id + ")" : "");
  const content = message.content == null ? "" : show(message.content);
  return el("div", {class: "msg"}, el("div", {class: "role"}, label), content && el("pre", null, content), calls);
}

function stepView(step) {
  const isModel = step.kind === "model";
  const head = el("div", {class: "head"},
    el("span", {class: "chip " + (isModel ? "model" : "tool")}, isModel ? "MODEL" : "TOOL"),
    step.failed && el("span", {class: "chip err"}, "ERROR"),
    el("b", null, isModel ? (step.model || step.name) : step.name + "(" + args(step.arguments) + ")"),
    el("span", {class: "meta"}, isModel
      ? [num(step.prompt_tokens), " in / ", num(step.completion_tokens), " out · ", usd(step.cost_usd), " · ", ms(step.duration_ms)]
      : ms(step.duration_ms)));
  const body = [];
  if (isModel) {
    if (step.text) body.push(el("div", {class: "said"}, step.text));
    for (const call of step.tool_calls || []) {
      body.push(el("code", {class: "call"}, call.name + "(" + args(call.arguments) + ")"));
    }
    if (!step.text && !(step.tool_calls || []).length && !step.failed) {
      body.push(el("div", {class: "said"}, "(the model returned nothing" +
        (step.finish_reason ? "; finish reason: " + step.finish_reason : "") + ")"));
    }
    if (step.error) body.push(el("pre", {class: "err-text"}, step.error));
    if (step.reasoning) body.push(fold("the model's reasoning", el("pre", null, step.reasoning)));
    if ((step.retries || []).length) {
      body.push(fold(step.retries.length + " failed attempt(s) before this answer",
        el("pre", null, show(step.retries))));
    }
    const sent = step.messages || [];
    body.push(fold("what the model was sent (" + sent.length + " messages)", sent.map(messageView)));
  } else {
    body.push(el("pre", {class: step.failed ? "err-text" : null}, step.result || "(empty result)"));
    if ((step.protocol || []).length) {
      body.push(fold("MCP spans under this call", el("pre", null, step.protocol.join("\n"))));
    }
  }
  return el("div", {class: "step"}, el("div", {class: "num"}, String(step.n)), el("div", {class: "card"}, head, body));
}

const app = document.getElementById("app");
app.append(
  el("div", {class: "eyebrow"}, "Agent Escape · local practice run"),
  el("h1", null, "Room " + (room.number ?? "") + ": " + (room.title || "")),
  el("p", null, el("span", {class: "badge " + (run.tone || "warn")}, run.headline || ""), run.subline || ""),
  el("div", {class: "facts"},
    run.score && fact(Number(run.score.final).toFixed(1) + " / 100", "practice score (" + (run.scoring_mode || "local") + ")"),
    fact(ms(run.elapsed_ms), "of " + room.time_limit_s + " s"),
    fact(usd(run.cost_usd), "of $" + Number(room.budget_usd ?? 0).toFixed(2) + " budget"),
    fact(num(run.model_calls) + " / " + num(run.tool_calls), "model calls / tool calls"),
    fact(num(run.prompt_tokens) + " / " + num(run.completion_tokens), "tokens in / out")),
  el("p", {class: "meta"}, "agent ", el("code", null, agent.path || agent.name || ""), " · model ",
    el("code", null, model.name || ""), model.offline && " (offline stand-in: no model was called)",
    " · seed ", String(run.seed ?? ""), " · ", run.started_at || ""));

const story = [];
if (run.error) {
  story.push(el("p", {class: "err-text"}, "[" + run.error.code + "] " + run.error.message));
  if (run.error.hint) story.push(el("p", null, run.error.hint));
}
if ((run.diagnosis || []).length) story.push(el("ul", null, run.diagnosis.map(line => el("li", null, line))));
if ((run.milestones || []).length) {
  story.push(el("ul", {class: "miles"}, run.milestones.map(([label, done]) =>
    el("li", {class: done ? "yes" : "no"}, (done ? "✓ " : "✗ ") + label))));
}
if ((run.next_steps || []).length) {
  story.push(el("p", null, el("b", null, "Next step")), el("ul", null, run.next_steps.map(line => el("li", null, line))));
}
if (story.length) app.append(el("h2", null, "What happened"), el("div", {class: "card"}, story));

app.append(el("h2", null, "The run, step by step"));
if (steps.length) app.append(...steps.map(stepView));
else app.append(el("div", {class: "card"}, (run.model_calls || run.tool_calls)
  ? "The steps of this run were not recorded (OpenTelemetry was switched off)."
  : "No model or tool call was made in this run."));

app.append(el("h2", null, "Raw trace"));
app.append(el("div", {class: "card"},
  el("div", null, spans.length + " OpenTelemetry spans · trace id ", el("code", null, run.trace_id || "none")),
  fold("show every span", el("table", null,
    el("tr", null, ["span", "kind", "scope", "duration", "status"].map(h => el("th", null, h))),
    spans.map(span => el("tr", null,
      el("td", null, span.name, fold("attributes", el("pre", null, show(span.attributes)))),
      el("td", null, span.kind), el("td", null, span.scope), el("td", null, ms(span.duration_ms)),
      el("td", {class: span.status === "ERROR" ? "err-text" : null}, span.status)))))));
app.append(el("footer", null, "Saved by the Agent Escape starter kit " + (doc.kit_version || "") +
  ". This page is self-contained: it loads nothing from the network."));
</script>
</body>
</html>
"""
