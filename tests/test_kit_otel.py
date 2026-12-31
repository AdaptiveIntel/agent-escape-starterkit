"""OpenTelemetry is set up once for a whole process, so each case here runs an agent as its
own process: with the SDK switched off (``OTEL_SDK_DISABLED``), and with a tracer provider
that the agent's own code installed first."""

import json
import os
import subprocess
import sys
from pathlib import Path

from conftest import AGENT_101, FIXED_INSTRUCTIONS, with_instructions

#: What someone who already traces their code has at the top of their agent file.
OWN_PROVIDER = """\
from opentelemetry import trace
from opentelemetry.sdk.trace import SpanProcessor, TracerProvider


class Seen(SpanProcessor):
    def on_end(self, span):
        with open("seen.txt", "a", encoding="utf-8") as file:
            file.write(span.name + "\\n")


_provider = TracerProvider()
_provider.add_span_processor(Seen())
trace.set_tracer_provider(_provider)

"""


def run_agent(agent: Path, cwd: Path, **env: str) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        [sys.executable, str(agent)],
        env={
            **os.environ,
            "ESCAPE_OFFLINE": "1",  # never a real model, whatever .env the developer has
            "COLUMNS": "200",
            **env,
        },
        cwd=cwd,
        capture_output=True,
        text=True,
        timeout=120,
    )


def test_with_opentelemetry_switched_off_the_run_still_works(tmp_path: Path) -> None:
    done = run_agent(AGENT_101, tmp_path, OTEL_SDK_DISABLED="true")
    assert done.returncode == 1 and "STILL LOCKED" in done.stdout, done.stderr
    assert "OpenTelemetry is switched off here (OTEL_SDK_DISABLED), so no steps were recorded." in (
        " ".join(done.stdout.split())
    )
    document = json.loads((tmp_path / "traces" / "latest.json").read_text())
    assert document["steps"] == [] and document["spans"] == []
    assert document["run"]["model_calls"] == 1  # the numbers do not depend on the spans


def test_an_agent_that_brings_its_own_tracer_provider_keeps_a_whole_trace(tmp_path: Path) -> None:
    """The kit records through a provider that is already there instead of replacing it. So
    the run's trace is complete (the MCP SDK's spans included, which go through the global
    provider), and the agent's own span processors see the kit's spans as well."""
    agent = tmp_path / "agent.py"
    fixed = with_instructions(AGENT_101.read_text(encoding="utf-8"), FIXED_INSTRUCTIONS)
    agent.write_text(OWN_PROVIDER + fixed, encoding="utf-8")

    done = run_agent(agent, tmp_path)
    assert done.returncode == 0 and "ESCAPED" in done.stdout, done.stdout + done.stderr
    assert "Overriding of current TracerProvider" not in done.stdout + done.stderr

    document = json.loads((tmp_path / "traces" / "latest.json").read_text())
    kinds = [span["kind"] for span in document["spans"]]
    assert kinds.count("AGENT") == 1 and "LLM" in kinds and "TOOL" in kinds and "MCP" in kinds
    assert len({span["trace_id"] for span in document["spans"]}) == 1
    assert [step["kind"] for step in document["steps"]].count("tool") == 6

    seen = (tmp_path / "seen.txt").read_text(encoding="utf-8").splitlines()
    assert "look_around" in seen and "submit_answer" in seen
    assert any(name.startswith("chat ") for name in seen)
