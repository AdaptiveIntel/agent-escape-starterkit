"""A complete offline run of a room. ``escape doctor`` uses it to prove the kit works.

The agent here is the reference loop: the same shape as Agent 101, with
instructions that let the stand-in play. It does not read or depend on your
agent file, so it passes or fails on the kit alone.
"""

import io

from rich.console import Console

from . import config
from .runner import RunResult, run

REFERENCE_INSTRUCTIONS = (
    "You are locked in a room. Look around, follow the clues with your tools, "
    "and submit the answer once you have found it."
)


def reference_agent(room, model, max_steps: int = 12) -> None:
    messages = [
        {"role": "system", "content": REFERENCE_INSTRUCTIONS},
        {"role": "user", "content": room.briefing},
    ]
    for _ in range(max_steps):
        reply = model.chat(messages, tools=room.tools)
        messages.append(reply.message)
        if not reply.tool_calls:
            break
        for call in reply.tool_calls:
            result = room.call(call.name, call.arguments)
            messages.append({"role": "tool", "tool_call_id": call.id, "content": result})
        if room.done:
            break


def selftest(room: str = config.DEFAULT_ROOM) -> RunResult:
    """Play ``room`` with the offline stand-in, printing nothing and saving nothing."""
    silent = Console(file=io.StringIO(), width=120)
    return run(reference_agent, room=room, offline=True, console=silent, save=False)
