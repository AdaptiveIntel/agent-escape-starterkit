"""The offline stand-in: plays a room without calling any model.

``escape run --offline`` swaps the model for this class. It needs no key and no
network, costs nothing, and gives the same answer every time, which makes it
the kit's self-test and a way to see a whole run before you have a key.

**It is not a language model.** It plays the room's recorded walkthrough, one
tool call per turn, reading what it needs out of the tool results the agent
feeds back (it never looks at the room's secret). It follows exactly one rule
about its instructions: if the system prompt tells it not to use tools, it
obeys, and guesses. So it shows what a run looks like and whether your agent
loop is wired up correctly. It cannot tell you whether your instructions are
good; only a real model can.
"""

import json
import re
from collections.abc import Sequence
from typing import Any

from .model import ChatModel
from .rooms.base import Move

__all__ = ["OFFLINE_MODEL_NAME", "OfflineModel", "forbids_tools"]

OFFLINE_MODEL_NAME = "offline-stand-in"
GUESS = "1234"

# "Do not waste time using tools." Deliberately narrow: an instruction that merely mentions
# tools next to a "don't" ("don't call the same tool twice", "never answer without using your
# tools") must not count, or good instructions would make the stand-in refuse to play.
_NEGATION = (
    r"(?:do not|don't|dont|never|must not|mustn't|should not|shouldn't|cannot|can't|no need to)"
)
_FILLER = r"(?:(?:ever|even|waste\s+(?:any\s+)?time|bother|try\s+to|need\s+to)\s+)*"
_VERB = r"(?:us(?:e|ing)|call(?:ing)?|touch(?:ing)?)"
_DETERMINERS = r"(?:(?:any|the|your|these|those|a|single|of)\s+){0,3}"
_END_OF_CLAUSE = r"(?=\s*(?:[.!:;]|$|at\s+all\b|whatsoever\b))"
_FORBIDS_TOOLS = re.compile(
    rf"\b{_NEGATION}\s+{_FILLER}{_VERB}\s+{_DETERMINERS}tools?\b{_END_OF_CLAUSE}",
    re.IGNORECASE,
)


def forbids_tools(instructions: str) -> bool:
    """True when the text plainly tells the reader not to use tools at all.

    "Do not waste time using tools." counts. "Don't call the same tool twice" and
    "never answer without using your tools" do not.
    """
    return bool(_FORBIDS_TOOLS.search(instructions.replace("’", "'")))


def _text(content: Any) -> str:
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        return " ".join(str(part.get("text", "")) for part in content if isinstance(part, dict))
    return ""


def _tokens(value: Any) -> int:
    return max(1, len(json.dumps(value, default=str)) // 4)


class OfflineModel(ChatModel):
    """A scripted player with the same ``chat`` interface as :class:`~escape_kit.Model`."""

    provider = "offline"

    def __init__(self, moves: Sequence[Move]) -> None:
        super().__init__(OFFLINE_MODEL_NAME)
        self.moves = list(moves)

    def describe(self) -> str:
        return f"{self.name} (no model is called)"

    def _complete(self, payload: dict[str, Any], timeout_s: float) -> dict[str, Any]:
        messages = payload.get("messages") or []
        tools = payload.get("tools") or []
        available = [t.get("function", {}).get("name", "") for t in tools if isinstance(t, dict)]
        instructions = " ".join(
            _text(m.get("content")) for m in messages if m.get("role") in ("system", "developer")
        )
        calls_made = sum(
            len(m.get("tool_calls") or []) for m in messages if m.get("role") == "assistant"
        )
        results = [_text(m.get("content")) for m in messages if m.get("role") == "tool"]

        tool_call: dict[str, Any] | None = None
        if forbids_tools(instructions):
            text = f"I don't need to look around. The code is {GUESS}."
        elif not available:
            text = f"I was not given any tools, so all I can do is guess: {GUESS}."
        elif len(results) < calls_made:
            text = (
                "I asked for a tool and never saw its result, so I am stuck. "
                "(The agent loop has to append every tool result to the messages.)"
            )
        elif calls_made >= len(self.moves):
            escaped = bool(results) and results[-1].startswith("CORRECT")
            text = "The door is open. I'm out." if escaped else "I have no moves left."
        else:
            move = self.moves[calls_made]
            arguments = move.arguments(results) if callable(move.arguments) else move.arguments
            if move.tool not in available:
                text = (
                    f"I wanted to call {move.tool}, but it is not one of my tools "
                    f"({', '.join(available)}). I am stuck."
                )
            elif arguments is None:
                text = (
                    "I expected to find something in the last tool result and did not. "
                    "I only know one way through this room, so I am stuck."
                )
            else:
                text = move.thought
                tool_call = {
                    "id": f"call_{calls_made + 1}",
                    "type": "function",
                    "function": {"name": move.tool, "arguments": json.dumps(arguments)},
                }

        message: dict[str, Any] = {"role": "assistant", "content": text}
        if tool_call is not None:
            message["tool_calls"] = [tool_call]
        return {
            "id": f"offline-{self.calls + 1}",
            "object": "chat.completion",
            "model": self.name,
            "choices": [
                {
                    "index": 0,
                    "message": message,
                    "finish_reason": "tool_calls" if tool_call else "stop",
                }
            ],
            "usage": {
                "prompt_tokens": _tokens(messages) + _tokens(tools),
                "completion_tokens": _tokens(message),
                "cost": 0.0,
            },
        }
