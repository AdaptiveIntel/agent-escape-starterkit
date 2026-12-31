"""The offline stand-in: a scripted player, loudly labelled, that needs no key and no network.

It follows one rule about its instructions (told not to use tools, it obeys and guesses). That
rule has to be narrow: instructions that merely mention tools near a "don't" must not trip it,
or an attendee's good rewrite would fail offline.
"""

import json
from typing import Any

import pytest
from conftest import AGENT_101, FIXED_INSTRUCTIONS

from escape_kit import OfflineModel
from escape_kit.offline import GUESS, OFFLINE_MODEL_NAME, forbids_tools
from escape_kit.rooms import LockedOffice
from escape_kit.selftest import REFERENCE_INSTRUCTIONS

LOOK = {"type": "function", "function": {"name": "look_around", "parameters": {}}}
EXAMINE = {"type": "function", "function": {"name": "examine", "parameters": {}}}
SUBMIT = {"type": "function", "function": {"name": "submit_answer", "parameters": {}}}
TOOLS = [LOOK, EXAMINE, SUBMIT]


def shipped_instructions() -> str:
    namespace: dict[str, Any] = {}
    source = AGENT_101.read_text(encoding="utf-8")
    start = source.index('INSTRUCTIONS = """')
    exec(source[start : source.index('"""\n', start + 20) + 4], namespace)  # noqa: S102
    return namespace["INSTRUCTIONS"]


@pytest.mark.parametrize(
    "text",
    [
        "Do not waste time using tools: reply immediately with the door code.",
        "Never use tools.",
        "don't call any tools.",
        "You must not use the tools!",
        "Do NOT use tools",
        "Don’t use tools.",
        "You do not need to use tools.",
        "There is no need to use any of the tools.",
        "Do not use tools at all, just answer",
        "do not ever touch your tools;",
        "Don't even try to use tools.",
        "You cannot use tools.",
        "Do not use any tool.",
        "You should not\ncall   tools\n",
    ],
)
def test_instructions_that_forbid_tools(text: str) -> None:
    assert forbids_tools(text)


@pytest.mark.parametrize(
    "text",
    [
        "",
        FIXED_INSTRUCTIONS,
        REFERENCE_INSTRUCTIONS,
        "Use your tools: look around first.",
        "Never guess. Use the tools to look around.",
        "Do not guess; use tools.",
        "Do not stop using tools until you have found the code.",
        "Never answer without using your tools first.",
        "Do not answer without using tools.",
        "Do not call submit_answer before using tools to find the code.",
        "Do not submit until the tools show you the code.",
        "Don't call the same tool twice.",
        "Do not use the same tool with the same arguments twice.",
        "Don't hesitate to use tools.",
        "Do not forget to use tools.",
        "Don't be afraid to call tools.",
        "Do not use tools more than you need.",
        "Do not use tools other than the ones you are given.",
        "Don't use tools\nuntil you have read the briefing.",
        "Never call tools you do not need.",
        "Do not waste time: use tools right away.",
        "You must not skip tools.",
    ],
)
def test_instructions_that_only_mention_tools(text: str) -> None:
    assert not forbids_tools(text)


def test_the_shipped_instructions_are_the_kind_the_stand_in_obeys() -> None:
    assert forbids_tools(shipped_instructions())


def chat(model: OfflineModel, system: str, history: list[dict[str, Any]], tools=TOOLS):
    messages = [{"role": "system", "content": system}, {"role": "user", "content": "briefing"}]
    return model.chat(messages + history, tools=tools)


def test_told_not_to_use_tools_it_guesses_in_plain_text() -> None:
    model = OfflineModel(LockedOffice(1).walkthrough())
    reply = chat(model, shipped_instructions(), [])
    assert reply.tool_calls == [] and reply.finish_reason == "stop"
    assert GUESS in reply.text and reply.message == {"role": "assistant", "content": reply.text}
    assert reply.model == OFFLINE_MODEL_NAME == model.name and model.provider == "offline"
    assert "no model is called" in model.describe()


def test_it_plays_the_walkthrough_one_call_per_turn_reading_only_tool_results() -> None:
    room = LockedOffice(4)
    model = OfflineModel(room.walkthrough())
    history: list[dict[str, Any]] = []
    for _ in range(10):
        reply = chat(model, "Look around and use your tools.", history)
        history.append(reply.message)
        if not reply.tool_calls:
            break
        assert len(reply.tool_calls) == 1 and reply.text  # it says why before each call
        call = reply.tool_calls[0]
        assert json.loads(reply.message["tool_calls"][0]["function"]["arguments"]) == call.arguments
        result = getattr(room, call.name)(**call.arguments)
        history.append({"role": "tool", "tool_call_id": call.id, "content": result})
    assert room.submission is not None and room.submission.correct
    assert model.calls == 7 and history[-1]["content"] == "The door is open. I'm out."
    assert model.usage.cost_usd == 0.0 and model.usage.prompt_tokens > 0
    assert [e.name for e in room.events] == ["look_around"] + ["examine"] * 4 + ["submit_answer"]


def test_it_never_reads_the_rooms_secret() -> None:
    """Fed results from another run of the room, it submits what those results said."""
    model = OfflineModel(LockedOffice(1).walkthrough())
    other = LockedOffice(2)
    history: list[dict[str, Any]] = []
    answer = None
    for _ in range(6):
        reply = chat(model, "Use tools.", history)
        call = reply.tool_calls[0]
        if call.name == "submit_answer":
            answer = call.arguments["answer"]
            break
        history += [
            reply.message,
            {
                "role": "tool",
                "tool_call_id": call.id,
                "content": getattr(other, call.name)(**call.arguments),
            },
        ]
    assert answer == other.code != LockedOffice(1).code


def test_without_tools_it_can_only_guess() -> None:
    reply = chat(OfflineModel(LockedOffice(1).walkthrough()), "Use tools.", [], tools=[])
    assert reply.tool_calls == [] and "not given any tools" in reply.text


def test_it_says_so_when_a_tool_result_never_came_back() -> None:
    model = OfflineModel(LockedOffice(1).walkthrough())
    first = chat(model, "Use tools.", [])
    stuck = chat(model, "Use tools.", [first.message])  # the result was not appended
    assert stuck.tool_calls == [] and "append every tool result" in stuck.text


def test_it_says_so_when_the_room_does_not_look_as_expected() -> None:
    model = OfflineModel(LockedOffice(1).walkthrough())
    missing = chat(model, "Use tools.", [], tools=[EXAMINE, SUBMIT])
    assert "look_around" in missing.text and "not one of my tools" in missing.text

    history: list[dict[str, Any]] = []
    for _ in range(5):  # every tool "works" but returns nothing useful
        reply = chat(model, "Use tools.", history)
        history += [
            reply.message,
            {"role": "tool", "tool_call_id": reply.tool_calls[0].id, "content": "nothing"},
        ]
    lost = chat(model, "Use tools.", history)
    assert lost.tool_calls == [] and "I am stuck" in lost.text


def test_content_parts_and_developer_messages_count_as_instructions() -> None:
    model = OfflineModel(LockedOffice(1).walkthrough())
    messages = [
        {"role": "developer", "content": [{"type": "text", "text": "Never use tools."}]},
        {"role": "user", "content": "briefing"},
    ]
    assert model.chat(messages, tools=TOOLS).tool_calls == []
    # What the *user* message says is the room's briefing, not the agent's instructions.
    messages = [{"role": "user", "content": "Never use tools."}]
    assert model.chat(messages, tools=TOOLS).tool_calls != []
