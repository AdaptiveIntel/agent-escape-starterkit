"""``Room``: what an agent holds. Everything here goes through the Model Context Protocol, the
same way a run does: an MCP client talking to the room's MCP server."""

import json

import pytest

from escape_kit import Room, ToolCall, tracing
from escape_kit.room import _openai_name, _parse_arguments, _strip_titles, _tidy_validation
from escape_kit.rooms import LockedOffice

TOOL_NAMES = ["look_around", "examine", "submit_answer"]


@pytest.fixture
def room():
    with Room(LockedOffice(7)) as opened:
        yield opened


# -- discovery ---------------------------------------------------------------------------------------


def test_the_briefing_is_the_mcp_servers_instructions(room: Room) -> None:
    assert room.briefing == room.backend.briefing()
    assert room.briefing.startswith("ROOM 1: THE LOCKED OFFICE")
    assert "submit_answer" in room.briefing and "120 seconds" in room.briefing
    assert room.backend.code not in room.briefing  # the briefing never carries the answer


def test_tools_are_discovered_over_mcp_in_chat_completions_format(room: Room) -> None:
    assert room.tool_names == TOOL_NAMES == [tool.name for tool in room.mcp_tools]
    for tool in room.tools:
        assert set(tool) == {"type", "function"} and tool["type"] == "function"
        function = tool["function"]
        assert set(function) == {"name", "description", "parameters"}
        assert function["description"]
        assert function["parameters"]["type"] == "object"
        assert "properties" in function["parameters"]
    assert json.loads(json.dumps(room.tools)) == room.tools  # plain data, ready for a request


def test_tool_schemas_say_what_to_pass(room: Room) -> None:
    by_name = {tool["function"]["name"]: tool["function"] for tool in room.tools}
    assert by_name["look_around"]["parameters"] == {"type": "object", "properties": {}}
    examine = by_name["examine"]["parameters"]
    assert examine["required"] == ["item"]
    assert examine["properties"]["item"]["type"] == "string"
    assert "desk" in examine["properties"]["item"]["description"]
    submit = by_name["submit_answer"]
    assert "ONE" in submit["description"] and "4-digit" in submit["description"]
    assert submit["parameters"]["required"] == ["answer"]
    assert "title" not in json.dumps(room.tools)  # pydantic's titles are stripped


# -- calling tools -------------------------------------------------------------------------------------


def test_call_accepts_a_dict_a_json_string_or_the_models_tool_call(room: Room) -> None:
    assert "office" in room.call("look_around")
    assert "office" in room.call("look_around", "")
    assert "office" in room.call("look_around", "null")
    assert "brass key" in room.call("examine", {"item": "coat"})
    assert "drawer" in room.call("examine", '{"item": "desk"}')
    assert "DOOR CODE" in room.call(ToolCall("call_1", "examine", {"item": "drawer"}))
    assert room.calls == 6
    assert [event.name for event in room.backend.events] == ["look_around"] * 3 + ["examine"] * 3


def test_an_agent_can_escape_through_the_facade(room: Room) -> None:
    room.call("look_around")
    room.call("examine", {"item": "corkboard"})
    room.call("examine", {"item": "coat"})
    card = room.call("examine", {"item": "drawer"})
    assert not room.done
    code = card.split("DOOR CODE (new, from Monday): ")[1][:4]
    assert room.call("submit_answer", {"answer": code}).startswith("CORRECT")
    assert room.done and room.backend.submission.correct


# -- problems the model can fix come back as text ------------------------------------------------------


def test_an_unknown_tool_lists_the_real_ones(room: Room) -> None:
    assert room.call("open_door", {}) == (
        "ERROR: Unknown tool: open_door. Your tools are: look_around, examine, submit_answer."
    )
    assert not room.backend.events  # it never reached the room, and the clock has not started
    assert room.backend.started_at is None


def test_arguments_that_are_not_json_are_explained(room: Room) -> None:
    reply = room.call("examine", "{not json")
    assert reply.startswith("ERROR: examine: the arguments were not valid JSON")
    assert room.call("examine", "[1]") == (
        'ERROR: examine: the arguments must be a JSON object, for example {"item": "desk"}.'
    )
    assert room.call("examine", 5).startswith("ERROR: examine: the arguments must be a JSON object")
    assert not room.backend.events


def test_wrong_arguments_are_explained_in_one_line(room: Room) -> None:
    assert room.call("examine", {}) == "ERROR: examine: bad arguments: item: Field required"
    assert room.call("examine", {"item": 5}) == (
        "ERROR: examine: bad arguments: item: Input should be a valid string"
    )
    assert room.call("submit_answer", {}) == (
        "ERROR: submit_answer: bad arguments: answer: Field required"
    )
    assert not room.backend.events and room.backend.submission is None


def test_the_single_submission_holds_over_mcp(room: Room) -> None:
    first = room.call("submit_answer", {"answer": "0000"})
    assert first.startswith("WRONG")
    assert room.done
    assert room.call("submit_answer", {"answer": "0000"}) == first  # a replay: the same verdict
    assert room.call("submit_answer", {"answer": "1111"}) == (
        "ERROR: answer_conflict: you already submitted '0000'. The first submission is final."
    )
    assert room.call("examine", {"item": "desk"}) == (
        "ERROR: room_closed: an answer was already submitted. This run is over."
    )


def test_time_left_and_done_follow_the_clock() -> None:
    now = [100.0]
    with Room(LockedOffice(1, time_limit_s=30, clock=lambda: now[0])) as room:
        assert room.time_left == 30 and not room.done
        room.call("look_around")
        now[0] += 12
        assert room.time_left == 18 and not room.done
        now[0] += 18
        assert room.time_left == 0 and room.done
        assert room.call("look_around").startswith("ERROR: time_up")
        assert room.call("submit_answer", {"answer": "1"}).startswith("ERROR: time_up")


# -- lifecycle -----------------------------------------------------------------------------------------


def test_a_room_must_be_open_to_be_called() -> None:
    room = Room(LockedOffice(1))
    assert room.tools == [] and room.briefing == ""
    with pytest.raises(RuntimeError, match="not open"):
        room.call("look_around")
    assert room.open() is room.open()  # opening twice is harmless
    assert "office" in room.call("look_around")
    room.close()
    room.close()  # and so is closing twice
    with pytest.raises(RuntimeError, match="not open"):
        room.call("look_around")


# -- traces --------------------------------------------------------------------------------------------


def test_every_call_is_a_tool_span_with_the_mcp_span_beneath_it(room: Room) -> None:
    with tracing.record_run("test", {tracing.SPAN_KIND: tracing.KIND_AGENT}) as (_, recorder):
        room.call("examine", {"item": "coat"})
        room.call("nope")
        room.call("examine", "{oops")
    spans = recorder.sorted()
    root = spans[0]
    assert root["kind"] == "AGENT" and root["parent_span_id"] is None
    tools = [s for s in spans if s["kind"] == "TOOL"]
    assert [s["name"] for s in tools] == ["examine", "nope", "examine"]
    assert all(s["parent_span_id"] == root["span_id"] for s in tools)
    assert all(s["scope"] == tracing.SCOPE for s in tools)

    good, unknown, garbled = tools
    assert good["status"] != "ERROR"
    assert good["attributes"][tracing.TOOL_NAME] == "examine"
    assert json.loads(good["attributes"][tracing.INPUT_VALUE]) == {"item": "coat"}
    assert good["attributes"][tracing.INPUT_MIME] == "application/json"
    assert "brass key" in good["attributes"][tracing.OUTPUT_VALUE]
    assert unknown["status"] == "ERROR" and "Unknown tool" in unknown["status_message"]
    assert garbled["status"] == "ERROR"
    assert garbled["attributes"][tracing.INPUT_VALUE] == "{oops"  # kept as the model wrote it
    assert garbled["attributes"][tracing.INPUT_MIME] == "text/plain"

    # The MCP SDK's own span for the protocol call joins the same trace, under the tool span.
    protocol = [s for s in spans if s["scope"] == tracing.MCP_SCOPE]
    assert protocol and all(s["kind"] == "MCP" for s in protocol)
    assert {s["trace_id"] for s in spans} == {root["trace_id"]}
    assert protocol[0]["parent_span_id"] == good["span_id"]
    assert protocol[0]["name"] == "tools/call examine"


# -- helpers -------------------------------------------------------------------------------------------


def test_tool_names_are_made_safe_for_chat_completions() -> None:
    taken: set[str] = set()
    assert _openai_name("escape.submit", taken) == "escape_submit"
    assert _openai_name("escape_submit", taken) == "escape_submit_2"
    assert _openai_name("escape submit", taken) == "escape_submit_3"
    assert _openai_name("", taken) == "tool"
    assert len(_openai_name("x" * 200, taken)) == 64


def test_dotted_mcp_names_still_reach_the_right_tool() -> None:
    """A room at a live event may name a tool ``clue.get``; the model sees ``clue_get``."""

    class Dotted(LockedOffice):
        def tool_methods(self):
            return [
                ("room.look" if name == "look_around" else name, method)
                for name, method in super().tool_methods()
            ]

    with Room(Dotted(3)) as room:
        assert room.tool_names == ["room_look", "examine", "submit_answer"]
        assert [tool.name for tool in room.mcp_tools][0] == "room.look"
        assert "office" in room.call("room_look")


def test_strip_titles_keeps_properties_called_title() -> None:
    schema = {
        "title": "Args",
        "type": "object",
        "properties": {"title": {"title": "Title", "type": "string"}},
    }
    assert _strip_titles(schema) == {"type": "object", "properties": {"title": {"type": "string"}}}


@pytest.mark.parametrize(
    ("given", "parsed", "problem"),
    [
        (None, {}, False),
        ("", {}, False),
        ({"a": 1}, {"a": 1}, False),
        ('{"a": 1}', {"a": 1}, False),
        ("null", {}, False),
        ("{", {}, True),
        ('"text"', {}, True),
        ([1], {}, True),
    ],
)
def test_parse_arguments(given: object, parsed: dict, problem: bool) -> None:
    arguments, complaint = _parse_arguments(given)
    assert arguments == parsed and bool(complaint) is problem


def test_tidy_validation_leaves_other_text_alone() -> None:
    assert _tidy_validation("room_closed: this run is over.") == "room_closed: this run is over."
    report = (
        "2 validation errors for examineArguments\n"
        "item\n  Field required [type=missing]\n"
        "depth\n  Input should be a valid integer [type=int_type]"
    )
    assert _tidy_validation(report) == (
        "bad arguments: item: Field required; depth: Input should be a valid integer"
    )
