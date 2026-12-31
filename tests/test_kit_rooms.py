"""Room 1 and the rules every practice room shares: the trail of clues, the grader, the one
submission, the clock. These call the room directly; ``test_kit_room_facade.py`` goes through MCP."""

import random
import re

import pytest

from escape_kit.rooms import ROOMS, LockedOffice, ToolError, create_room
from escape_kit.rooms.base import normalize_answer
from escape_kit.rooms.room_1 import CLOCK_TIME, _code_on_card, digits_of, find_item, fresh_code

CLOCK_DIGITS = CLOCK_TIME.replace(":", "")


class FakeClock:
    def __init__(self) -> None:
        self.now = 50.0

    def __call__(self) -> float:
        return self.now


def solve(room: LockedOffice) -> str:
    """Walk the trail and return the code read off the card (never ``room.code``)."""
    room.look_around()
    room.examine("corkboard")
    room.examine("coat")
    card = room.examine("drawer")
    return re.search(r"DOOR CODE[^\d]*(\d{4})", card).group(1)


# -- the secret ------------------------------------------------------------------------------------


def test_codes_are_never_something_a_model_would_guess() -> None:
    for seed in range(3000):
        room = LockedOffice(seed)
        for code in (room.code, room.old_code):
            assert re.fullmatch(r"[1-9]\d{3}", code), code
            assert len(set(code)) == 4, code
            steps = {int(b) - int(a) for a, b in zip(code, code[1:], strict=False)}
            assert len(steps) > 1, f"{code} is a run"
            assert not 1900 <= int(code) <= 2099, f"{code} looks like a year"
            assert code not in ("1234", "4321", "2580", CLOCK_DIGITS)
        assert room.code != room.old_code


def test_the_same_seed_replays_the_same_room() -> None:
    assert LockedOffice(11).code == LockedOffice(11).code
    assert LockedOffice(11).old_code == LockedOffice(11).old_code
    assert len({LockedOffice(seed).code for seed in range(200)}) > 150
    assert LockedOffice().seed != LockedOffice().seed  # no seed: a fresh room every time


def test_fresh_code_respects_exclusions() -> None:
    rng = random.Random(1)
    first = fresh_code(rng)
    assert fresh_code(random.Random(1), {first}) != first


# -- understanding what the model asks for -----------------------------------------------------------


@pytest.mark.parametrize(
    ("text", "item"),
    [
        ("desk", "desk"),
        ("the Desk", "desk"),
        ("corkboard", "corkboard"),
        ("Cork Board", "corkboard"),
        ("the note on the corkboard", "corkboard"),
        ("notice board", "corkboard"),
        ("coat", "coat"),
        ("coat pocket", "coat"),
        ("the left pocket", "coat"),
        ("coat rack", "coat"),
        ("drawer", "drawer"),
        ("top drawer of the desk", "drawer"),
        ("desk drawer", "drawer"),
        ("the locked drawer", "drawer"),
        ("keypad", "door"),
        ("door", "door"),
        ("the keypad on the door", "door"),
        ("wall clock", "clock"),
        ("bookshelf", "bookshelf"),
        ("books", "bookshelf"),
        ("brass key", "key"),
        ("index card", "card"),
        ("window", None),
        ("", None),
        ("everything", None),
    ],
)
def test_find_item_understands_how_models_phrase_things(text: str, item: str | None) -> None:
    assert find_item(text) == item


def test_keypad_is_not_mistaken_for_the_key() -> None:
    assert find_item("keypad") == "door"
    assert find_item("key") == "key"


def test_an_unknown_item_says_what_can_be_examined() -> None:
    reply = LockedOffice(1).examine("the ceiling fan")
    assert "ceiling fan" in reply
    for item in ("door", "desk", "corkboard", "coat", "bookshelf", "clock"):
        assert item in reply


# -- the trail ---------------------------------------------------------------------------------------


def test_the_trail_leads_to_the_code() -> None:
    room = LockedOffice(5)
    assert "corkboard" in room.look_around()
    note = room.examine("corkboard")
    assert room.old_code in note and "no longer works" in note
    assert "drawer" in note and "coat" in note
    assert "locked" in room.examine("drawer") and not room.drawer_open
    assert "brass key" in room.examine("coat") and room.has_key
    assert room.code in room.examine("drawer") and room.drawer_open
    assert room.submit_answer(room.code).startswith("CORRECT")
    assert room.submission is not None and room.submission.correct
    assert all(done for _, done in room.milestones())


def test_the_code_is_only_behind_the_drawer() -> None:
    """Tools carry the data: nothing short of opening the drawer reveals the code."""
    room = LockedOffice(9)
    seen = [room.look_around(), room.briefing()]
    seen += [
        room.examine(item)
        for item in (
            "door",
            "desk",
            "drawer",
            "corkboard",
            "bookshelf",
            "clock",
            "key",
            "card",
            "?",
        )
    ]
    seen.append(room.examine("coat"))
    seen += [room.examine("desk"), room.examine("key"), room.examine("card")]
    assert not any(room.code in text for text in seen)
    assert sum(room.old_code in text for text in seen) == 1  # the decoy is on the note, once
    assert room.code in room.examine("drawer")
    assert room.code in room.examine("card") and room.code in room.examine("drawer")


def test_milestones_follow_the_agent() -> None:
    room = LockedOffice(2)
    assert [done for _, done in room.milestones()] == [False] * 5
    room.look_around()
    room.examine("coat")
    assert dict(room.milestones()) == {
        "looked around": True,
        "read the note on the corkboard": False,
        "found the drawer key in the coat": True,
        "opened the desk drawer": False,
        "submitted the code": False,
    }


def test_the_walkthrough_reads_the_code_from_the_room_not_from_the_secret() -> None:
    room = LockedOffice(3)
    results: list[str] = []
    for move in room.walkthrough():
        arguments = move.arguments(results) if callable(move.arguments) else move.arguments
        assert arguments is not None, move
        results.append(getattr(room, move.tool)(**arguments))
    assert results[-1].startswith("CORRECT")
    assert _code_on_card(["nothing here"]) is None


# -- grading and the single submission -----------------------------------------------------------------


@pytest.mark.parametrize("form", ["{c}", " {c} ", "code {c}", "ANSWER: {c}", "{a}-{b}", "{a} {b}"])
def test_only_the_digits_count(form: str) -> None:
    room = LockedOffice(4)
    answer = form.format(c=room.code, a=room.code[:2], b=room.code[2:])
    assert room.grade(answer), answer


def test_a_wrong_or_padded_answer_is_wrong() -> None:
    room = LockedOffice(4)
    assert not room.grade(room.old_code)
    assert not room.grade(f"{room.code} or {room.old_code}")
    assert not room.grade(room.code[:3])
    assert not room.grade("")


def test_the_first_submission_is_final() -> None:
    room = LockedOffice(6)
    first = room.submit_answer(room.old_code)
    assert first.startswith("WRONG")
    assert room.closed and room.submission is not None and not room.submission.correct
    # The same answer again is a replay: same verdict, nothing changes.
    assert room.submit_answer(f"code {room.old_code}") == first
    # A different answer is refused, even the right one.
    with pytest.raises(ToolError, match="answer_conflict"):
        room.submit_answer(room.code)
    assert not room.submission.correct
    with pytest.raises(ToolError, match="room_closed"):
        room.examine("desk")
    with pytest.raises(ToolError, match="room_closed"):
        room.look_around()


def test_wrong_answers_are_explained_when_the_room_can_tell() -> None:
    room = LockedOffice(8)
    assert "OLD code" in room.explain(room.old_code)
    assert "clock" in room.explain(CLOCK_DIGITS)
    assert "four digits" in room.explain("12")
    assert room.explain("8642") is None


def test_normalize_answer() -> None:
    assert normalize_answer("  ANSWER:  Blue   Door ") == "blue door"
    assert normalize_answer("7305") == "7305"
    assert digits_of("7-3 0.5") == "7305"


# -- the clock -----------------------------------------------------------------------------------------


def test_the_clock_starts_with_the_first_call() -> None:
    clock = FakeClock()
    room = LockedOffice(1, clock=clock)
    assert room.started_at is None and room.time_left == 120 and room.deadline is None
    clock.now += 30  # time before the first call does not count
    room.look_around()
    assert room.started_at == 80.0 and room.deadline == 200.0
    clock.now += 45
    assert room.elapsed_ms == 45_000 and room.time_left == 75
    room.start()  # starting again changes nothing
    assert room.started_at == 80.0


def test_the_deadline_closes_the_room() -> None:
    clock = FakeClock()
    room = LockedOffice(1, clock=clock, time_limit_s=10)
    code = solve(room)
    clock.now += 10
    assert room.timed_out and room.closed and room.time_left == 0
    with pytest.raises(ToolError, match="time_up"):
        room.examine("desk")
    with pytest.raises(ToolError, match="time_up"):
        room.submit_answer(code)
    assert room.submission is None


def test_a_submission_in_time_is_not_timed_out_later() -> None:
    clock = FakeClock()
    room = LockedOffice(1, clock=clock, time_limit_s=10)
    code = solve(room)
    clock.now += 4
    room.submit_answer(code)
    clock.now += 60
    assert not room.timed_out and room.submission.elapsed_ms == 4000
    assert room.submit_answer(code).startswith("CORRECT")  # a replay still answers


def test_time_limit_and_budget_can_be_overridden() -> None:
    room = create_room("room_1", 1, time_limit_s=30)
    assert room.time_limit_s == 30 and room.budget_usd == LockedOffice.info.budget_usd
    assert "30 seconds" in room.briefing()
    assert create_room("room_1", 1, time_limit_s=None).time_limit_s == 120


# -- the record of what happened -------------------------------------------------------------------------


def test_every_call_is_recorded() -> None:
    room = LockedOffice(1)
    seen = []
    room.on_event = seen.append
    room.look_around()
    room.examine(item="coat")
    room.submit_answer("0000")
    with pytest.raises(ToolError):
        room.examine("desk")
    assert [(e.name, e.arguments, e.ok) for e in room.events] == [
        ("look_around", {}, True),
        ("examine", {"item": "coat"}, True),
        ("submit_answer", {"answer": "0000"}, True),
        ("examine", {"item": "desk"}, False),
    ]
    assert seen == room.events
    assert room.events[-1].result.startswith("room_closed")


def test_a_broken_listener_does_not_break_the_room() -> None:
    room = LockedOffice(1)
    room.on_event = lambda event: 1 / 0
    assert "office" in room.look_around()


def test_a_bug_in_the_room_is_reported_not_leaked(monkeypatch: pytest.MonkeyPatch) -> None:
    room = LockedOffice(1)
    monkeypatch.setattr(room, "_examine_desk", lambda: 1 / 0)
    with pytest.raises(ToolError, match="internal_error") as caught:
        room.examine("desk")
    assert "ZeroDivisionError" not in str(caught.value)  # the model gets no stack details
    assert room.internal_errors == ["examine: ZeroDivisionError: division by zero"]
    assert "office" in room.look_around()  # and the room keeps working


# -- the registry ----------------------------------------------------------------------------------------


def test_rooms_are_created_by_id() -> None:
    assert list(ROOMS) == ["room_1"]
    assert isinstance(create_room("room_1"), LockedOffice)
    with pytest.raises(KeyError):
        create_room("room_99")


def test_every_room_declares_its_facts_and_a_walkthrough() -> None:
    for room_id, room_class in ROOMS.items():
        info = room_class.info
        assert info.id == room_id and info.title and info.number >= 1
        assert info.time_limit_s > 0 and info.budget_usd > 0
        room = room_class(1)
        assert room.briefing() and room.walkthrough() and room.milestones()
        names = [name for name, _ in room.tool_methods()]
        assert names[-1] == "submit_answer" and len(names) == len(set(names))
