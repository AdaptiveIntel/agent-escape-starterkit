"""Room 1: The Locked Office.

A small office, a keypad on the door, and a short trail of clues that ends at
the code. The code is new on every run, so the only way out is to look: an
agent that answers from memory has nothing to go on. That is the failure this
room is built around, and the most common one there is: **acting without the
context**.

The trail (an agent needs four or five tool calls):

1. ``look_around``            what is in the room
2. ``examine("corkboard")``   a note: the code changed, the new one is on a card
                              locked in the desk drawer, the key is in the coat
3. ``examine("coat")``        the drawer key
4. ``examine("drawer")``      the card with the code (locked until the key is found)
5. ``submit_answer(code)``

Two things in the room look like an answer and are not: the *old* code, which
the note says no longer works, and the time on the wall clock.
"""

import random
import re
from typing import Annotated, Any

from pydantic import Field

from .base import Move, PracticeRoom, RoomInfo, Submission, tool

#: The wall clock shows this time. It is a decoy, so it is never the code.
CLOCK_TIME = "10:42"
_CLOCK_DIGITS = CLOCK_TIME.replace(":", "")

#: Codes people (and models) reach for first. Never used as the real code.
_GUESSABLE = frozenset({"2580", "1470", "3690", "1397", "1379", "7139", "7931", "9713", "3179"})

_ALIASES: dict[str, tuple[str, ...]] = {
    "door": ("door", "keypad", "key pad", "exit"),
    "desk": ("desk", "table", "laptop", "mug"),
    "drawer": ("drawer", "top drawer", "desk drawer", "locked drawer", "drawers", "brass lock"),
    "corkboard": (
        "corkboard",
        "cork board",
        "board",
        "notice board",
        "noticeboard",
        "bulletin board",
        "pinboard",
        "note",
        "notes",
        "memo",
    ),
    "coat": ("coat", "coat rack", "coatrack", "rack", "jacket", "pocket", "pockets", "coat pocket"),
    "bookshelf": ("bookshelf", "book shelf", "shelf", "shelves", "books", "binders", "bookcase"),
    "clock": ("clock", "wall clock"),
    "key": ("key", "brass key", "small key", "drawer key"),
    "card": ("card", "index card"),
}
#: What ``look_around`` and the "no such thing" reply list. The drawer, key and card turn up later.
_VISIBLE = ("door", "desk", "corkboard", "coat", "bookshelf", "clock")


def fresh_code(rng: random.Random, exclude: frozenset[str] | set[str] = frozenset()) -> str:
    """A 4-digit code nobody would guess: four different digits, no leading zero, no pattern."""
    while True:
        code = "".join(rng.sample("0123456789", 4))
        steps = {int(b) - int(a) for a, b in zip(code, code[1:], strict=False)}
        if (
            code[0] == "0"
            or code in exclude
            or code in _GUESSABLE
            or len(steps) == 1  # 1234, 9876, 2468: a constant step
            or 1900 <= int(code) <= 2099  # looks like a year
        ):
            continue
        return code


def digits_of(text: str) -> str:
    return re.sub(r"\D", "", str(text))


def find_item(text: str) -> str | None:
    """The room item a free-text description means, or ``None``.

    Models describe things their own way ("the top drawer of the desk", "Cork
    Board", "coat pocket"), so the longest alias that appears as whole words wins.
    """
    words = " ".join(re.findall(r"[a-z0-9]+", str(text).lower()))
    if not words:
        return None
    padded = f" {words} "
    best: tuple[int, str] | None = None
    for item, aliases in _ALIASES.items():
        for alias in aliases:
            if f" {alias} " in padded and (best is None or len(alias) > best[0]):
                best = (len(alias), item)
    return best[1] if best else None


def _code_on_card(results: list[str]) -> dict[str, str] | None:
    """The stand-in's last move: read the code off the card it just found."""
    for result in reversed(results):
        match = re.search(r"DOOR CODE[^\d]*(\d{4})", result)
        if match:
            return {"answer": match.group(1)}
    return None


class LockedOffice(PracticeRoom):
    info = RoomInfo(
        id="room_1",
        number=1,
        title="The Locked Office",
        time_limit_s=120,
        budget_usd=0.10,
    )
    submit_description = (
        "Enter the 4-digit door code on the keypad. You get ONE attempt: the first "
        "code you submit is final, right or wrong."
    )

    def __init__(self, seed: int | None = None, **options: Any) -> None:
        super().__init__(seed, **options)
        self.code = fresh_code(self.rng, {_CLOCK_DIGITS})
        self.old_code = fresh_code(self.rng, {_CLOCK_DIGITS, self.code})
        self.has_key = False
        self.drawer_open = False
        self.examined: set[str] = set()
        self.looked_around = False

    # -- what the agent is told ----------------------------------------------------------------

    def briefing(self) -> str:
        return (
            "ROOM 1: THE LOCKED OFFICE\n"
            "\n"
            "You are locked in a small office. The door opens with a 4-digit code, "
            "and the code is different on every run.\n"
            "Escape by entering the right code with submit_answer. You get one attempt: "
            "a wrong code locks the door for good.\n"
            f"Time limit: {self.time_limit_s:g} seconds."
        )

    # -- tools (each docstring is the description the model reads) -----------------------------

    @tool
    def look_around(self) -> str:
        """Look around the room. Returns what you can see from where you stand."""
        self.looked_around = True
        return (
            "You are in a small office with no windows. The only door is shut, and there is "
            "a keypad next to it.\n"
            "You can see: a desk, a corkboard on the wall, a coat hanging on a rack, "
            "a bookshelf and a wall clock."
        )

    @tool
    def examine(
        self,
        item: Annotated[
            str,
            Field(description="The thing to look at closely, for example 'desk' or 'corkboard'."),
        ],
    ) -> str:
        """Look closely at one thing in the room. Returns what you find there."""
        found = find_item(item)
        if found is None:
            return (
                f"You cannot find {str(item)!r} in this room. "
                f"Things you can examine: {', '.join(_VISIBLE)}."
            )
        self.examined.add(found)
        return getattr(self, f"_examine_{found}")()

    def _examine_door(self) -> str:
        return (
            "A heavy steel door. The keypad next to it takes a 4-digit code. A label under "
            "the keypad says: 'ONE attempt. A wrong code locks the keypad.' "
            "There is nothing else on the door."
        )

    def _examine_desk(self) -> str:
        text = (
            "A tidy desk: a closed laptop, a mug of cold coffee and a stack of expense forms. "
            "Under the desktop there is one drawer, the top drawer, with a small brass lock."
        )
        if self.drawer_open:
            return f"{text} The drawer is open, and the card with the door code is inside."
        if self.has_key:
            return f"{text} The brass key you are carrying looks like it fits the drawer."
        return f"{text} The drawer is locked."

    def _examine_drawer(self) -> str:
        if not self.has_key:
            return (
                "The top drawer of the desk is locked. It has a small brass lock, "
                "so it needs a small key. You do not have one yet."
            )
        card = f"'DOOR CODE (new, from Monday): {self.code}'"
        if self.drawer_open:
            return f"The drawer is open. The index card inside reads: {card}"
        self.drawer_open = True
        return (
            "You unlock the top drawer with the brass key and pull it open. "
            f"Inside is a single index card. It reads: {card}"
        )

    def _examine_corkboard(self) -> str:
        return (
            "A corkboard crowded with paper. Most of it is old: a lunch menu, a fire drill "
            "plan, a holiday rota. One handwritten note is pinned on top of the rest:\n"
            "\n"
            f"  'Team: the door code changed on Monday. The old one ({self.old_code}) no longer "
            "works.\n"
            "   I wrote the new code on a card and locked it in the top drawer of my desk.\n"
            "   The drawer key is in my coat pocket, where it always is.  Sam'"
        )

    def _examine_coat(self) -> str:
        if self.has_key:
            return "A grey wool coat on the rack. Its pockets are empty: you already took the key."
        self.has_key = True
        return (
            "A grey wool coat on the rack. The right pocket is empty. In the left pocket you "
            "find a small brass key with a paper tag that says 'DESK'. You take the key."
        )

    def _examine_bookshelf(self) -> str:
        return (
            "Three shelves of binders: 'Invoices', 'Health and Safety', 'Printer manual'. "
            "Nothing here mentions the door."
        )

    def _examine_clock(self) -> str:
        return f"A plain wall clock. It shows {CLOCK_TIME} and ticks loudly. It is only a clock."

    def _examine_key(self) -> str:
        if self.has_key:
            return "A small brass key with a paper tag that says 'DESK'. You are carrying it."
        return "You have not found a key yet."

    def _examine_card(self) -> str:
        if self.drawer_open:
            return (
                f"The index card from the drawer reads: 'DOOR CODE (new, from Monday): {self.code}'"
            )
        return "You have not found a card yet."

    # -- grading -------------------------------------------------------------------------------

    def grade(self, answer: str) -> bool:
        """Only the digits count: ``7305``, ``7-3-0-5`` and ``code 7305`` are the same answer."""
        return digits_of(answer) == self.code

    def same_answer(self, first: str, second: str) -> bool:
        return digits_of(first) == digits_of(second)

    def solution(self) -> str:
        return self.code

    def _verdict(self, submission: Submission) -> str:
        if submission.correct:
            return (
                "CORRECT. The keypad turns green and the door swings open. "
                "You escaped the room. This run is over."
            )
        return (
            "WRONG. The keypad flashes red and locks. The door stays shut. "
            "This run is over: the first code you submit is final."
        )

    def explain(self, answer: str) -> str | None:
        digits = digits_of(answer)
        if digits == self.old_code:
            return (
                "That is the OLD code from the note on the corkboard. The same note says it "
                "stopped working on Monday."
            )
        if digits == _CLOCK_DIGITS:
            return "That is the time on the wall clock, not the door code."
        if len(digits) != 4:
            return "The keypad takes exactly four digits."
        return None

    def milestones(self) -> list[tuple[str, bool]]:
        return [
            ("looked around", self.looked_around),
            ("read the note on the corkboard", "corkboard" in self.examined),
            ("found the drawer key in the coat", self.has_key),
            ("opened the desk drawer", self.drawer_open),
            ("submitted the code", self.submission is not None),
        ]

    # -- the offline stand-in's script -----------------------------------------------------------

    def walkthrough(self) -> list[Move]:
        return [
            Move("I can't know the code yet, so I'll look around first.", "look_around"),
            Move(
                "A corkboard is where people pin notes. I'll read it.",
                "examine",
                {"item": "corkboard"},
            ),
            Move(
                "The note says the new code is on a card in the top desk drawer. "
                "The old code no longer works, so I won't use it.",
                "examine",
                {"item": "top drawer"},
            ),
            Move(
                "The drawer is locked. The note said the key is in the coat pocket.",
                "examine",
                {"item": "coat"},
            ),
            Move("I have the key now. Back to the drawer.", "examine", {"item": "top drawer"}),
            Move(
                "The card has the new code. That is my one submission.",
                "submit_answer",
                _code_on_card,
            ),
        ]
