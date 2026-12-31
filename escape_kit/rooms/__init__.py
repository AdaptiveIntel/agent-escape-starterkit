"""The practice rooms that ship with the kit.

``ROOMS`` maps a room id to its class. To add a room, write a
:class:`~escape_kit.rooms.base.PracticeRoom` subclass (``room_1.py`` is the
model to copy) and register it here.
"""

from typing import Any

from .base import Move, PracticeRoom, RoomInfo, Submission, ToolError, ToolEvent, tool
from .room_1 import LockedOffice

ROOMS: dict[str, type[PracticeRoom]] = {LockedOffice.info.id: LockedOffice}

__all__ = [
    "ROOMS",
    "LockedOffice",
    "Move",
    "PracticeRoom",
    "RoomInfo",
    "Submission",
    "ToolError",
    "ToolEvent",
    "create_room",
    "tool",
]


def create_room(name: str, seed: int | None = None, **options: Any) -> PracticeRoom:
    """A fresh run of the room called ``name``. Raises ``KeyError`` for an unknown room."""
    return ROOMS[name](seed, **options)
