"""Agent Escape starter kit: a practice room, a small model client, and traces.

The three names an agent needs::

    from escape_kit import play

    def escape(room, model):
        reply = model.chat(messages, tools=room.tools)   # ask the model
        result = room.call(call.name, call.arguments)    # run the tool it asked for
        ...

    play(escape)   # run it in the practice room and print what happened

* ``room``  is a :class:`Room`: ``briefing``, ``tools``, ``call()``, ``done``, ``time_left``.
* ``model`` is a :class:`Model`: ``chat()`` returns a :class:`Reply` with ``text``,
  ``tool_calls`` and ``message``.
* :func:`run` is :func:`play` without the exit, for tests and notebooks.

Nothing here needs a server: the room runs in this process, as a real MCP
server, and the model is called with your own key.
"""

__version__ = "0.1.0"

from .model import ChatModel, Model, ModelError, Reply, ToolCall, Usage  # noqa: E402
from .offline import OfflineModel  # noqa: E402
from .room import Room  # noqa: E402
from .runner import AgentLoadError, RunResult, load_agent, play, run  # noqa: E402

__all__ = [
    "AgentLoadError",
    "ChatModel",
    "Model",
    "ModelError",
    "OfflineModel",
    "Reply",
    "Room",
    "RunResult",
    "ToolCall",
    "Usage",
    "__version__",
    "load_agent",
    "play",
    "run",
]
