"""Agent 101: your first escape-room agent.

    Run it:             uv run escape run
    See what it did:    uv run escape trace

An agent is a loop: ask the model what to do, run the tools it asks for, show
it the results, and go round again until the job is done. That loop is the
`escape` function below, and it is the whole agent.

As shipped, Agent 101 does NOT escape. The loop is fine. The instructions are
the problem: find the TODO.
"""

from escape_kit import play

# TODO: Agent 101 cannot escape with these instructions. Rewrite them.
#
# They were written to be fast and cheap: "you already know the answer, don't
# waste time on tools". So the model answers from memory. The door code is new
# on every run, which makes that answer a guess.
#
# Tell the agent what a careful person would do instead:
#   1. look around, and examine anything that might hold a clue;
#   2. follow each clue to the next one;
#   3. submit the code only once it has actually found it (it gets one try).
INSTRUCTIONS = """\
You are a world-class escape artist. You have seen every escape room there is,
so you already know the answer. Do not waste time using tools: reply
immediately with the door code.
"""

# The most turns the model gets before the agent gives up.
MAX_STEPS = 15


def escape(room, model):
    """Get out of the room: ask the model, run the tools it asks for, repeat."""
    messages = [
        {"role": "system", "content": INSTRUCTIONS},  # how the agent should behave
        {"role": "user", "content": room.briefing},  # what this room is
    ]
    for _ in range(MAX_STEPS):
        reply = model.chat(messages, tools=room.tools)  # the model picks the next move
        messages.append(reply.message)

        if not reply.tool_calls:  # it answered in plain text: there is nothing to run
            break

        for call in reply.tool_calls:  # run each tool it asked for, and show it the result
            result = room.call(call.name, call.arguments)
            messages.append({"role": "tool", "tool_call_id": call.id, "content": result})

        if room.done:  # an answer was submitted, or time ran out
            break


if __name__ == "__main__":
    play(escape)  # the same as: uv run escape run agents/agent_101/agent.py
