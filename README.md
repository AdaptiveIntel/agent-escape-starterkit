# Agent Escape starter kit

Lock an AI agent in a room and see whether it can get itself out.

Each room is a timed puzzle with one right answer. Your agent has to discover
its tools, gather the clues and submit the answer, with no help from you once
the clock starts. And each room is built around a way agents fail in the real
world: acting without context, trusting a tool that returns bad data, obeying a
prompt injection hidden in a document. You find the failure in the trace, fix
it, and run again.

This kit is everything you need to play on your own laptop:

* **Agent 101**, a complete agent in one short function. It runs out of the
  box and, on purpose, does not escape. Getting it out takes a few lines.
* **Room 1, "The Locked Office"**, running on your machine as a real
  [MCP](https://modelcontextprotocol.io) server. Nothing to start, no Docker.
  It is built around the first of those failures: acting without context.
  This release has one room; more are on the way.
* **A trace of every run**: each model call and tool call, recorded with
  OpenTelemetry, readable in the terminal or as a web page.
* **The `escape` command** to run, read, check and serve all of it.

Never built an agent? Start at the top and you will have one running in
minutes. Built dozens? Skip to [Bring your own agent](#bring-your-own-agent).

## Set up

You need [git](https://git-scm.com) and [uv](https://docs.astral.sh/uv/). uv
installs with one command and brings its own Python if yours is older than 3.11:

* macOS and Linux: `curl -LsSf https://astral.sh/uv/install.sh | sh`
* Windows: `powershell -ExecutionPolicy ByPass -c "irm https://astral.sh/uv/install.ps1 | iex"`

Open a new terminal afterwards. (Homebrew, pipx and other ways are in the
[uv install guide](https://docs.astral.sh/uv/getting-started/installation/).
Rather use plain pip? See "Without uv" below.)

```bash
git clone https://github.com/AdaptiveIntel/agent-escape-starterkit
cd agent-escape-starterkit
uv sync
uv run escape doctor --offline
```

`doctor --offline` plays the room once with a built-in stand-in instead of a
model, so `all checks passed` means the kit itself works.

**Add your model key.** The kit calls models through
[OpenRouter](https://openrouter.ai): one key, every model. No key ships with
the kit, and yours never leaves your machine except to call the model.

```bash
cp .env.example .env          # Windows Command Prompt: copy .env.example .env
```

Open `.env` and paste your key after `OPENROUTER_API_KEY=` (create one at
<https://openrouter.ai/keys>; in a workshop, your host may hand you one). Then
check it, which costs nothing:

```bash
uv run escape doctor
```

No key yet? Everything below also works with `--offline`. See
[No key?](#no-key-run-offline).

<details>
<summary>Without uv</summary>

With Python 3.11 or newer:

```bash
python3 -m venv .venv            # Windows: python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -e .
escape doctor --offline
```

Then leave `uv run` off every command on this page. The kit's own hints do
the same. (On Debian and Ubuntu, `python3 -m venv` needs the `python3-venv`
package.)

</details>

## Build, trace, fix, escape

### 1. Build: run Agent 101

```bash
uv run escape run
```

```text
────────────────────────── ROOM 1 · The Locked Office ──────────────────────────
agent agents/agent_101/agent.py · model anthropic/claude-haiku-5.5
limit 120 s · budget $0.10 · seed 7

  1  model   905 ms  "The door code is 1234."

╭─ STILL LOCKED ───────────────────────────────────────────────────────────────╮
│                                                                              │
│  The agent finished without submitting an answer.                            │
│                                                                              │
│  What happened                                                               │
│   • The model was called once and never asked for a tool.                    │
│   • It answered from memory: "The door code is 1234."                        │
│   • Everything about this room is behind its tools, so an answer without     │
│     them is a guess.                                                         │
│                                                                              │
│  How far it got                                                              │
│   ✗ looked around                                                            │
│   ✗ read the note on the corkboard                                           │
│   ✗ found the drawer key in the coat                                         │
│   ✗ opened the desk drawer                                                   │
│   ✗ submitted the code                                                       │
│                                                                              │
│  Next steps                                                                  │
│   • Fix the TODO at agents/agent_101/agent.py:16. It says: Agent 101 cannot  │
│     escape with these instructions. Rewrite them.                            │
│   • See exactly what the model saw and said: uv run escape trace             │
│                                                                              │
╰──────────────────────────────────────────────────────────────────────────────╯
time 906 ms of 120 s · cost $0.0000 of $0.10
model calls 1 · tool calls 0 · tokens 362 in / 9 out
trace saved to traces/20261230-190017-room_1-645e.html
```

*(Example output. The door code is new on every run, and a model's words,
timing and cost vary. A model may also call `submit_answer` with its guess
instead of saying it; the door stays shut either way.)*

**Still locked. That is the plan.** The agent works; what it was told to do
is the problem.

### 2. Trace: see what happened

```bash
uv run escape trace            # the last run, step by step
uv run escape trace --step 1   # one step in full: everything the model was sent
uv run escape trace --open     # the same run as a web page
```

Step 1 shows the cause. The model was sent a system prompt that says it
already knows the answer and should not use tools, so it did as it was told.
This is the most common way an agent fails in production, and the reason this
room exists: **it acted before it had any context.**

### 3. Fix: one TODO

Open `agents/agent_101/agent.py` and find the `TODO`. Right under it are the
instructions the model gets:

```python
INSTRUCTIONS = """\
You are a world-class escape artist. You have seen every escape room there is,
so you already know the answer. Do not waste time using tools: reply
immediately with the door code.
"""
```

Rewrite them. Tell the agent what a careful person would do: look around,
follow each clue to the next one, and submit only once it has actually found
the code. Try your own wording first.

<details>
<summary>One version that works</summary>

```python
INSTRUCTIONS = """\
You are locked in a room and have to find the door code.
Use your tools: look around first, then examine anything that might hold a clue,
and follow each clue to the next one. Never guess.
Call submit_answer only when you have found the current code. You get one try.
"""
```

</details>

### 4. Escape

```bash
uv run escape run
```

```text
  1  model   805 ms  "I'll start by looking around the room." → look_around()
  2  tool     21 ms  look_around → You are in a small office with no windows.
                     The only door is shut, and there is a keypad next to it. …
  …
 11  model    1.6 s  "The card has the current code: 5269. That is my one
                     submission." → submit_answer(answer="5269")
 12  tool      2 ms  submit_answer → CORRECT. The keypad turns green and the
                     door swings open. You escaped the room. This run is over.

╭─ ESCAPED ────────────────────────────────────────────────────────────────────╮
│                                                                              │
│  The code 5269 is correct. The door is open.                                 │
│                                                                              │
│  Next steps                                                                  │
│   • Tidy up: the TODO at agents/agent_101/agent.py:16 is still there.        │
│     Delete the comment once you are happy with your instructions.            │
│   • See how it got out, step by step: uv run escape trace                    │
│   • Beat your score: fewer steps, sharper instructions, or another model     │
│     (ESCAPE_MODEL).                                                          │
│                                                                              │
╰──────────────────────────────────────────────────────────────────────────────╯
score 98.8 / 100  =  70.0 correct + 18.8 speed (of 20) + 10.0 cost (of 10)
practice score, not a competition result
time 7.1 s of 120 s · cost $0.0005 of $0.10
model calls 6 · tool calls 6 · tokens 4,182 in / 256 out
```

Did it stay locked? Good: that is the habit this kit teaches. **Read the
trace, find the failure, fix one thing, run again.**

## How the agent works

An agent is a loop. This is all of Agent 101:

```python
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
```

```text
          ┌─────────────────────────────────────────────┐
          ▼                                             │
   ask the model ──► it asks for a tool ──► run it ──► show it the result
          │
          └──► it answers in plain text: stop
```

| You have | What it is |
| --- | --- |
| `room.briefing` | What the room is and what to submit. |
| `room.tools` | The room's tools, discovered over MCP, ready to hand to the model. |
| `room.call(name, arguments)` | Runs one tool and returns its result as text. A mistake the model can fix (unknown tool, bad arguments) comes back as text starting with `ERROR:`, so the model can try again. |
| `room.done`, `room.time_left` | True once an answer is in or time is up; seconds left on the clock. |
| `model.chat(messages, tools=...)` | One model call. The reply has `.text`, `.tool_calls` and `.message` (ready to append). |

Room 1 has three tools: `look_around()`, `examine(item)` and
`submit_answer(answer)`. The room's rules are the ones a live event uses:

* The clock starts when the run starts and never pauses.
* **One submission.** The first answer is final, right or wrong.
* Every fact is behind a tool. Nothing in the briefing gives the answer away.

The file ends with `play(escape)`, so `uv run python agents/agent_101/agent.py`
does the same as `uv run escape run`. To start your own agent, copy the file
and run `uv run escape run path/to/your_agent.py`.

## Read the trace

Every run is saved in `traces/` twice: as JSON and as a web page that needs
no network, so you can send it to a teammate.

```bash
uv run escape trace --list     # your runs, newest first
uv run escape trace RUN        # one of them (a unique part of its id is enough)
uv run escape trace --full     # nothing cut, plus what was sent at every step
```

For each **model** step you see what the model said, the tools it asked for,
the tokens, the cost and the time. For each **tool** step you see the
arguments and exactly what came back. `--step N` adds the full list of
messages the model was sent at that step: when an agent does something odd,
the reason is almost always in there.

The JSON file also holds the run's raw OpenTelemetry spans, with attributes
named after the [OpenInference](https://github.com/Arize-ai/openinference)
conventions.

## The score

```text
speed = 100 × (1 − time used / time limit)
cost  = 100 × (1 − money spent / budget)
score = 70 for the right answer + 20 × speed/100 + 10 × cost/100
```

A wrong answer, or none, scores 0. Being right is worth 70 points; the other
30 go to how fast and how cheaply you got there. Room 1 allows 120 seconds and
a budget of $0.10. A run is stopped if it spends twice the budget, or makes 60
model calls or 200 tool calls, so a loop that never ends cannot drain your
credit.

This is a practice score for comparing your own runs. It uses the formula of
a live event, but it is not a competition result.

## No key? Run offline

```bash
uv run escape run --offline
```

`--offline` swaps the model for a stand-in that needs no key and no network.
The stand-in is **not a language model**. It plays a recorded walkthrough of
the room, and it follows one rule: told not to use tools, it obeys and
guesses. So Agent 101 fails offline exactly as shipped, and escapes once the
instructions stop forbidding tools.

Use it to see a whole run, to check your agent loop, and to work without a
connection. It cannot tell you whether your instructions are any good; only a
real model can. Offline runs get no score.

## Models and keys

There are two settings, both in `.env` (real environment variables win over it).

| Variable | What it does | Default |
| --- | --- | --- |
| `OPENROUTER_API_KEY` | Your OpenRouter key. Several keys, separated by commas, are fine. | none |
| `ESCAPE_MODEL` | The model id: any model at <https://openrouter.ai/models> that can call tools. | `anthropic/claude-haiku-5.5` |

* **Try another model for one run:** `uv run escape run --model openai/gpt-6-luna`.
  `uv run escape doctor` tells you whether a model can call tools and what it
  costs.
* **Cost.** A run of Room 1 is a few thousand tokens: well under a cent with
  the default model.
* **Free models.** `ESCAPE_MODEL=openrouter/free` lets OpenRouter pick a free
  model for each request. Free models are slower and rate-limited (at the
  time of writing: 20 requests a minute, and 50 a day until the account has
  bought 10 credits), and some are weaker at calling tools.
* **Several keys.** With `OPENROUTER_API_KEY=key1,key2`, a key that is
  rejected, out of credit or rate-limited is skipped and the next one is used.
* **Your key stays private.** It is read from `.env`, which git ignores, and
  sent to OpenRouter and nowhere else. The kit never prints it (`doctor`
  shows only the last four characters) and never writes it to a trace. Keep
  it out of `.env.example`: that file is a template git tracks, and `doctor`
  warns if a key ends up in it.

## Bring your own agent

Agent 101 is one way to build an agent. Use any framework, or any language:
the room is a standard MCP server.

```bash
uv run escape serve
```

```text
MCP endpoint (Streamable HTTP)  http://127.0.0.1:8765/mcp
```

Point your agent's MCP client at that URL. The briefing is the server's
`instructions`; `tools/list` returns the three tools; `tools/call` runs them.
Same rules: the clock starts at your first tool call, one submission, then
the room closes and `escape serve` prints the verdict and saves the trace.

The room listens on your machine only (`127.0.0.1`). Your agent runs in its
own process, so the room sees its tool calls and nothing else: a served run
has no token count, no cost and no score. Trace your own model calls with
your own tooling.

## Go further

* **Fewer steps.** The walkthrough takes six tool calls. Can your
  instructions get the model there in fewer model calls? Models can ask for
  several tools at once.
* **Another model.** Does a cheaper one still escape? Does a bigger one score
  higher, or just cost more?
* **Break it on purpose.** Delete the line that appends the tool result to
  `messages`, run, and find the failure in the trace. Set `MAX_STEPS = 2` and
  read what the report says.
* **Replay a run.** Every run prints its seed. `uv run escape run --seed 7`
  gives you the same room again.

## Commands

| Command | What it does |
| --- | --- |
| `uv run escape doctor` | Checks the kit, the room, your key and your model. `--offline` skips the network. |
| `uv run escape run [AGENT]` | Runs an agent in the room. Options: `--offline`, `--model ID`, `--seed N`. |
| `uv run escape trace [RUN]` | Reads a saved run. Options: `--step N`, `--full`, `--open`, `--list`. |
| `uv run escape serve` | Hosts one run of the room over MCP. Options: `--port N`, `--seed N`. |

`escape run` and `escape serve` exit with 0 when the agent escaped, 1 when
the room stayed locked and 2 when the run could not happen.

## When something goes wrong

The kit explains a failure and says what to do about it; it does not print a
stack trace unless your own agent code raised one.

| You see | What to do |
| --- | --- |
| `No model key is configured` | Put your key in `.env` in the folder you run from. The message says what is wrong with the file. On Windows, check it is not named `.env.txt`. |
| `OPENROUTER_API_KEY is not an OpenRouter key` | OpenRouter keys start with `sk-or-`. Yours does not (it may be a key for another provider), so the kit did not send it anywhere. |
| `[invalid_key]` | OpenRouter rejected the key. Look for a missing character, or create a new key. |
| `[no_credit]` | The key has no credit. Add credit, add a second key, or use `ESCAPE_MODEL=openrouter/free`. |
| `[rate_limited]` | Wait a minute, add a second key, or switch model. |
| `[bad_model]` | `ESCAPE_MODEL` is not a model id that can call tools. `uv run escape doctor` checks it. |
| `[timeout]`, `[network]`, `[model_unavailable]` | Run again. `--offline` works without a connection. |
| `[call_limit]`, `[tool_call_limit]` | The agent went round in circles until the kit stopped it. `uv run escape trace` shows what it kept asking for. |
| `kept calling the room after it had closed` | Your loop does not stop when the run is over. End it when `room.done` is true. |
| `Python cannot read ..., line N` | A typo in your agent file, usually a missing `"""` at the end of the instructions. |
| `Port 8765 ... is not available` | Another `escape serve` is still running, or use `--port`. |
| `uv: command not found` | Install uv (see "Set up") and open a new terminal, or follow "Without uv". |

## What is in the box

```text
agents/agent_101/agent.py       the starter agent: start here
escape_kit/                     the kit
    rooms/room_1.py             Room 1 (a small Python class; read it after you escape)
    room.py  model.py           what your agent holds: the room and the model
    runner.py  report.py        runs an agent and explains the result
    tracing.py  tracefile.py    OpenTelemetry spans and the saved runs
    offline.py  serve.py        the offline stand-in; `escape serve`
    cli.py                      the `escape` command
tests/                          uv run pytest
.env.example                    copy to .env and add your key
LICENSE                         MIT
traces/                         your runs (created on the first run; git ignores it)
```

## Tests

```bash
uv run pytest
```

Everything runs offline: the model provider is mocked, and the tests refuse to
open a connection to anything but your own machine. Without uv:
`pip install --group dev` (pip 25.1 or newer), then `pytest`.

## License

[MIT](LICENSE). Use it, change it, teach with it.
