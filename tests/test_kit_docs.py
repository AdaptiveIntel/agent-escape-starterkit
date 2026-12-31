"""The kit's documents stay true to the code.

``README.md`` is what a workshop attendee follows line by line and ``.env.example`` is what
they copy. Every command, code block, default and file name in them is checked against the
real thing here, so a change in the kit that the documents do not follow fails a test.
"""

import re
import tomllib
from pathlib import Path

import pytest
import respx
import typer
from conftest import (
    AGENT_101,
    FAKE_KEY,
    FIXED_INSTRUCTIONS,
    KIT,
    OPENROUTER,
    Output,
    careful_model,
    with_instructions,
)
from typer.testing import CliRunner

import escape_kit
from escape_kit import Model, config, load_agent, report, run, scoring
from escape_kit.cli import app
from escape_kit.rooms import ROOMS

ENV_EXAMPLE = (KIT / ".env.example").read_text(encoding="utf-8")
README = (KIT / "README.md").read_text(encoding="utf-8")
GITIGNORE = (KIT / ".gitignore").read_text(encoding="utf-8")
PYPROJECT = tomllib.loads((KIT / "pyproject.toml").read_text(encoding="utf-8"))
AGENT_SOURCE = AGENT_101.read_text(encoding="utf-8")

COMMANDS = ["doctor", "run", "trace", "serve"]
#: Everything a user can set. The README table and .env.example name these and nothing else.
SETTINGS = {"OPENROUTER_API_KEY", "ESCAPE_MODEL"}
runner = CliRunner()


def active_assignments(text: str) -> dict[str, str]:
    """``NAME → value`` for every line that is not commented out."""
    return dict(re.findall(r"^(?:export\s+)?([A-Z_][A-Z0-9_]*)=(.*)$", text, flags=re.MULTILINE))


def options_in_help(*command: str) -> set[str]:
    """Every ``--option`` a command accepts, read from the command itself."""
    target = typer.main.get_command(app)
    for name in command:
        target = target.commands[name]
    return {opt for param in target.params for opt in param.opts if opt.startswith("--")}


def code_blocks(text: str, language: str) -> list[str]:
    return re.findall(rf"```{language}\n(.*?)```", text, flags=re.DOTALL)


def section(text: str, heading: str) -> str:
    return text.split(f"\n{heading}\n", 1)[1].split("\n## ", 1)[0]


# -- .env.example ------------------------------------------------------------------------------------


def test_env_example_asks_for_one_thing_and_it_is_empty() -> None:
    """Requirement: no key ships with the kit, and adding yours is one line."""
    assert active_assignments(ENV_EXAMPLE) == {"OPENROUTER_API_KEY": ""}
    assert "https://openrouter.ai/keys" in ENV_EXAMPLE and "commas" in ENV_EXAMPLE
    assert "cp .env.example .env" in ENV_EXAMPLE


def test_copying_env_example_switches_nothing_on(tmp_path: Path) -> None:
    """A fresh ``cp .env.example .env`` must leave the kit exactly as it was: no key and the
    default model."""
    (tmp_path / ".env").write_text(ENV_EXAMPLE, encoding="utf-8")
    config.load_env()
    model = Model()
    assert model.key_count == 0 and model.name == config.DEFAULT_MODEL
    assert not config.flag("ESCAPE_OFFLINE")


def test_env_example_names_the_two_settings_and_nothing_else() -> None:
    named = set(re.findall(r"^(?:# )?([A-Z][A-Z0-9_]*)=", ENV_EXAMPLE, flags=re.MULTILINE))
    assert named == SETTINGS
    assert f"# ESCAPE_MODEL={config.DEFAULT_MODEL}" in ENV_EXAMPLE


# -- README: the workshop path -------------------------------------------------------------------------


def test_readme_shows_the_instructions_exactly_as_shipped() -> None:
    shipped = re.search(r'INSTRUCTIONS = """\\\n.*?"""\n', AGENT_SOURCE, flags=re.DOTALL).group(0)
    assert shipped in code_blocks(README, "python"), "README step 3 must quote agent.py"


def test_readme_fix_is_the_one_the_tests_prove() -> None:
    fixed = 'INSTRUCTIONS = """\\\n' + FIXED_INSTRUCTIONS + '"""\n'
    assert fixed in code_blocks(README, "python")
    details = README.split("<summary>One version that works</summary>", 1)[1].split("</details>")[0]
    assert fixed in details  # hidden until asked for, so people try their own wording first


def test_readme_agent_loop_is_the_real_one() -> None:
    function = AGENT_SOURCE[AGENT_SOURCE.index("def escape(room, model):") :]
    function = function.split('\n\nif __name__ == "__main__":')[0].rstrip() + "\n"
    assert function in code_blocks(README, "python"), "README 'How the agent works' is out of date"


def test_readme_first_run_panel_is_what_the_kit_prints(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The STILL LOCKED panel in the README, line for line, from a real run at 80 columns.

    Only the line that quotes the model differs: the README shows a model's words, this run
    uses the offline stand-in.
    """
    agent = tmp_path / "agents" / "agent_101" / "agent.py"
    agent.parent.mkdir(parents=True)
    agent.write_text(AGENT_SOURCE, encoding="utf-8")
    monkeypatch.chdir(tmp_path)
    out = Output(width=80)
    run(load_agent(agent), offline=True, agent_path=agent, console=out.console, save=False)

    def panel(text: str) -> list[str]:
        """The panel's lines, without the bullet that quotes the model (and its wrapped part)."""
        lines = text.splitlines()
        start = next(i for i, line in enumerate(lines) if line.startswith("╭─ STILL LOCKED"))
        end = next(i for i, line in enumerate(lines) if i > start and line.startswith("╰"))
        kept, in_quote = [], False
        for line in lines[start : end + 1]:
            body = line.strip("│").rstrip()
            if body.lstrip().startswith("• "):
                in_quote = "answered from memory" in body
            elif not body.startswith("     "):  # not the wrapped part of a bullet
                in_quote = False
            if not in_quote:
                kept.append(line)
        return kept

    sample = next(block for block in code_blocks(README, "text") if "STILL LOCKED" in block)
    assert panel(sample) == panel(out.text)
    assert "It answered from memory:" in sample and "It answered from memory:" in out.text


@respx.mock
def test_readme_escape_panel_is_what_the_kit_prints(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The ESCAPED panel in the README is the one the fixed agent gets, with a (mocked) model,
    for the README's seed. The steps printed above it name the same code."""
    seed = int(re.search(r"limit 120 s · budget \$0\.10 · seed (\d+)", README).group(1))
    agent = tmp_path / "agents" / "agent_101" / "agent.py"
    agent.parent.mkdir(parents=True)
    agent.write_text(with_instructions(AGENT_SOURCE, FIXED_INSTRUCTIONS), encoding="utf-8")
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("OPENROUTER_API_KEY", FAKE_KEY)
    respx.post(f"{OPENROUTER}/chat/completions").mock(side_effect=careful_model)
    out = Output(width=80)
    result = run(load_agent(agent), seed=seed, agent_path=agent, console=out.console, save=False)
    assert result.escaped and result.score is not None

    def panel(text: str) -> list[str]:
        lines = text.splitlines()
        start = next(i for i, line in enumerate(lines) if line.startswith("╭─ ESCAPED"))
        end = next(i for i, line in enumerate(lines) if i > start and line.startswith("╰"))
        return lines[start : end + 1]

    sample = next(block for block in code_blocks(README, "text") if "╭─ ESCAPED" in block)
    assert panel(sample) == panel(out.text)
    code = re.search(r"The code (\d{4}) is correct", sample).group(1)
    assert f'submit_answer(answer="{code}")' in sample  # the steps above the panel agree
    assert "practice score, not a competition result" in out.text


def test_readme_score_sample_is_what_the_kit_would_print() -> None:
    """The sample score line is the kit's own arithmetic for the sample's time and cost."""
    sample = next(block for block in code_blocks(README, "text") if "╭─ ESCAPED" in block)
    time_s, limit_s, cost, budget = re.search(
        r"^time ([\d.]+) s of (\d+) s · cost \$([\d.]+) of \$([\d.]+)$", sample, flags=re.MULTILINE
    ).groups()
    score = scoring.compute_score(
        correct=True,
        elapsed_ms=float(time_s) * 1000,
        time_limit_s=float(limit_s),
        cost_usd=float(cost),
        budget_usd=float(budget),
    )
    printed = report.score_line({"score": score.as_dict()}).plain
    assert printed in sample
    assert printed.endswith("practice score, not a competition result")

    formula = code_blocks(section(README, "## The score"), "text")[0]
    points = [round(100 * w) for w in (scoring.W_BASE, scoring.W_SPEED, scoring.W_COST)]
    assert f"score = {points[0]} for the right answer + {points[1]} × speed/100" in formula
    assert f"+ {points[2]} × cost/100" in formula
    assert f"worth {points[0]} points; the other\n{100 - points[0]} go to" in README


def test_readme_names_the_todo_where_it_really_is() -> None:
    line = 1 + AGENT_SOURCE.splitlines().index(
        "# TODO: Agent 101 cannot escape with these instructions. Rewrite them."
    )
    assert f"Fix the TODO at agents/agent_101/agent.py:{line}." in README


def test_readme_commands_and_options_exist() -> None:
    """Every ``uv run escape ...`` in the documents names a real command with real options."""
    help_text: dict[str, str] = {}

    def options_of(*command: str) -> str:
        key = " ".join(command)
        if key not in help_text:
            result = runner.invoke(app, [*command, "--help"], env={"COLUMNS": "200"})
            assert result.exit_code == 0, f"`escape {key}` is not a command"
            help_text[key] = result.output
        return help_text[key]

    found = 0
    for document in (README, ENV_EXAMPLE, AGENT_SOURCE):
        for match in re.finditer(r"uv run escape ([a-z][a-z-]*)([^\n`|]*)", document):
            text = options_of(match.group(1))
            for option in re.findall(r"(?<![\w-])(--[a-z][a-z-]*|-[a-z])\b", match.group(0)):
                assert re.search(rf"(?<![\w-]){re.escape(option)}(?![\w-])", text), (
                    f"`escape {match.group(1)}` has no option {option}"
                )
            found += 1
    assert found > 20


def test_readme_command_table_is_the_whole_command() -> None:
    """The table lists every command and every option, and the command has nothing else."""
    assert list(typer.main.get_command(app).commands) == COMMANDS
    table = section(README, "## Commands")
    rows = dict(
        re.findall(r"^\| `uv run escape ([a-z]+)[^|]*\| (.+) \|$", table, flags=re.MULTILINE)
    )
    assert list(rows) == COMMANDS
    for command, description in rows.items():
        documented = set(re.findall(r"`(--[a-z-]+)", description))
        assert documented == options_in_help(command) - {"--help"}, command
    assert "exit with 0 when the agent escaped, 1 when" in table and "2 when" in table
    assert "The `escape` command** to run, read, check and serve all of it." in README


def test_readme_settings_table_matches_the_kit() -> None:
    table = section(README, "## Models and keys")
    rows = dict(re.findall(r"^\| `([A-Z_]+)` \|.*\| (.+?) \|$", table, flags=re.MULTILINE))
    assert set(rows) == SETTINGS
    assert rows["ESCAPE_MODEL"] == f"`{config.DEFAULT_MODEL}`"
    assert config.DEFAULT_MODEL in README.split("## Build, trace, fix, escape")[1]
    # Every ESCAPE_* or OPENROUTER_* name the README mentions anywhere is one of the two.
    assert set(re.findall(r"\b((?:ESCAPE|OPENROUTER)_[A-Z_]+)\b", README)) == SETTINGS


def test_readme_room_facts_match_room_1() -> None:
    from escape_kit.rooms import LockedOffice
    from escape_kit.runner import COST_CAP_FACTOR, MAX_MODEL_CALLS, MAX_TOOL_CALLS

    info = LockedOffice.info
    score = section(README, "## The score")
    assert f"allows {info.time_limit_s} seconds" in score
    assert f"budget of ${info.budget_usd:.2f}" in score
    assert COST_CAP_FACTOR == 2.0 and "twice the budget" in score
    limits = " ".join(score.split())
    assert f"makes {MAX_MODEL_CALLS} model calls or {MAX_TOOL_CALLS} tool calls" in limits
    assert f'"{info.title}"' in README and info.id == "room_1"
    tools = [name for name, _ in LockedOffice(1).tool_methods()]
    assert tools == ["look_around", "examine", "submit_answer"]
    assert "`look_around()`, `examine(item)` and\n`submit_answer(answer)`" in README
    assert len(LockedOffice(1).walkthrough()) == 6 and "takes six tool calls" in README


def test_readme_serve_address_is_the_default() -> None:
    from escape_kit.serve import DEFAULT_PORT, HOST

    assert f"http://{HOST}:{DEFAULT_PORT}/mcp" in README
    assert f"Port {DEFAULT_PORT} ... is not available" in README


def test_readme_links_and_anchors_resolve() -> None:
    link = re.compile(r"\]\((?!https?://|#|mailto:)([^)#]+)(?:#[^)]*)?\)")
    for target in link.findall(README):
        assert (KIT / target).resolve().exists(), f"broken link: {target}"

    headings = re.findall(r"^#{2,3} (.+)$", README, flags=re.MULTILINE)
    slugs = {re.sub(r"[^a-z0-9 -]", "", h.lower()).replace(" ", "-") for h in headings}
    anchors = re.findall(r"\]\(#([^)]+)\)", README)
    assert anchors, "the README links between its own sections"
    for anchor in anchors:
        assert anchor in slugs, f"broken anchor: #{anchor}"


def box_entries(readme: str) -> list[str]:
    """Every path named in the README's "What is in the box" map, relative to the kit."""
    box = code_blocks(section(readme, "## What is in the box"), "text")[0]
    paths, folder = [], ""
    for line in box.splitlines():
        names = line.strip().split("   ")[0].split()  # the description starts after 3+ spaces
        if line.startswith(" "):
            paths += [folder + name for name in names]
        else:
            (name,) = names
            folder = name if name.endswith("/") else ""
            paths.append(name)
    return paths


def test_readme_file_map_is_real() -> None:
    entries = box_entries(README)
    assert "escape_kit/rooms/room_1.py" in entries and "agents/agent_101/agent.py" in entries
    assert "escape_kit/cli.py" in entries and len(entries) >= 15
    for entry in entries:
        if entry == "traces/":  # created by the first run
            assert "traces/" in GITIGNORE.splitlines()
            continue
        assert (KIT / entry).exists(), f"README lists {entry}, which is not in the kit"


def test_readme_setup_matches_the_package() -> None:
    project = PYPROJECT["project"]
    assert project["requires-python"] == ">=3.11"
    assert "older than 3.11" in README and "Python 3.11 or newer" in README
    assert project["version"] == escape_kit.__version__
    assert project["scripts"] == {"escape": "escape_kit.cli:app"}
    assert "https://github.com/AdaptiveIntel/agent-escape-starterkit" in README
    # The kit talks plain HTTP to the model: no provider SDK is installed by default.
    assert not any(dep.startswith(("openai", "anthropic")) for dep in project["dependencies"])


def test_the_kit_carries_its_licence() -> None:
    """The licence travels with every copy: the file is in the kit, the package metadata names
    it, a built wheel includes it, and the README points at it."""
    text = (KIT / "LICENSE").read_text(encoding="utf-8")
    lines = text.splitlines()
    assert lines[0] == "MIT License"
    assert re.fullmatch(r"Copyright \(c\) 20\d\d \S.*", lines[2]), lines[2]
    assert "Permission is hereby granted, free of charge, to any person obtaining a copy" in text
    assert 'THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND' in text
    assert PYPROJECT["project"]["license"] == "MIT"
    assert PYPROJECT["project"]["license-files"] == ["LICENSE"]
    assert section(README, "## License").strip().startswith("[MIT](LICENSE)")
    assert "LICENSE" in box_entries(README)


def test_the_kit_is_one_agent_one_room_one_package() -> None:
    """The README's opening list is the kit's whole scope: Agent 101, Room 1, the traces and the
    ``escape`` command. A second agent, room or package means that list has to change too."""
    agents = sorted(path.relative_to(KIT).as_posix() for path in (KIT / "agents").rglob("*.py"))
    assert agents == ["agents/agent_101/agent.py"]
    assert list(ROOMS) == ["room_1"] and "This release has one room" in README
    assert PYPROJECT["tool"]["hatch"]["build"]["targets"]["wheel"]["packages"] == ["escape_kit"]
    assert "Nothing to start, no Docker." in README and not (KIT / "Dockerfile").exists()


# -- no secrets, nothing left behind -----------------------------------------------------------------


KEY_SHAPES = re.compile(
    r"sk-or-v1-[0-9a-fA-F]{16,}"  # an OpenRouter key
    r"|sk-(?:proj|ant|live|test)-[A-Za-z0-9_-]{16,}"  # other providers' keys
    r"|eyJ[A-Za-z0-9_-]{10,}\.eyJ[A-Za-z0-9_-]{10,}\.[A-Za-z0-9_-]{6,}"  # a signed token
)
SKIP_DIRS = {
    ".venv",
    ".git",
    "traces",
    "__pycache__",
    ".pytest_cache",
    ".ruff_cache",
    "node_modules",
}


def shipped_files() -> list[Path]:
    files = []
    for path in KIT.rglob("*"):
        if path.is_file() and not SKIP_DIRS.intersection(path.relative_to(KIT).parts):
            if path.name == ".env" or path.suffix in {".pyc", ".png", ".lock"}:
                continue
            files.append(path)
    return files


def test_no_key_or_token_is_built_into_the_kit() -> None:
    files = shipped_files()
    assert len(files) > 25
    for path in files:
        text = path.read_text(encoding="utf-8", errors="replace")
        found = KEY_SHAPES.search(text)
        assert not found, f"{path.relative_to(KIT)} contains something shaped like a key"


def test_gitignore_keeps_keys_and_runs_out_of_git() -> None:
    lines = GITIGNORE.splitlines()
    assert ".env" in lines and "traces/" in lines and ".venv/" in lines
    assert "!.env.example" in lines  # the example is the one .env file that is committed
