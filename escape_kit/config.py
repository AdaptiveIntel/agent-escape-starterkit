"""Settings for local practice, read from the environment and ``.env``.

A run needs two settings (see ``.env.example``). Nothing here talks to the
network, and no key is ever built in: with no key configured the kit says so
and stops.

=======================  ======================================================
``OPENROUTER_API_KEY``   your OpenRouter key; several keys separated by commas
``OPENROUTER_API_KEYS``  same thing, for people who prefer the plural
``ESCAPE_MODEL``         model id (default: :data:`DEFAULT_MODEL`)
``ESCAPE_OFFLINE``       ``1`` to use the offline stand-in instead of a model
=======================  ======================================================
"""

import codecs
import os
import re
from pathlib import Path

#: The directory that holds ``agents/``, ``.env`` and ``README.md``.
KIT_ROOT = Path(__file__).resolve().parents[1]

OPENROUTER_BASE_URL = "https://openrouter.ai/api/v1"
OPENROUTER_KEYS_URL = "https://openrouter.ai/keys"
OPENROUTER_MODELS_URL = "https://openrouter.ai/models"

#: A small, fast, cheap model that calls tools reliably. Change it with ``ESCAPE_MODEL``.
DEFAULT_MODEL = "anthropic/claude-haiku-5.5"
DEFAULT_ROOM = "room_1"
DEFAULT_AGENT = Path("agents") / "agent_101" / "agent.py"
DEFAULT_TRACES_DIR = "traces"

_KEY_VARS = ("OPENROUTER_API_KEY", "OPENROUTER_API_KEYS")
_TRUTHY = frozenset({"1", "true", "yes", "on"})


def _dotenv_text(file: Path) -> str:
    """The text of a dotenv file however an editor saved it; ``""`` if it cannot be read.

    Notepad may put a byte-order mark in front of UTF-8, and Windows PowerShell's
    ``echo KEY=value > .env`` writes UTF-16. Both are read as what they are. Bytes that are
    no text at all become replacement characters, so such a line is skipped, never raised.
    """
    try:
        data = file.read_bytes()
    except OSError:
        return ""
    if data.startswith((codecs.BOM_UTF16_LE, codecs.BOM_UTF16_BE)):
        return data.decode("utf-16", errors="replace")
    return data.decode("utf-8-sig", errors="replace")


def dotenv_values(path: str | Path) -> dict[str, str]:
    """The ``KEY=VALUE`` lines of a dotenv file, as written.

    ``export KEY=VALUE``, ``#`` comments and quotes around a value are understood. Nothing is
    expanded and ``os.environ`` is not touched. A missing or unreadable file gives ``{}``.
    """
    file = Path(path)
    if not file.is_file():
        return {}
    values: dict[str, str] = {}
    for raw in _dotenv_text(file).splitlines():
        line = raw.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        if line.startswith("export "):
            line = line[len("export ") :].lstrip()
        key, _, value = line.partition("=")
        key, value = key.strip(), value.strip()
        if not key or not key.replace("_", "a").isalnum():
            continue
        if len(value) >= 2 and value[0] == value[-1] and value[0] in "\"'":
            value = value[1:-1]
        else:
            value = value.split(" #", 1)[0].rstrip()
        values[key] = value
    return values


def load_dotenv(path: str | Path) -> dict[str, str]:
    """Put a dotenv file's variables into ``os.environ`` and return the ones that were applied.

    A variable that is already set is left alone, so the real environment always wins.
    """
    applied: dict[str, str] = {}
    for key, value in dotenv_values(path).items():
        if key not in os.environ:
            os.environ[key] = value
            applied[key] = value
    return applied


def env_files() -> list[Path]:
    """The ``.env`` files that are read, most specific first."""
    files = [Path.cwd() / ".env"]
    if Path.cwd().resolve() != KIT_ROOT:
        files.append(KIT_ROOT / ".env")
    return files


def load_env() -> None:
    """Load ``.env`` from the current directory, then from the kit folder.

    Real environment variables always win, and the current directory wins over
    the kit folder, so a ``.env`` next to your own agent is the one that counts.
    A missing file is fine.
    """
    for file in env_files():
        load_dotenv(file)


def env(name: str, default: str = "") -> str:
    """The stripped value of ``name``; blank counts as unset."""
    return os.environ.get(name, "").strip() or default


def flag(name: str) -> bool:
    """True for ``1`` / ``true`` / ``yes`` / ``on`` (any case)."""
    return env(name).lower() in _TRUTHY


def split_keys(value: str) -> list[str]:
    """Split a comma-, space- or newline-separated list of keys, dropping quotes and blanks."""
    return [part for raw in re.split(r"[,\s]+", value) if (part := raw.strip("\"'"))]


def openrouter_keys() -> list[str]:
    """Every configured OpenRouter key, in order, without duplicates."""
    keys: list[str] = []
    for name in _KEY_VARS:
        for key in split_keys(os.environ.get(name, "")):
            if key not in keys:
                keys.append(key)
    return keys


#: File names people end up with instead of ``.env`` (Notepad on Windows adds ``.txt``).
_MISNAMED_ENV_FILES = (".env.txt", "env.txt", ".env.example.txt", "env")


def key_in_example() -> bool:
    """True if ``.env.example`` in this folder has a key typed into it.

    That file is only a template: the kit never reads it, and git tracks it, so a key left
    there does nothing and can end up in a commit.
    """
    values = dotenv_values(Path.cwd() / ".env.example")
    return any(values.get(name, "").strip() for name in _KEY_VARS)


def env_file_status() -> str:
    """One sentence about the ``.env`` file in this folder, for the "no key" message.

    The usual reasons a key is not found are a file with the wrong name, a key
    pasted into ``.env.example``, or no ``.env`` at all. This looks and says which.
    """
    here = Path.cwd()
    if (here / ".env").is_file():
        if key_in_example():
            return (
                "Your key is in .env.example, but only .env is read. Move it to .env, and "
                "empty the line in .env.example: git tracks that file."
            )
        return "Your .env has no key in it yet."
    for name in _MISNAMED_ENV_FILES:
        if (here / name).is_file():
            return f"There is a file called {name} here: rename it to .env (exactly that name)."
    if (here / ".env.example").is_file():
        if key_in_example():
            return (
                "Your key is in .env.example, but only .env is read. Run  "
                f"{copy_command()} .env.example .env  and then empty the line in "
                ".env.example: git tracks that file."
            )
        return f"There is no .env file here yet. Make one:  {copy_command()} .env.example .env"
    return f"There is no .env file in this folder ({here})."


def copy_command() -> str:
    """``copy`` on Windows (Command Prompt and PowerShell both have it), ``cp`` elsewhere.

    Git Bash on Windows sets ``MSYSTEM`` and has ``cp``, not ``copy``.
    """
    return "copy" if os.name == "nt" and "MSYSTEM" not in os.environ else "cp"


def mask_key(key: str) -> str:
    """A key that is safe to print: the vendor prefix and the last four characters.

    ``sk-or-v1-0123…cdef`` → ``sk-or-v1-…cdef``. Short values are hidden completely.
    """
    key = key.strip()
    if len(key) < 16:
        return "…" if key else ""
    prefix = "sk-or-v1-" if key.startswith("sk-or-v1-") else key[:3]
    return f"{prefix}…{key[-4:]}"


def model_name(override: str | None = None) -> str:
    return (override or "").strip() or env("ESCAPE_MODEL", DEFAULT_MODEL)


def cmd(command: str) -> str:
    """``command`` the way this user has to type it.

    Started through ``uv run`` (which is how the README does it), commands in
    hints keep that prefix: ``uv run escape trace``. Installed with pip into an
    activated environment, the same hint reads ``escape trace``.
    """
    return f"uv run {command}" if os.environ.get("UV_RUN_RECURSION_DEPTH") else command


def traces_dir() -> Path:
    """Where runs are saved: ``traces/`` in the folder the kit is run from."""
    return Path(DEFAULT_TRACES_DIR)


def display_path(path: Path | str) -> str:
    """``path`` relative to the current directory when it is inside it (shorter to read and click)."""
    p = Path(path)
    try:
        return str(p.resolve().relative_to(Path.cwd().resolve()))
    except (ValueError, OSError):
        return str(p)
