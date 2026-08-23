"""Where configuration lives and how it is read (CLAUDE.md §8).

Two kinds of configuration, deliberately kept apart:

  config/*.json   WHAT EXISTS - which providers are enabled, which MCP servers
                  to connect to, which provider each agent role uses. Safe to
                  read, safe to show the user, safe (in .example form) to commit.

  .env            SECRETS - the actual API keys. Referenced from the JSON by
                  NAME only, via the `api_key_env` pattern.

>> WHY THE INDIRECTION INSTEAD OF JUST PUTTING KEYS IN THE JSON.
>> Because the JSON is the file a human edits, diffs and pastes into a chat
>> when asking for help, and the moment a key can live there, one eventually
>> will. Keeping the key in .env and only its VARIABLE NAME in the JSON means
>> the interesting file is always safe to share. It also makes deployment
>> normal: in a container you set env vars, you do not mount a secrets file.
"""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any

from dotenv import load_dotenv

# Repo root = the directory containing this package. Everything else is derived
# from it, so the agent works regardless of the caller's working directory -
# which matters because the CLI, a test and an MCP subprocess all start in
# different places.
REPO_ROOT = Path(__file__).resolve().parent.parent

CONFIG_DIR = REPO_ROOT / "config"
DATA_DIR = REPO_ROOT / "data"          # gitignored: memory DBs and other state
DOTENV_PATH = REPO_ROOT / ".env"

LLM_PROVIDERS_PATH = CONFIG_DIR / "llm_providers.json"
MCP_SERVERS_PATH = CONFIG_DIR / "mcp_servers.json"
LLM_PROVIDERS_EXAMPLE_PATH = CONFIG_DIR / "llm_providers.example.json"
MCP_SERVERS_EXAMPLE_PATH = CONFIG_DIR / "mcp_servers.example.json"

# The four agent roles of §3. Defined here rather than in the graph because the
# setup wizard, the usage tracker and the provider registry all need the same
# list, and none of them should have to import the graph to get it.
AGENT_ROLES: tuple[str, ...] = ("supervisor", "research", "db", "presenter")

ROLE_DESCRIPTIONS: dict[str, str] = {
    "supervisor": "Plans the work and routes each step to a specialist",
    "research": "Web search and Wikipedia lookups",
    "db": "Database queries and Wolfram Alpha computation",
    "presenter": "Writes the final answer the user reads",
}


def load_environment() -> None:
    """Load .env into os.environ, if it exists.

    Called once at startup by whatever hosts the agent.

    >> override=False (the default) is the important part: a variable already
    >> set in the real environment WINS over the .env file. That is what lets
    >> `OPENAI_API_KEY=... uv run agent` work for a one-off, and what lets a
    >> container inject secrets without anyone deleting .env first.
    """
    if DOTENV_PATH.exists():
        load_dotenv(DOTENV_PATH, override=False)


def read_json(path: Path) -> dict[str, Any]:
    """Read a JSON config file, returning {} when it does not exist.

    Missing-is-empty rather than missing-is-an-error, because "the config does
    not exist yet" is the normal state on a first run (§8.1) and the wizard is
    supposed to handle it, not a traceback.
    """
    if not path.exists():
        return {}
    with path.open("r", encoding="utf-8") as handle:
        return json.load(handle)


def write_json(path: Path, payload: dict[str, Any]) -> None:
    """Write a JSON config file, creating config/ if needed."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        json.dump(payload, handle, indent=2)
        handle.write("\n")  # so the file ends like every other text file


def write_env_var(name: str, value: str) -> None:
    """Persist a single secret to .env, replacing any existing line for it.

    Used by the setup wizard (§8.1), which is the only place in the codebase
    that writes a credential to disk.

    >> This rewrites the file line by line instead of using dotenv.set_key so
    >> that hand-written comments and ordering survive - people do edit .env by
    >> hand, and silently reformatting it is a good way to lose a note.
    """
    DOTENV_PATH.touch(exist_ok=True)
    lines = DOTENV_PATH.read_text(encoding="utf-8").splitlines()

    replacement = f"{name}={value}"
    for index, line in enumerate(lines):
        if line.startswith(f"{name}=") or line.startswith(f"# {name}="):
            lines[index] = replacement
            break
    else:
        lines.append(replacement)

    DOTENV_PATH.write_text("\n".join(lines) + "\n", encoding="utf-8")

    # Make it visible to THIS process too. Without this, a provider created
    # immediately after the wizard would not see the key the user just typed.
    os.environ[name] = value

    # .env holds live credentials; keep it owner-readable only. Best-effort:
    # this is a no-op on filesystems that do not carry POSIX modes.
    try:
        DOTENV_PATH.chmod(0o600)
    except OSError:
        pass


def resolve_secret(env_var: str | None) -> str | None:
    """Look up a secret by the env var name a config file pointed at.

    Returns None for "not configured", which callers treat as a reason to
    disable a provider or tool rather than to crash (§8.1: the repo ships with
    empty configuration and must still start).
    """
    if not env_var:
        return None
    value = os.environ.get(env_var, "").strip()
    return value or None


def ensure_data_dir() -> Path:
    """Create and return data/ - where the SQLite memory stores live."""
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    return DATA_DIR
