"""The shape of a slash command (CLAUDE.md §11).

Every module in this package exports one `Command`. cli/main.py collects them
into a table; nothing else needs to know a command exists.
"""

from __future__ import annotations

from collections.abc import Awaitable, Callable
from dataclasses import dataclass

from cli.session import CLISession

Handler = Callable[[CLISession, str], Awaitable[None]]


@dataclass(frozen=True)
class Command:
    """One `/command`."""

    name: str        # without the slash
    summary: str     # the one-line description shown by bare `/`
    handler: Handler
    usage: str = ""  # only when it takes arguments
