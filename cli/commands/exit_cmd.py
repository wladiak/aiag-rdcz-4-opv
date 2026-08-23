"""`/exit` - end the session cleanly (CLAUDE.md §11).

"Cleanly" is the requirement and it is not decoration: `close()` flushes the
session's token usage into long-term memory (§11.1), shuts down the MCP stdio
subprocesses, and closes the SQLite handles. Killing the process with Ctrl-C
instead leaves orphaned tool servers and loses the usage record - so the REPL
routes Ctrl-C and EOF through here too.
"""

from __future__ import annotations

from cli.commands.base import Command
from cli.console import console
from cli.session import CLISession


async def run(session: CLISession, args: str) -> None:
    session.should_exit = True
    console.print("[dim]Flushing usage and closing tool servers…[/dim]")


COMMAND = Command(name="exit", summary="End the session cleanly", handler=run)
