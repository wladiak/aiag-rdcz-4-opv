"""`/config` - re-run the setup wizard (CLAUDE.md §11, §8.1).

Changes which provider each role uses and updates stored credentials, without
restarting the process. The reload afterwards is what makes that true: the
provider registry re-reads the JSON, the MCP hub reconnects, and the graph is
rebuilt around the new tool list.
"""

from __future__ import annotations

from agent.setup.wizard import run_wizard
from cli.commands.base import Command
from cli.console import ConsoleIO, console
from cli.session import CLISession


async def run(session: CLISession, args: str) -> None:
    run_wizard(ConsoleIO(), registry=session.agent.registry)

    # >> The wizard wrote files; nothing in a RUNNING agent has read them yet.
    # >> Without this the user changes their provider, sees "Wrote
    # >> llm_providers.json", asks a question and gets an answer from the OLD
    # >> model - which looks exactly like the wizard not working.
    await session.agent.reload_config()

    console.print("[green]Configuration reloaded.[/green]")

    errors = session.agent.tools.connection_errors
    if errors:
        for name, reason in errors.items():
            console.print(f"[yellow]![/yellow] MCP server {name!r}: {reason}")


COMMAND = Command(name="config", summary="Re-run the setup wizard", handler=run)
