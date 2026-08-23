"""`/tools` - what the agent can actually do right now (CLAUDE.md §11).

Grouped by MCP server, with the specialist roles each tool is scoped to (§3,
§6). Also lists what is NOT available and why, because "the agent did not
search the web" and "web search was never connected" look identical from the
outside, and only one of them is fixed by editing a config file.
"""

from __future__ import annotations

from cli.commands.base import Command
from cli.console import console, new_table, role_style
from cli.session import CLISession


async def run(session: CLISession, args: str) -> None:
    inventory = session.agent.tool_inventory()

    if not inventory:
        console.print(
            "[yellow]No tools are connected.[/yellow] Check config/mcp_servers.json."
        )
    for server, tools in inventory.items():
        table = new_table("tool", "available to", "description", title=f"MCP server: {server}")
        for tool in tools:
            roles = tool["roles"]
            rendered = (
                " ".join(f"[{role_style(r)}]{r}[/{role_style(r)}]" for r in roles)
                if roles
                else "[dim]nobody (unscoped)[/dim]"
            )
            table.add_row(tool["name"], rendered, _first_sentence(tool["description"]))
        console.print(table)

    _print_unavailable(session)


def _print_unavailable(session: CLISession) -> None:
    """Why something is missing - the half of /tools that saves an hour."""
    errors = session.agent.tools.connection_errors
    if errors:
        console.print("\n[bold]Servers that could not be reached[/bold]")
        for name, reason in errors.items():
            console.print(f"  [yellow]{name}[/yellow]: {reason}")

    disabled = [s for s in session.agent.tools.servers if not s.enabled]
    if disabled:
        console.print("\n[bold]Servers disabled in config/mcp_servers.json[/bold]")
        for server in disabled:
            console.print(f"  [dim]{server.name}: {server.description}[/dim]")

    # Tools our OWN server declined to register, e.g. no WOLFRAM_APP_ID. Read
    # in-process: this CLI can import the registry directly even though the
    # server runs as a subprocess, and the same env decides both.
    try:
        from mcp_server.registry import IMPORT_FAILURES, UNAVAILABLE_TOOLS, discover_tools

        discover_tools()
        if UNAVAILABLE_TOOLS or IMPORT_FAILURES:
            console.print("\n[bold]Local tools not registered[/bold]")
            for name, reason in sorted(UNAVAILABLE_TOOLS.items()):
                console.print(f"  [dim]{name}: {reason}[/dim]")
            for name, reason in sorted(IMPORT_FAILURES.items()):
                console.print(f"  [dim]{name} (module): {reason}[/dim]")
    except Exception:  # noqa: BLE001 - a diagnostic must not itself fail
        pass


def _first_sentence(text: str, limit: int = 90) -> str:
    """Tool descriptions are written for the model and run to a paragraph.
    /tools wants the gist."""
    cleaned = " ".join(text.split())
    sentence = cleaned.split(". ")[0]
    return sentence if len(sentence) <= limit else sentence[:limit] + "…"


COMMAND = Command(
    name="tools",
    summary="List available tools by MCP server and agent scope",
    handler=run,
)
