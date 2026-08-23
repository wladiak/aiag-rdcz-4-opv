"""`/memory` - inspect and edit long-term memory (CLAUDE.md §4).

Not in §11's table, but the agent writes memories automatically
(agent/memory/extractor.py) and a store the user cannot see or correct is one
they cannot trust. Three subcommands:

    /memory                 list what is remembered
    /memory forget <key>    delete one memory
    /memory clear           delete everything

Kept read-and-delete only: the agent should learn facts from conversation, not
from a command line, and a `/memory set` would mostly be used to work around a
bad extraction prompt rather than to fix it.
"""

from __future__ import annotations

from cli.commands.base import Command
from cli.console import console, new_table
from cli.session import CLISession


async def run(session: CLISession, args: str) -> None:
    parts = args.split(maxsplit=1)
    action = parts[0].lower() if parts else "list"

    if action == "forget" and len(parts) > 1:
        key = parts[1].strip()
        removed = session.agent.memory.delete(key, namespace="facts")
        console.print(
            f"[green]Forgot {key!r}.[/green]" if removed
            else f"[yellow]Nothing stored under {key!r}.[/yellow]"
        )
        return

    if action == "clear":
        records = session.agent.memories(limit=1000)
        for record in records:
            session.agent.memory.delete(record.key, namespace="facts")
        console.print(f"[green]Cleared {len(records)} memories.[/green]")
        return

    records = session.agent.memories()
    if not records:
        console.print(
            "[dim]Nothing remembered yet. Facts about you are saved "
            "automatically as you talk.[/dim]"
        )
        return

    table = new_table("key", "value", "updated", title="Long-term memory")
    for record in records:
        table.add_row(
            record.key, record.value, record.updated_at.strftime("%Y-%m-%d %H:%M")
        )
    console.print(table)


COMMAND = Command(
    name="memory",
    summary="Show, forget or clear what the agent remembers about you",
    handler=run,
    usage="/memory [forget <key> | clear]",
)
