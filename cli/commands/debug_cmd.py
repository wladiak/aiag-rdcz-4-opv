"""`/debug` - toggle the live trace (CLAUDE.md §11).

While on, every step prints as it happens: plan and routing decisions, which
provider is called, and each tool call with its arguments.

>> TOGGLING SUBSCRIBES A RENDERER; IT DOES NOT ENABLE INSTRUMENTATION.
>> The agent core publishes events unconditionally (agent/monitoring/events.py)
>> - this only decides whether anything is listening. That is deliberate: the
>> run you want to inspect is usually the one that already went wrong, and an
>> instrumentation switch you have to flip in advance is one you never flip in
>> time. Here you turn on /debug and re-ask, with nothing lost.
"""

from __future__ import annotations

from cli.commands.base import Command
from cli.console import console
from cli.session import CLISession


async def run(session: CLISession, args: str) -> None:
    argument = args.strip().lower()
    if argument in {"on", "true"}:
        wanted = True
    elif argument in {"off", "false"}:
        wanted = False
    else:
        wanted = not session.debug

    session.set_debug(wanted)

    if session.debug:
        console.print(
            "[green]Debug on.[/green] [dim]Plans, routing, providers and tool "
            "calls will print as they happen.[/dim]"
        )
    else:
        console.print("[dim]Debug off. Warnings and errors still print.[/dim]")


COMMAND = Command(
    name="debug",
    summary="Toggle the live step-by-step trace",
    handler=run,
    usage="/debug [on|off]",
)
