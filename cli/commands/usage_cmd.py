"""`/usage` - token usage per agent and per provider (CLAUDE.md §11, §11.1).

    /usage         this session
    /usage --all   previous sessions too, from long-term memory

>> This is the aggregated view. Its counterpart /debug is the live trace of
>> what is happening right now - §11.1 is explicit that the two must not be
>> conflated, and they answer genuinely different questions: "what is it doing"
>> versus "what has it cost".
"""

from __future__ import annotations

from cli.commands.base import Command
from cli.console import console, new_table, role_style
from cli.session import CLISession


async def run(session: CLISession, args: str) -> None:
    tracker = session.agent.tracker

    if tracker.is_empty():
        console.print("[dim]No LLM calls yet this session.[/dim]")
    else:
        _print_by_role(session)
        _print_by_provider(session)
        _print_total(session)

    if "--all" in args:
        _print_history(session)


def _print_by_role(session: CLISession) -> None:
    table = new_table(
        "agent", "calls", "prompt", "completion", "total", "cost",
        title="This session, by agent role",
    )
    for role, aggregate in session.agent.tracker.by_role().items():
        table.add_row(
            f"[{role_style(role)}]{role}[/{role_style(role)}]",
            str(aggregate.calls),
            f"{aggregate.usage.prompt_tokens:,}",
            f"{aggregate.usage.completion_tokens:,}",
            f"{aggregate.usage.total_tokens:,}",
            _cost(aggregate),
        )
    console.print(table)


def _print_by_provider(session: CLISession) -> None:
    table = new_table("provider", "calls", "total tokens", "cost", title="…and by provider")
    for provider, aggregate in session.agent.tracker.by_provider().items():
        table.add_row(
            provider,
            str(aggregate.calls),
            f"{aggregate.usage.total_tokens:,}",
            _cost(aggregate),
        )
    console.print(table)


def _print_total(session: CLISession) -> None:
    total = session.agent.tracker.total()
    line = (
        f"[bold]{total.calls}[/bold] calls, "
        f"[bold]{total.usage.total_tokens:,}[/bold] tokens"
    )
    if total.has_cost:
        line += f", [bold]${total.cost_usd:.4f}[/bold]"
    if total.usage.estimated:
        # Never let an estimate pass for a measurement - see the note in
        # agent/monitoring/usage_tracker.py.
        line += (
            "  [yellow](includes estimated counts - a provider did not report "
            "usage)[/yellow]"
        )
    console.print(line)


def _print_history(session: CLISession) -> None:
    sessions = session.agent.tracker.historical_sessions()
    if not sessions:
        console.print("[dim]No previous sessions recorded yet.[/dim]")
        return

    table = new_table("session", "finished", "calls", "tokens", "cost",
                      title="Previous sessions")
    for entry in sessions:
        cost = entry.get("cost_usd")
        table.add_row(
            str(entry.get("session_id", "?")),
            str(entry.get("finished_at", ""))[:19].replace("T", " "),
            str(entry.get("calls", 0)),
            f"{entry.get('total_tokens', 0):,}",
            f"${cost:.4f}" if cost else "-",
        )
    console.print(table)


def _cost(aggregate) -> str:
    # "-" rather than "$0.00": a local model genuinely costs nothing, and a
    # hosted one with no pricing configured must not look the same as that.
    return f"${aggregate.cost_usd:.4f}" if aggregate.has_cost else "-"


COMMAND = Command(
    name="usage",
    summary="Token usage per agent and per provider",
    handler=run,
    usage="/usage [--all]",
)
