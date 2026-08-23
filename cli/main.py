"""The CLI entry point (CLAUDE.md §2, §11).

    uv run agent
    uv run python -m cli.main

Deliberately thin. Everything below is argument parsing, a REPL loop, a command
table and error handling - the agent itself lives entirely in `agent/`, and
this file could be replaced by a web handler without touching any of it.

>> WHAT "THIN" MEANS IN PRACTICE, SINCE EVERY CLI CLAIMS IT.
>> The test is: could you delete cli/ and lose no behaviour, only an interface?
>> Here, yes. The plan-execute loop, memory, tool access, usage accounting and
>> the setup wizard are all reachable from `Agent` and `run_wizard`. What this
>> file adds is a prompt, a `/` dispatch table, and the decision to render
>> events as coloured lines. scripts/check_layering.py enforces the other
>> direction - that agent/ never imports cli/.
"""

from __future__ import annotations

import argparse
import asyncio
import sys

from rich.markup import escape

from agent import Agent
from agent.setup.wizard import run_wizard
from cli.commands import (
    config_cmd,
    debug_cmd,
    exit_cmd,
    memory_cmd,
    tools_cmd,
    usage_cmd,
)
from cli.commands.base import Command
from cli.console import ConsoleIO, console, print_answer, print_error
from cli.session import CLISession

# ---------------------------------------------------------------------------
# The command table (§11).
#
# Adding a slash command: write cli/commands/<name>_cmd.py exporting COMMAND,
# import it above, add it here. No existing command is touched - which is the
# whole requirement.
# ---------------------------------------------------------------------------
COMMANDS: dict[str, Command] = {
    command.name: command
    for command in (
        config_cmd.COMMAND,
        usage_cmd.COMMAND,
        tools_cmd.COMMAND,
        memory_cmd.COMMAND,
        debug_cmd.COMMAND,
        exit_cmd.COMMAND,
    )
}

BANNER = r"""
[bold]CLI agent[/bold] - plan-execute multi-agent with persistent memory
[dim]Type your question, or /  for commands. /exit to quit.[/dim]
"""


async def run_repl(session: CLISession) -> None:
    """The chat loop."""
    console.print(BANNER)

    while not session.should_exit:
        try:
            user_input = console.input("[bold blue]›[/bold blue] ").strip()
        except (EOFError, KeyboardInterrupt):
            # >> Ctrl-C and Ctrl-D route through the SAME clean shutdown as
            # >> /exit rather than killing the process. Otherwise the MCP stdio
            # >> subprocesses are orphaned and the session's usage record is
            # >> never written - and Ctrl-C is how most sessions actually end.
            console.print()
            break

        if not user_input:
            continue

        if user_input.startswith("/"):
            await dispatch(session, user_input)
            continue

        try:
            reply = await session.agent.ask(user_input)
        except Exception as exc:  # noqa: BLE001
            # Agent.ask already contains its own failures; this catches
            # anything outside it so a bad turn never ends the session.
            print_error(f"Unexpected error: {type(exc).__name__}: {exc}")
            continue

        print_answer(reply.answer)


async def dispatch(session: CLISession, line: str) -> None:
    """Run a slash command, or show help for `/` and unknown commands (§11)."""
    body = line[1:].strip()
    name, _, args = body.partition(" ")

    command = COMMANDS.get(name.lower())
    if command is None:
        if name:
            console.print(f"[yellow]Unknown command /{name}[/yellow]")
        print_help()
        return

    try:
        await command.handler(session, args.strip())
    except Exception as exc:  # noqa: BLE001
        print_error(f"/{name} failed: {type(exc).__name__}: {exc}")


def print_help() -> None:
    console.print("\n[bold]Commands[/bold]")
    for command in COMMANDS.values():
        invocation = command.usage or f"/{command.name}"
        # >> escape() before printing. Rich treats [...] as markup, so a usage
        # >> string like "/debug [on|off]" has its own arguments silently eaten
        # >> as an unknown style tag - the help printed "/debug" and dropped
        # >> exactly the part the user needed. Pad first, escape second, so the
        # >> column alignment is computed on the visible text.
        console.print(f"  [bold]{escape(f'{invocation:<26}')}[/bold] {command.summary}")
    console.print(
        "\n[dim]Anything not starting with / is sent to the agent.[/dim]\n"
    )


async def main_async(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="agent", description="CLI AI agent with persistent memory"
    )
    parser.add_argument(
        "--thread",
        default="cli-default",
        help=(
            "Conversation thread id. The same id resumes the same conversation "
            "across restarts; a new id starts a fresh one."
        ),
    )
    parser.add_argument("--debug", action="store_true", help="Start with /debug on")
    parser.add_argument(
        "--setup", action="store_true", help="Run the setup wizard and exit"
    )
    parser.add_argument(
        "--no-memory",
        action="store_true",
        help="Do not extract long-term memories from this session",
    )
    parser.add_argument(
        "-q", "--ask", metavar="QUESTION",
        help="Ask one question, print the answer and exit (non-interactive)",
    )
    args = parser.parse_args(argv)

    agent = Agent(thread_id=args.thread, extract_memories=not args.no_memory)
    session = CLISession(agent=agent)
    session.attach_quiet_renderer()

    # >> THE FIRST-RUN CHECK (§8.1). The repo ships with no config at all, so
    # >> without this the first launch is a wall of "OPENAI_API_KEY is not set"
    # >> on every turn. Detect it once, up front, and fix it interactively.
    if args.setup or not agent.is_configured:
        if not args.setup:
            console.print(
                "[yellow]No usable configuration found - running first-time "
                "setup.[/yellow]"
            )
        run_wizard(ConsoleIO(), registry=agent.registry)
        if args.setup:
            return 0

    try:
        await agent.start()

        if args.debug:
            session.set_debug(True)

        if args.ask:
            # One-shot mode: scriptable, and how the end-to-end tests drive it.
            reply = await agent.ask(args.ask)
            print_answer(reply.answer)
        else:
            await run_repl(session)
    finally:
        # Runs on /exit, Ctrl-C, and on an unhandled crash: flush usage, stop
        # the tool subprocesses, close the databases.
        await agent.close()

    return 0


def main() -> int:
    """Sync entry point, for the `agent` console script."""
    try:
        return asyncio.run(main_async())
    except KeyboardInterrupt:
        return 130


if __name__ == "__main__":
    sys.exit(main())
