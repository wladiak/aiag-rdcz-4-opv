"""Terminal rendering, and the CLI's half of the wizard contract.

Everything in this file is presentation. It is the layer §2 keeps OUT of
`agent/`: the agent core returns values and publishes events, and this module
decides what that looks like in a terminal.

Two jobs:
  1. `ConsoleIO` - the CLI's implementation of agent.setup.wizard.WizardIO.
  2. `DebugRenderer` - the subscriber `/debug` attaches to the event bus.
"""

from __future__ import annotations

from rich.console import Console
from rich.markup import escape
from rich.prompt import Confirm, Prompt
from rich.table import Table
from rich.text import Text

from agent.monitoring.events import AgentEvent, EventKind
from agent.setup.wizard import Choice

console = Console()

# One colour per agent role, used everywhere a role is mentioned, so a trace
# can be skimmed by colour rather than read word by word.
ROLE_STYLES: dict[str, str] = {
    "supervisor": "bold magenta",
    "research": "bold cyan",
    "db": "bold yellow",
    "presenter": "bold green",
}


def role_style(role: str | None) -> str:
    return ROLE_STYLES.get(role or "", "dim")


class ConsoleIO:
    """Implements WizardIO with rich prompts (§8.1).

    >> EVERY STRING FROM THE WIZARD IS ESCAPED BEFORE IT REACHES RICH.
    >> The wizard lives in agent/ and knows nothing about rich, so its text is
    >> plain - but rich reads `[...]` as markup, and the wizard's text is FULL
    >> of square brackets: "Use local Ollama [ollama]?" and "openai [gpt-4.1] -
    >> ready" both silently lost the bracketed half, which is precisely the
    >> part identifying what you are being asked about.
    >>
    >> Escaping here rather than in the wizard is the right side of the
    >> boundary: the wizard must not have to know which host it is talking to,
    >> and a web host would need the opposite treatment (HTML escaping).
    """

    def say(self, message: str) -> None:
        console.print(escape(message))

    def ask(self, question: str, default: str = "") -> str:
        return Prompt.ask(escape(question), default=default, show_default=bool(default))

    def secret(self, question: str) -> str:
        # password=True keeps the key off the screen AND out of the terminal
        # scrollback, which is where pasted secrets usually leak from.
        return Prompt.ask(
            escape(question), password=True, default="", show_default=False
        )

    def confirm(self, question: str, default: bool = True) -> bool:
        return Confirm.ask(escape(question), default=default)

    def choose(self, question: str, choices: list[Choice]) -> str:
        console.print(f"\n[bold]{escape(question)}[/bold]")
        for index, choice in enumerate(choices, start=1):
            marker = " [dim](current)[/dim]" if choice.recommended else ""
            detail = f" [dim]{escape(choice.detail)}[/dim]" if choice.detail else ""
            console.print(f"  {index}. {escape(choice.label)}{detail}{marker}")

        # Default to the current selection so pressing Enter through a /config
        # re-run changes nothing - the least surprising behaviour for a wizard
        # you are re-running to alter one setting.
        default_index = next(
            (str(i) for i, c in enumerate(choices, start=1) if c.recommended), "1"
        )
        answer = Prompt.ask(
            "  choose",
            choices=[str(i) for i in range(1, len(choices) + 1)],
            default=default_index,
        )
        return choices[int(answer) - 1].value


class DebugRenderer:
    """Prints agent events live. Attached and detached by `/debug` (§11).

    >> WHY THE FORMATTING IS PER EVENT KIND RATHER THAN A GENERIC DUMP.
    >> The point of /debug is to answer "what is it doing right now" at a
    >> glance while output streams past. A uniform `repr(event)` per line is
    >> technically complete and unreadable at speed. Tool arguments and plans
    >> are what you actually need to see, so those get expanded and the rest
    >> stays to one line.
    """

    def __call__(self, event: AgentEvent) -> None:
        style = role_style(event.role)
        who = f"[{style}]{event.role or 'agent'}[/{style}]"

        if event.kind is EventKind.TOOL_CALL:
            arguments = event.detail.get("arguments", {})
            console.print(f"  [dim]│[/dim] {who} [bold]tool[/bold] {event.message}")
            for key, value in arguments.items():
                console.print(f"  [dim]│    {key} = {_clip(value)}[/dim]")
            return

        if event.kind is EventKind.TOOL_RESULT:
            preview = _clip(event.detail.get("preview", ""), 160)
            console.print(f"  [dim]│[/dim] {who} [dim]← {event.message}[/dim]")
            if preview:
                console.print(f"  [dim]│    {preview}[/dim]")
            return

        if event.kind in {EventKind.PLAN_CREATED, EventKind.PLAN_REVISED}:
            verb = "plan" if event.kind is EventKind.PLAN_CREATED else "REVISED plan"
            console.print(f"  [dim]│[/dim] {who} [bold]{verb}[/bold]: {event.message}")
            for line in str(event.detail.get("plan", "")).splitlines():
                console.print(f"  [dim]│    {line}[/dim]")
            return

        if event.kind is EventKind.ROUTE_DECIDED:
            console.print(f"  [dim]│[/dim] {who} [bold]→[/bold] {event.message}")
            return

        if event.kind is EventKind.LLM_RESULT:
            console.print(f"  [dim]│[/dim] {who} [dim]llm {event.message}[/dim]")
            return

        if event.kind in {EventKind.ERROR, EventKind.WARNING}:
            colour = "red" if event.kind is EventKind.ERROR else "yellow"
            console.print(f"  [dim]│[/dim] {who} [{colour}]{event.message}[/{colour}]")
            return

        if event.kind in {EventKind.LLM_CALL, EventKind.MEMORY_READ,
                          EventKind.MEMORY_WRITE, EventKind.NODE_START,
                          EventKind.NODE_END}:
            console.print(
                f"  [dim]│ {who} {event.kind.value}: {_clip(event.message, 120)}[/dim]"
            )


class QuietRenderer:
    """What runs when /debug is OFF: warnings and errors only.

    >> NOT "nothing". A tool server that failed to start, or a provider that
    >> is unreachable, changes the answer the user is about to read. Swallowing
    >> that until they think to turn on debug means they trust a degraded
    >> answer. Everything else stays hidden.
    """

    def __call__(self, event: AgentEvent) -> None:
        if event.kind is EventKind.ERROR:
            console.print(f"[red]![/red] {event.message}")
        elif event.kind is EventKind.WARNING:
            console.print(f"[yellow]![/yellow] {event.message}")


def print_answer(answer: str) -> None:
    console.print()
    console.print(Text(answer))
    console.print()


def print_error(message: str) -> None:
    console.print(f"[red]{message}[/red]")


def new_table(*columns: str, title: str | None = None) -> Table:
    table = Table(title=title, title_justify="left", header_style="bold")
    for column in columns:
        table.add_column(column)
    return table


def _clip(value: object, limit: int = 200) -> str:
    text = str(value).replace("\n", " ")
    return text if len(text) <= limit else text[:limit] + "…"
