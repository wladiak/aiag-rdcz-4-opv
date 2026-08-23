"""Tool auto-registration for this repo's MCP server (CLAUDE.md §5).

The requirement: "Adding a new tool = adding one file, not editing a central
dispatcher." That is what this module buys.

    mcp_server/tools/calculator.py
    ──────────────────────────────
        from mcp_server.registry import mcp_tool

        @mcp_tool(description="Evaluate an arithmetic expression.")
        def calculator(expression: str) -> str:
            ...

Drop the file in, and it appears in `/tools`, over stdio and over HTTP, with a
JSON schema derived from the type hints. Nothing else is edited.

>> HOW IT WORKS, AND WHY IT IS A REGISTRY RATHER THAN JUST DECORATING THE
>> MCPServer DIRECTLY.
>> The obvious version is `@server.tool()` in each module, with a shared
>> `server` object. That fails the actual requirement of §5, which is TWO
>> TRANSPORTS OVER ONE REGISTRY: `@server.tool()` binds a tool to one specific
>> server instance at import time, so a second transport needs a second import
>> pass or a second server whose contents can silently drift.
>>
>> Collecting into a transport-agnostic list first, and only then building an
>> MCPServer from it, means stdio_entry.py and http_entry.py are genuinely
>> "two thin transport adapters over the same tool registry" - and a test can
>> build a third in-process one to call tools with no transport at all.
"""

from __future__ import annotations

import importlib
import pkgutil
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any, TypeVar

SERVER_NAME = "local_tools"
SERVER_INSTRUCTIONS = (
    "Local tool server for the CLI agent: arithmetic, read-only access to the "
    "demo database, Wikipedia lookup, Wolfram Alpha, and Gmail."
)

F = TypeVar("F", bound=Callable[..., Any])


@dataclass
class RegisteredTool:
    """One tool, captured before any server exists."""

    fn: Callable[..., Any]
    name: str
    description: str
    # ToolAnnotations hints for MCP clients: readOnlyHint tells a host it is
    # safe to call speculatively, destructiveHint the opposite. Every tool in
    # this repo is read-only except gmail_draft, and saying so is not just
    # documentation - hosts use it to decide what needs confirmation.
    read_only: bool = True
    tags: set[str] = field(default_factory=set)


class ToolRegistry:
    """Collects RegisteredTools, then builds servers from them."""

    def __init__(self) -> None:
        self._tools: dict[str, RegisteredTool] = {}

    def register(self, tool: RegisteredTool) -> None:
        if tool.name in self._tools:
            # Loud, because the silent version is a tool that mysteriously does
            # the wrong thing after someone copy-pastes a module.
            raise ValueError(
                f"Two tools are both named {tool.name!r}. Tool names are the "
                f"agent's only handle on them and must be unique."
            )
        self._tools[tool.name] = tool

    @property
    def tools(self) -> list[RegisteredTool]:
        return sorted(self._tools.values(), key=lambda tool: tool.name)

    def names(self) -> list[str]:
        return sorted(self._tools)

    def build_server(self) -> Any:
        """Turn the collected tools into an MCPServer instance.

        Imported lazily so that `mcp_server.registry` stays importable by code
        that only wants the tool list (the /tools command, a test) without
        paying for the MCP server machinery.
        """
        from mcp.server import MCPServer
        from mcp_types import ToolAnnotations

        server = MCPServer(
            name=SERVER_NAME,
            instructions=SERVER_INSTRUCTIONS,
            version="0.1.0",
        )
        for tool in self.tools:
            server.add_tool(
                tool.fn,
                name=tool.name,
                description=tool.description,
                annotations=ToolAnnotations(
                    readOnlyHint=tool.read_only,
                    destructiveHint=not tool.read_only,
                ),
            )
        return server


# The process-wide registry the decorator writes into.
registry = ToolRegistry()


def mcp_tool(
    *,
    name: str | None = None,
    description: str | None = None,
    read_only: bool = True,
    tags: set[str] | None = None,
    requires: Callable[[], str | None] | None = None,
) -> Callable[[F], F]:
    """Mark a function as an MCP tool.

    The function is returned UNCHANGED - no wrapper. That keeps every tool
    directly unit-testable as a plain Python function, which matters because
    debugging tool logic through a JSON-RPC transport is miserable.

    >> The docstring becomes the tool description when `description` is not
    >> given, and that docstring is PROMPT TEXT: it is what the model reads to
    >> decide whether to call this tool and what to pass. Write it for the
    >> model, not for a human reading the source - state what it returns and
    >> when NOT to use it.

    `requires` is a callable returning None when the tool is usable, or a
    reason it is not ("WOLFRAM_APP_ID is not set"). An unusable tool is NOT
    registered.

    >> WHY HIDE IT RATHER THAN REGISTER IT AND RETURN AN ERROR.
    >> Because the model cannot tell the difference between "this tool is
    >> broken" and "this tool did not find anything". Offer it wolfram_alpha
    >> with no AppID and it will call it, read "not configured", and - in
    >> practice - either retry it twice or apologise to the user about Wolfram
    >> Alpha instead of answering the question. A tool that is not in the list
    >> costs nothing and distracts nobody.
    >>
    >> The reason is not thrown away: it goes into UNAVAILABLE_TOOLS, and
    >> /tools prints it, so the human still learns exactly which env var to set.
    """

    def decorate(fn: F) -> F:
        tool_description = description or (fn.__doc__ or "").strip()
        if not tool_description:
            raise ValueError(
                f"Tool {fn.__name__!r} has no description and no docstring. The "
                f"model chooses tools by their description; an undescribed tool "
                f"is one it will never call correctly."
            )
        if requires is not None:
            reason = requires()
            if reason is not None:
                UNAVAILABLE_TOOLS[name or fn.__name__] = reason
                return fn

        registry.register(
            RegisteredTool(
                fn=fn,
                name=name or fn.__name__,
                description=tool_description,
                read_only=read_only,
                tags=tags or set(),
            )
        )
        return fn

    return decorate


def discover_tools() -> ToolRegistry:
    """Import every module under mcp_server/tools/, populating the registry.

    Importing is what triggers the decorators - this is the "auto" in auto-
    registration. Idempotent: re-importing an already-imported module does
    nothing, so calling this twice is safe.

    >> A TOOL MODULE THAT FAILS TO IMPORT MUST NOT KILL THE SERVER.
    >> gmail.py needs google-api-python-client, wolfram.py needs an AppID.
    >> Those are optional extras (§8.1: the repo ships with empty config and
    >> must still run), so an ImportError here means "this tool is unavailable",
    >> not "the agent cannot start". We collect the failures and report them
    >> instead of raising - the server comes up with the tools that do work, and
    >> /tools shows the user exactly what is missing and why.
    """
    import mcp_server.tools as tools_package

    for module_info in pkgutil.iter_modules(tools_package.__path__):
        if module_info.name.startswith("_"):
            continue
        try:
            importlib.import_module(f"{tools_package.__name__}.{module_info.name}")
        except Exception as exc:  # noqa: BLE001 - see the docstring
            IMPORT_FAILURES[module_info.name] = f"{type(exc).__name__}: {exc}"

    return registry


# Populated by discover_tools(); read by /tools so "why is wolfram_alpha
# missing" has an answer that is not "read the source".
IMPORT_FAILURES: dict[str, str] = {}

# Tools whose module imported cleanly but which are not configured - name ->
# reason. Also read by /tools.
UNAVAILABLE_TOOLS: dict[str, str] = {}
