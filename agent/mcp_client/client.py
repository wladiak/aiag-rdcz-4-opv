"""Connects to every MCP server in config and hands the graph LangChain tools.

CLAUDE.md §6: all tools are reached through MCP, so this module is the ONLY
place in the agent core that knows a tool exists. The graph nodes ask for
"the tools my role is allowed to use" and get LangChain `BaseTool` objects
back; they never learn which server, transport or vendor is behind one.

    hub = MCPToolHub(bus=bus)
    await hub.connect()
    research_tools = hub.tools_for_role("research")

>> WHY THE HUB OWNS THE CONNECTIONS FOR THE WHOLE SESSION, RATHER THAN
>> CONNECTING PER TOOL CALL.
>> A stdio server is a SUBPROCESS. Connecting per call would fork a Python
>> interpreter, import psycopg, and tear it all down again for every single
>> `calculator` invocation - tens to hundreds of milliseconds of pure overhead,
>> and any state a server wanted to keep (a database pool) would be impossible.
>> So connections open once at startup and live until close(), which is what
>> AsyncExitStack below is managing.
>>
>> WHY ROLE SCOPING LIVES HERE AND NOT IN THE NODES.
>> §3 says specialists get restricted tool sets. If each node picked its own
>> tools from a global list, "which agent can touch Gmail" would be answered in
>> four places and would drift. Here it is answered once, from config, and
>> /tools can print the same mapping the graph actually enforces.
"""

from __future__ import annotations

import os
import re
import shutil
import sys
from contextlib import AsyncExitStack
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from langchain_core.tools import BaseTool, StructuredTool

from agent.config import MCP_SERVERS_PATH, REPO_ROOT, load_environment, read_json
from agent.monitoring.events import EventBus, EventKind, default_bus

# ${VAR} in a url/header/env value, substituted from the environment so secrets
# stay in .env rather than in the committed config.
_ENV_PATTERN = re.compile(r"\$\{([A-Za-z_][A-Za-z0-9_]*)\}")

# A tool result longer than this is truncated before it reaches the model. A
# runaway tool (a SELECT with no limit, a huge web page) would otherwise
# silently consume the whole context window - and the symptom is not an error,
# it is the model forgetting its instructions.
MAX_TOOL_RESULT_CHARS = 8000


def _substitute_env(value: str) -> str:
    """Replace ${VAR} with the environment value, or "" when unset.

    Empty rather than leaving the literal ${VAR} in place: a URL containing an
    unexpanded placeholder produces a baffling 404, while an empty API key
    produces a 401 that names the problem.
    """
    return _ENV_PATTERN.sub(lambda match: os.environ.get(match.group(1), ""), value)


@dataclass
class ServerConfig:
    """One entry from config/mcp_servers.json."""

    name: str
    transport: str                      # "stdio" | "http"
    enabled: bool = True
    command: list[str] = field(default_factory=list)
    url: str = ""
    description: str = ""
    headers: dict[str, str] = field(default_factory=dict)
    env: dict[str, str] = field(default_factory=dict)
    default_roles: list[str] = field(default_factory=list)
    tool_roles: dict[str, list[str]] = field(default_factory=dict)

    @classmethod
    def from_json(cls, payload: dict[str, Any]) -> ServerConfig:
        command = payload.get("command", [])
        if isinstance(command, str):
            # Accept the shell-ish spelling from CLAUDE.md §6's example
            # ("python -m mcp_server.stdio_entry") as well as a proper list.
            # A list is preferred - it has no quoting rules to get wrong.
            command = command.split()

        return cls(
            name=str(payload.get("name", "unnamed")),
            transport=str(payload.get("transport", "stdio")).lower(),
            enabled=bool(payload.get("enabled", True)),
            command=[str(part) for part in command],
            url=str(payload.get("url", "")),
            description=str(payload.get("description", "")),
            headers={k: str(v) for k, v in (payload.get("headers") or {}).items()},
            env={k: str(v) for k, v in (payload.get("env") or {}).items()},
            default_roles=list(payload.get("default_roles", [])),
            tool_roles={
                tool: list(roles)
                for tool, roles in (payload.get("tool_roles") or {}).items()
            },
        )

    def roles_for(self, tool_name: str) -> list[str]:
        """Which agent roles may call this tool."""
        return self.tool_roles.get(tool_name, self.default_roles)


@dataclass
class ToolHandle:
    """One tool discovered on one server, plus who is allowed to call it."""

    name: str
    description: str
    input_schema: dict[str, Any]
    server: str
    roles: list[str]


class MCPToolHub:
    """Owns every MCP connection and exposes their tools to the graph."""

    def __init__(
        self,
        *,
        config_path: Path = MCP_SERVERS_PATH,
        bus: EventBus | None = None,
    ) -> None:
        # Same reasoning as ProviderRegistry: ${VAR} substitution in server
        # URLs and headers reads the environment, so make sure .env is in it.
        load_environment()

        self.config_path = config_path
        self._bus = bus or default_bus

        self._servers: list[ServerConfig] = []
        self._clients: dict[str, Any] = {}          # server name -> mcp.Client
        self._handles: list[ToolHandle] = []
        self._connection_errors: dict[str, str] = {}
        self._stack: AsyncExitStack | None = None

        self.reload_config()

    # -- config ------------------------------------------------------------

    def reload_config(self) -> None:
        payload = read_json(self.config_path)
        self._servers = [
            ServerConfig.from_json(entry) for entry in payload.get("servers", [])
        ]

    @property
    def servers(self) -> list[ServerConfig]:
        return list(self._servers)

    @property
    def connection_errors(self) -> dict[str, str]:
        """server name -> why it could not be reached. Shown by /tools."""
        return dict(self._connection_errors)

    # -- lifecycle ---------------------------------------------------------

    async def connect(self) -> None:
        """Open a session to every enabled server.

        >> ONE SERVER FAILING MUST NOT STOP THE AGENT. Tavily's endpoint being
        >> down, or the Postgres container being stopped, should cost you those
        >> tools and nothing else. So each connection is attempted
        >> independently, failures are recorded, and the agent starts with what
        >> it has - the alternative is a CLI that refuses to launch because of
        >> a tool the user was not going to use.
        """
        if self._stack is not None:
            return  # already connected

        self._stack = AsyncExitStack()
        self._handles = []
        self._connection_errors = {}

        for server in self._servers:
            if not server.enabled:
                continue
            try:
                await self._connect_one(server)
            except Exception as exc:  # noqa: BLE001 - see the docstring
                reason = f"{type(exc).__name__}: {exc}"
                self._connection_errors[server.name] = reason
                self._bus.emit(
                    EventKind.WARNING,
                    f"MCP server {server.name!r} unavailable: {reason}",
                )

    async def _connect_one(self, server: ServerConfig) -> None:
        from mcp import Client

        assert self._stack is not None

        if server.transport == "stdio":
            transport = self._build_stdio_transport(server)
            client = await self._stack.enter_async_context(Client(transport))
        elif server.transport in {"http", "streamable-http"}:
            if not server.url:
                raise ValueError("an http server entry needs a 'url'")
            url = _substitute_env(server.url)
            client = await self._stack.enter_async_context(Client(url))
        else:
            raise ValueError(
                f"unknown transport {server.transport!r} - use 'stdio' or 'http'"
            )

        self._clients[server.name] = client

        listing = await client.list_tools()
        for tool in listing.tools:
            self._handles.append(
                ToolHandle(
                    name=tool.name,
                    description=tool.description or "",
                    # >> `input_schema`, not `inputSchema`. MCP SDK 2.0's
                    # >> pydantic models expose snake_case attribute names with
                    # >> the camelCase wire name as an ALIAS, so the spelling
                    # >> that matches the JSON-RPC payload - and every 1.x
                    # >> example online - raises AttributeError here.
                    input_schema=tool.input_schema
                    or {"type": "object", "properties": {}},
                    server=server.name,
                    roles=server.roles_for(tool.name),
                )
            )

        self._bus.emit(
            EventKind.NODE_START,
            f"connected to MCP server {server.name!r} "
            f"({len(listing.tools)} tools over {server.transport})",
        )

    def _build_stdio_transport(self, server: ServerConfig) -> Any:
        """Build the subprocess transport for a stdio server."""
        from mcp import StdioServerParameters
        from mcp.client.stdio import stdio_client

        if not server.command:
            raise ValueError("a stdio server entry needs a 'command'")

        command, *args = server.command

        # >> "python" IN THE CONFIG MEANS *THIS* PYTHON, NOT WHATEVER IS ON
        # >> PATH. The config says `["python", "-m", "mcp_server.stdio_entry"]`,
        # >> and under `uv run` the system python is usually NOT the venv one -
        # >> so a literal "python" would start an interpreter with none of our
        # >> dependencies and fail with ModuleNotFoundError: mcp. Substituting
        # >> sys.executable makes the config portable without making the user
        # >> hard-code an absolute interpreter path.
        if command in {"python", "python3"}:
            command = sys.executable
        elif shutil.which(command) is None and not Path(command).exists():
            raise FileNotFoundError(f"command {command!r} not found on PATH")

        return stdio_client(
            StdioServerParameters(
                command=command,
                args=args,
                env={
                    **os.environ,
                    **{k: _substitute_env(v) for k, v in server.env.items()},
                },
                # Run the subprocess from the repo root so that `-m
                # mcp_server.stdio_entry` resolves regardless of where the CLI
                # was launched from.
                cwd=str(REPO_ROOT),
            )
        )

    async def close(self) -> None:
        """Shut down every session and subprocess."""
        if self._stack is None:
            return
        try:
            await self._stack.aclose()
        finally:
            self._stack = None
            self._clients = {}
            self._handles = []

    # -- what the graph asks for -------------------------------------------

    @property
    def handles(self) -> list[ToolHandle]:
        return list(self._handles)

    def tools_for_role(self, role: str) -> list[BaseTool]:
        """LangChain tools this role is permitted to call (§3)."""
        return [
            self._to_langchain_tool(handle, role=role)
            for handle in self._handles
            if role in handle.roles
        ]

    def tool_names_for_role(self, role: str) -> list[str]:
        return [handle.name for handle in self._handles if role in handle.roles]

    def _to_langchain_tool(self, handle: ToolHandle, *, role: str = "") -> BaseTool:
        """Wrap one MCP tool as a LangChain tool.

        >> The JSON schema goes straight through as `args_schema` - no Pydantic
        >> model is generated from it. LangChain accepts a raw dict here and
        >> passes it to the provider's tool-calling API unchanged, which is
        >> exactly right: the MCP server is the authority on its own arguments,
        >> and round-tripping the schema through a generated model can only
        >> lose fidelity (formats, enums, nested oneOf).
        """

        async def call(**arguments: Any) -> str:
            client = self._clients.get(handle.server)
            if client is None:
                return f"Error: MCP server {handle.server!r} is not connected."

            # The role is baked in by tools_for_role, so a /debug trace
            # attributes each tool call to the specialist that made it rather
            # than to an anonymous "agent".
            self._bus.emit(
                EventKind.TOOL_CALL,
                f"{handle.server}/{handle.name}",
                role=role or None,
                arguments=arguments,
            )

            try:
                result = await client.call_tool(handle.name, arguments)
            except Exception as exc:  # noqa: BLE001
                message = f"Error calling {handle.name}: {type(exc).__name__}: {exc}"
                self._bus.emit(EventKind.ERROR, message, role=role or None)
                return message

            text = _result_to_text(result)
            if len(text) > MAX_TOOL_RESULT_CHARS:
                text = (
                    text[:MAX_TOOL_RESULT_CHARS]
                    + f"\n\n[truncated at {MAX_TOOL_RESULT_CHARS} characters]"
                )

            self._bus.emit(
                EventKind.TOOL_RESULT,
                f"{handle.server}/{handle.name} -> {len(text)} chars",
                role=role or None,
                preview=text[:200],
            )
            return text

        return StructuredTool(
            name=handle.name,
            description=handle.description,
            args_schema=handle.input_schema,
            coroutine=call,
            # func=None makes this async-only. Calling it synchronously raises
            # a clear NotImplementedError instead of silently blocking a loop.
            func=None,
        )


def _result_to_text(result: Any) -> str:
    """Flatten an MCP CallToolResult into text for the model.

    MCP returns a list of typed content blocks (text, image, embedded
    resources). Only text is useful in a chat prompt, so non-text blocks are
    named rather than dropped silently - "the tool returned an image" is
    information; an empty string is not.
    """
    if getattr(result, "isError", False):
        blocks = getattr(result, "content", []) or []
        detail = " ".join(getattr(block, "text", "") for block in blocks).strip()
        return f"Tool error: {detail or 'the tool reported a failure'}"

    parts: list[str] = []
    for block in getattr(result, "content", []) or []:
        text = getattr(block, "text", None)
        if text is not None:
            parts.append(text)
        else:
            parts.append(f"[non-text content: {getattr(block, 'type', 'unknown')}]")

    if parts:
        return "\n".join(parts)

    # Structured-output tools may answer only in structuredContent.
    structured = getattr(result, "structuredContent", None)
    if structured:
        import json

        return json.dumps(structured, indent=2)

    return "(the tool returned no content)"
