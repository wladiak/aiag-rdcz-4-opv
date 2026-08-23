"""Builds the MCP server that both transports serve (CLAUDE.md §5).

The shared half of "two thin transport adapters over the same tool registry".
stdio_entry.py and http_entry.py each call `build_local_server()` and then do
nothing but choose a transport - if you find yourself adding tool logic to
either of them, it belongs here or in mcp_server/tools/ instead.
"""

from __future__ import annotations

import logging
import os
import sys
from typing import Any

from mcp_server.registry import IMPORT_FAILURES, discover_tools


def build_local_server() -> Any:
    """Discover every tool module and return a configured MCPServer."""
    registry = discover_tools()

    for module_name, failure in IMPORT_FAILURES.items():
        # >> STDERR, NOT STDOUT. Under the stdio transport, stdout IS the
        # >> JSON-RPC channel: one stray print() there corrupts the protocol
        # >> and the client disconnects with a parse error that says nothing
        # >> about the print. Everything human-readable goes to stderr.
        print(
            f"[mcp_server] tool module {module_name!r} unavailable: {failure}",
            file=sys.stderr,
        )

    if not registry.names():
        print(
            "[mcp_server] warning: no tools registered at all - "
            "check mcp_server/tools/",
            file=sys.stderr,
        )

    return registry.build_server()


def configure_logging(level: int | None = None) -> None:
    """Send logs to stderr, for the reason above.

    >> DEFAULT WARNING, NOT INFO, AND httpx SILENCED EXPLICITLY.
    >> Under the stdio transport this server is a CHILD of the CLI, so its
    >> stderr lands in the middle of the user's conversation. At INFO, httpx
    >> logs a line per outbound request, and asking one Wikipedia question
    >> printed four URLs over the top of the answer. The agent already has a
    >> proper channel for "what am I doing" - /debug and the event bus - so
    >> library logging here is pure noise.
    >>
    >> MCP_LOG_LEVEL overrides it when you are debugging the server itself.
    """
    resolved = level
    if resolved is None:
        name = os.environ.get("MCP_LOG_LEVEL", "WARNING").upper()
        resolved = getattr(logging, name, logging.WARNING)

    logging.basicConfig(
        level=resolved,
        stream=sys.stderr,
        format="[mcp_server] %(levelname)s %(name)s: %(message)s",
    )
    # These two are chatty at INFO and never say anything the agent's own
    # event stream does not already report.
    for noisy in ("httpx", "httpcore"):
        logging.getLogger(noisy).setLevel(max(resolved, logging.WARNING))
