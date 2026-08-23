"""stdio transport for the local MCP server (CLAUDE.md §5).

    uv run python -m mcp_server.stdio_entry

You will rarely run this by hand - it is what config/mcp_servers.json launches
as a subprocess:

    { "name": "local_tools", "transport": "stdio",
      "command": ["python", "-m", "mcp_server.stdio_entry"] }

>> WHEN TO PREFER STDIO OVER HTTP.
>> stdio is the default for a reason: the client OWNS the server process, so
>> there is nothing to start beforehand, nothing left running afterwards, no
>> port to collide, and no network surface at all - the pipe is only reachable
>> by the parent process. Lifetime and permissions come free from the OS.
>>
>> Its limits are the flip side of the same property: one server per client
>> (no sharing between the CLI and a second app), and the server dies with the
>> client, so nothing can be kept warm across runs. That is when you switch to
>> http_entry.py.
"""

from __future__ import annotations

from mcp_server.server import build_local_server, configure_logging


def main() -> None:
    configure_logging()
    server = build_local_server()
    # run() handles the asyncio loop and the stdin/stdout framing.
    server.run(transport="stdio")


if __name__ == "__main__":
    main()
