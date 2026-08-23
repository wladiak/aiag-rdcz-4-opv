"""Streaming HTTP transport for the local MCP server (CLAUDE.md §5).

    uv run python -m mcp_server.http_entry --port 8765

Then point the agent at it by enabling the `local_tools_http` entry in
config/mcp_servers.json (and disabling `local_tools`, or you will have every
tool registered twice under two names).

>> WHY BOTH TRANSPORTS EXIST WHEN STDIO ALREADY WORKS.
>> Three things stdio structurally cannot do:
>>
>>   1. Be SHARED. One long-running HTTP server serves the CLI, a web backend
>>      and your colleague's session at once. Each stdio client gets its own
>>      private subprocess.
>>   2. Stay WARM. A tool holding an expensive resource - a database pool, a
>>      loaded model - pays for it once at server start instead of on every
>>      client launch.
>>   3. Live somewhere ELSE. The agent can only spawn a stdio subprocess on its
>>      own machine; HTTP moves the tools to another host or container.
>>
>> "Streaming" here is the Streamable HTTP transport from the MCP spec: POST
>> for requests, with the response optionally upgraded to an SSE stream so a
>> long-running tool can push progress notifications instead of the client
>> blocking on one silent request.

>> SECURITY NOTE, and it is not theoretical: this binds 127.0.0.1 by default
>> and the tools it exposes read your database and (if configured) your Gmail.
>> Binding 0.0.0.0 publishes all of that, unauthenticated, to your whole
>> network. --host exists for putting this in a container, not for convenience.
"""

from __future__ import annotations

import argparse

from mcp_server.server import build_local_server, configure_logging

DEFAULT_HOST = "127.0.0.1"
DEFAULT_PORT = 8765
DEFAULT_PATH = "/mcp"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--host", default=DEFAULT_HOST, help="see the security note")
    parser.add_argument("--port", type=int, default=DEFAULT_PORT)
    parser.add_argument("--path", default=DEFAULT_PATH, help="MCP endpoint path")
    parser.add_argument(
        "--stateless",
        action="store_true",
        help=(
            "Handle each request independently instead of keeping a session. "
            "Needed behind a load balancer that will not pin a client to one "
            "worker; costs you server-initiated notifications."
        ),
    )
    args = parser.parse_args()

    configure_logging()
    server = build_local_server()

    print(f"[mcp_server] streaming HTTP on http://{args.host}:{args.port}{args.path}")
    server.run(
        transport="streamable-http",
        host=args.host,
        port=args.port,
        streamable_http_path=args.path,
        stateless_http=args.stateless,
    )


if __name__ == "__main__":
    main()
