# The local MCP server

`mcp_server/` is a self-contained MCP server, running as its **own process**,
that exposes this project's local tools. The agent reaches every tool — this
server's and everyone else's — exclusively through MCP.

```
mcp_server/
├── registry.py       @mcp_tool decorator + auto-discovery
├── server.py         builds the MCPServer both transports serve
├── stdio_entry.py    transport 1: stdio
├── http_entry.py     transport 2: streaming HTTP
└── tools/
    ├── calculator.py
    ├── database.py
    ├── wikipedia.py
    ├── wolfram.py
    └── gmail.py
```

---

## Running it

### stdio (the default)

You will rarely start this by hand — `config/mcp_servers.json` launches it as a
subprocess:

```json
{ "name": "local_tools", "transport": "stdio",
  "command": ["python", "-m", "mcp_server.stdio_entry"] }
```

To run it manually (it will wait for JSON-RPC on stdin):

```bash
uv run python -m mcp_server.stdio_entry
```

**Prefer stdio when** you want zero setup. The client owns the process: nothing
to start beforehand, nothing left running afterwards, no port to collide, and
no network surface at all — the pipe is reachable only by the parent process.
Lifetime and permissions come free from the OS.

### Streaming HTTP

```bash
uv run python -m mcp_server.http_entry --port 8765
```

Then in `config/mcp_servers.json`, enable `local_tools_http` and **disable**
`local_tools` — otherwise every tool is registered twice under two servers.

**Switch to HTTP when** you need something stdio structurally cannot do:

1. **Sharing.** One long-running server serves the CLI, a web backend and a
   colleague's session at once. Each stdio client gets its own private
   subprocess.
2. **Staying warm.** A tool holding an expensive resource — a database pool, a
   loaded model — pays for it once at server start rather than on every client
   launch.
3. **Living elsewhere.** The agent can only spawn a stdio subprocess on its own
   machine; HTTP moves the tools to another host or container.

"Streaming" is the Streamable HTTP transport from the MCP spec: POST for
requests, with the response optionally upgraded to an SSE stream so a
long-running tool can push progress instead of the client blocking silently.

> **Security.** It binds `127.0.0.1` by default, and the tools it exposes read
> your database and (if configured) your Gmail. `--host 0.0.0.0` publishes all
> of that, unauthenticated, to your whole network. That flag exists for
> containers, not convenience.

### Both transports, one registry

`stdio_entry.py` and `http_entry.py` are each about ten lines. Both call
`build_local_server()`, and neither contains tool logic. That is the point of
having a registry rather than decorating a server object directly: binding a
tool to one server instance at import time means a second transport needs a
second import pass, and the two can silently drift.

---

## Adding a tool

**One file. Nothing else is edited.**

Create `mcp_server/tools/weather.py`:

```python
"""Current weather (CLAUDE.md §6)."""

from __future__ import annotations

import os

import httpx

from mcp_server.registry import mcp_tool


def _requires_key() -> str | None:
    if not os.environ.get("WEATHER_API_KEY", "").strip():
        return "WEATHER_API_KEY is not set"
    return None


@mcp_tool(
    requires=_requires_key,
    description=(
        "Get the current weather for a city. Returns temperature in Celsius, "
        "conditions and wind speed. Use for current conditions only - this "
        "tool has no forecast and no history."
    ),
)
def weather(city: str) -> str:
    """Current weather for a city."""
    ...
    return "Prague: 12°C, overcast, wind 8 km/h"
```

Then scope it to a role in `config/mcp_servers.json`:

```json
"tool_roles": { "weather": ["research"] }
```

Restart the CLI. `/tools` will show it.

### What the decorator does

* Registers the function under `name` (default: the function's name).
* Derives the JSON schema from the **type hints** — so annotate every argument.
* Uses `description`, falling back to the docstring. One of them is mandatory.
* Sets MCP `readOnlyHint` / `destructiveHint` from `read_only` (default
  `True`). Hosts use these to decide what needs confirmation.
* Returns the function **unchanged** — no wrapper — so every tool stays
  directly unit-testable as plain Python:
  ```python
  from mcp_server.tools.calculator import calculator
  assert calculator("2+2") == "4"
  ```

### Descriptions are prompt text

The `description` is what the model reads to decide whether to call the tool
and what to pass. Write it for the model, not for a human reading the source:
say what it returns, give an example argument, and say when **not** to use it.

Compare the calculator's description — which names every supported function and
tells the model to prefer it over doing arithmetic itself — with what a
docstring would naturally say.

### Optional tools degrade, they do not crash

Two independent mechanisms:

* **`requires=`** — a callable returning `None` (usable) or a reason string.
  An unusable tool is **not registered at all**, and the reason goes into
  `UNAVAILABLE_TOOLS`, which `/tools` prints.
* **Import failure** — if a tool module raises on import (a missing optional
  dependency), `discover_tools()` records it in `IMPORT_FAILURES` and carries
  on. The server comes up with the tools that work.

Hiding an unconfigured tool rather than registering it and returning an error
matters more than it looks: a model cannot distinguish "this tool is broken"
from "this tool found nothing". Offer it `wolfram_alpha` with no AppID and it
will call it, read "not configured", and then apologise to the user about
Wolfram Alpha instead of answering the question.

```
Local tools not registered
  gmail_draft:   extras not installed (run: uv sync --extra gmail)
  wolfram_alpha: WOLFRAM_APP_ID is not set - get a free AppID at …
```

---

## Never print to stdout

Under stdio, **stdout is the JSON-RPC channel**. One stray `print()` corrupts
the protocol and the client disconnects with a parse error that says nothing
about the print.

Everything human-readable goes to stderr. `configure_logging()` sets that up
and defaults to `WARNING`, because at `INFO` httpx logs a line per outbound
request — and under stdio those land in the middle of the user's conversation.
Override while debugging the server itself:

```bash
MCP_LOG_LEVEL=DEBUG uv run python -m mcp_server.http_entry
```

---

## The tools that ship

| Tool | Scoped to | Needs |
|---|---|---|
| `calculator` | db | nothing |
| `database_schema` | db | `DATABASE_URL` |
| `database_query` | db | `DATABASE_URL` |
| `wikipedia_search` | research | nothing |
| `wikipedia_page` | research | nothing |
| `wolfram_alpha` | db | `WOLFRAM_APP_ID` |
| `gmail_search` / `gmail_read` / `gmail_draft` | research | `uv sync --extra gmail` + OAuth |

Two of them are worth reading as examples of a general principle.

**`calculator`** parses to an AST and evaluates against an **allowlist** of node
types rather than calling `eval()`. `eval("2+2")` is one line and is also
arbitrary code execution driven by text a model wrote. The pattern generalises
to every tool taking model-authored input: validate against what you accept,
never against what you fear.

**`database_schema`** lists the actual distinct values of low-cardinality text
columns:

```
TABLE products
    category text NOT NULL  -- values: Electronics, Furniture, Kitchen, Stationery
```

This exists because of a real wrong answer. Asked how many products are in the
electronics category, the DB agent wrote
`WHERE category = 'electronics'`, got `0`, and reported — confidently, citing
its own SQL — that there were none. Nothing errored. No prompt fixes that
reliably, because the model has no way to *know* the casing; it can only guess.
Listing the values removes the guess.

> **The principle:** when a tool knows something the model would otherwise have
> to guess, the tool should say it.

---

## Testing a server by hand

```python
import asyncio
from mcp import Client
from mcp_server.server import build_local_server

async def main():
    # In-process: no transport at all, ideal for tests.
    async with Client(build_local_server()) as client:
        print([t.name for t in (await client.list_tools()).tools])
        print((await client.call_tool("calculator", {"expression": "6*7"})).content[0].text)

asyncio.run(main())
```

Over stdio:

```python
import sys
from mcp import Client, StdioServerParameters
from mcp.client.stdio import stdio_client

params = StdioServerParameters(command=sys.executable,
                               args=["-m", "mcp_server.stdio_entry"])
async with Client(stdio_client(params)) as client:
    ...
```

Over HTTP, once `http_entry` is running:

```python
async with Client("http://127.0.0.1:8765/mcp") as client:
    ...
```

---

## Connecting to other people's servers

`config/mcp_servers.json` takes any number of servers. The shipped config is a
hybrid — our own server for tools needing local code or local credentials,
Tavily's hosted endpoint for web search:

```json
{
  "name": "tavily",
  "enabled": true,
  "transport": "http",
  "url": "https://mcp.tavily.com/mcp/?tavilyApiKey=${TAVILY_API_KEY}",
  "tool_roles": {
    "tavily_search":   ["research"],
    "tavily_extract":  ["research"],
    "tavily_crawl":    [],
    "tavily_map":      [],
    "tavily_research": []
  }
}
```

`${VAR}` anywhere in `url`, `headers` or `env` is substituted from the
environment at connect time, so secrets stay in `.env`.

An empty role list is how you keep a tool **off the menu** without editing the
server — `crawl`, `map` and `research` are slow and expensive and would tempt
the model away from a plain search.

If a server cannot be reached, the agent starts without it and `/tools` says
why. One unreachable endpoint costs you those tools and nothing else.

### A note on SDK versions

This project targets **MCP Python SDK 2.x**, where `FastMCP` became `MCPServer`
and there is a unified `Client`. Two consequences worth knowing:

* `langchain-mcp-adapters` does not work with 2.x (it imports
  `mcp.shared.context.RequestContext`, removed in 2.0). The MCP→LangChain
  adapter is therefore written by hand in `agent/mcp_client/client.py` — about
  a hundred lines, and arguably clearer for a project whose point is to show
  how the parts connect.
* Tool objects expose **snake_case** attributes with camelCase wire aliases:
  `tool.input_schema`, not `tool.inputSchema`. Every 1.x example online uses
  the latter, which raises `AttributeError` here.
