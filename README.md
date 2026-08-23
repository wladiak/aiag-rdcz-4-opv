# CLI AI agent with persistent memory

A command-line AI agent built as a **reusable core** rather than a script: a
LangGraph plan-execute multi-agent system, long-term memory that survives
restarts, provider-agnostic LLM access, and all tool use routed through MCP.

This is a learning project. The code is heavily commented, and the comments
explain *why* — including the bugs that shaped the design.

```
› How many orders did Czech customers place, and what percentage is that?

Customers from the Czech Republic placed 7 orders, which is 35% of all orders.
```
```
> tell me about invasion of Czechoslovakia 1968

The Warsaw Pact invasion of Czechoslovakia occurred on 20–21 August 1968, involving the 
Soviet Union, Poland, Bulgaria, and Hungary. The invasion aimed to halt Alexander Dubček's 
Prague Spring liberalization reforms and reinforce the authoritarian faction of the Communist
Party of Czechoslovakia. About 250,000 Warsaw Pact troops (later rising to 500,000), with 
thousands of tanks and hundreds of aircraft, participated in Operation Danube. Romania and 
Albania refused to participate, and East German troops were mostly held back due to concerns 
about public perception. The invasion resulted in 137 Czechoslovak deaths and 500 serious 
injuries. The event caused widespread and divided reactions, including condemnation from some
communist and Western countries, and led to significant shifts in international relations and
communist party dynamics.
```
---

## Quick start

```bash
uv sync
uv run agent          # the setup wizard runs on first launch
```

That is the whole install. The wizard asks which LLM providers you have,
prompts for keys (written to a gitignored `.env`), and asks which provider
should drive each agent role.

**No API keys?** Answer "no" to the hosted providers and "yes" to Ollama — a
local `llama3.1:8b` runs the whole agent, planning and tool calling included.
Note that if Ollama is on CPU rather than GPU, a single turn is five or six
inferences and takes minutes; run with `--debug` so you can see it working.
Everything degrades rather than failing: tools whose credentials or services
are missing are simply not offered, and `/tools` says why.

Optional, for the demo database:

```bash
uv run python scripts/setup_database.py
```

Full instructions: **[docs/setup.md](docs/setup.md)**.

---

## What it does

```
                     ┌───────────────┐
        user input ─►│  Supervisor    │◄─────────────┐
                     │  (planner)     │              │
                     └───────┬───────┘              │
              ┌──────────────┴──────────────┐       │
              ▼                             ▼       │
      ┌──────────────┐              ┌──────────────┐│
      │  Research    │              │      DB      ││
      │ web·wikipedia│              │ sql·wolfram· ││
      │              │              │  calculator  ││
      └──────┬───────┘              └──────┬───────┘│
             └─────────────────────────────┴────────┘
                             │ plan complete
                             ▼
                    ┌───────────────────┐
                    │ Presenter / Writer │──► answer
                    └───────────────────┘
```

The **Supervisor** breaks a request into steps and assigns each to a
specialist. Each **specialist** runs its own agent loop with its own restricted
tool set, so its search noise never reaches the main context. The
**Presenter** is the only node that writes to the user, and it has no tools —
so anything it states was actually looked up.

When the plan turns out to be incomplete, the supervisor revises it. Asked
*"what is the population of Prague, and how many customers do we have?"* it
initially planned one step, noticed at review that half the question had no
finding behind it, and added the second.

---

## Layers

| | |
|---|---|
| `cli/` | REPL, slash commands, rendering — thin, replaceable |
| `agent/` | The reusable core: graph, memory, providers, MCP client |
| `mcp_server/` | This repo's own MCP server, a separate process |

`agent/` never imports `cli/` and never prints. Anything that needs to talk to
a human is injected by the host. That is what makes the core embeddable:

```python
from agent import Agent

agent = Agent(thread_id="user-42")
await agent.start()
reply = await agent.ask("how many Czech customers do we have?")
await agent.close()
```

`uv run python scripts/check_layering.py` enforces it.

---

## Features

**Multi-agent plan-execute graph** — LangGraph. Routing is a dictionary lookup
on the plan, not an LLM call; the model is used only for planning, reviewing
and writing. Adding a specialist is a prompt file plus two lines.

**Persistent memory** — two kinds, kept apart. Conversation state per thread
(LangGraph checkpointer) and durable facts about you (`BaseMemoryStore`, SQLite
today, swappable for a vector store without touching the graph). Facts are
extracted automatically after each turn, and `/memory` lets you read or correct
them.

**Provider-agnostic LLMs** — OpenAI, Gemini, Ollama and local Hugging Face on
the GPU, declared in JSON. Each agent role can use a different one.

**Everything through MCP** — a hybrid topology: this repo's server for tools
needing local code or credentials (calculator, read-only SQL, Wikipedia,
Wolfram, Gmail), and remote servers for vendors that publish one (Tavily). Both
stdio and streaming HTTP transports over one registry.

**Real token accounting** — every LLM call is metered at a single choke point,
broken down by agent role and by provider, with cost when pricing is
configured. Estimated counts are labelled as estimates, never silently mixed
in.

**A live trace** — `/debug` prints each plan, routing decision, provider call
and tool call with arguments, as it happens. Instrumentation is always on; the
toggle only attaches a renderer, because the run you want to inspect is usually
the one that already went wrong.

---

## Commands

| | |
|---|---|
| `/` | List commands |
| `/config` | Re-run the setup wizard |
| `/tools` | Tools by MCP server and agent scope — and what is missing, and why |
| `/usage` | Tokens per agent role and per provider (`--all` for past sessions) |
| `/memory` | Show, forget or clear what the agent remembers about you |
| `/debug` | Toggle the live step-by-step trace |
| `/exit` | Flush usage, stop tool servers, quit |

```bash
uv run agent --thread research           # a separate conversation
uv run agent -q "how many customers?"    # one-shot, scriptable
uv run agent --debug                     # start with the trace on
```

---

## Documentation

| | |
|---|---|
| [docs/architecture.md](docs/architecture.md) | The graph, the layering, how one turn flows end to end |
| [docs/memory.md](docs/memory.md) | Short-term vs long-term, and how to swap the backend |
| [docs/mcp_server.md](docs/mcp_server.md) | Both transports, and how to add a tool |
| [docs/setup.md](docs/setup.md) | Env vars, configs, Ollama, the demo database, troubleshooting |

---

## Verifying

```bash
uv run python scripts/check_layering.py    # architecture rule — free
uv run python scripts/setup_database.py    # DB + proves read-only — free
uv run python scripts/smoke_test.py        # 4 real questions — costs tokens
```

---

## Security notes

* No credential is ever stored in a committed file. JSON configs name an
  environment variable; the value lives in a gitignored `.env` (mode `0600`).
* The database account has `SELECT` only, and `setup_database.py` *proves* it
  by attempting an `INSERT` and requiring it to fail.
* Gmail is scoped to read + **draft**. The agent cannot send email.
* The calculator evaluates an allowlisted AST, never `eval()`.
* The HTTP tool server binds `127.0.0.1`.
