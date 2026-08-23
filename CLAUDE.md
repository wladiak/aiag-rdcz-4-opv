# CLAUDE.md

Guidance for Claude (and future contributors) working in this repository.

## 1. Project Goal

Build a **CLI AI agent** with **persistent memory**, implemented as a **standalone layer** on top of multiple LLM APIs — not a one-off script. The core agent logic (graph, memory, tool-calling, provider abstraction) must be cleanly separable from the CLI itself, so it can later be embedded in other applications (web backend, bot, etc.) without rewriting it.

This is a **learning project**: code must be thoroughly commented, favor clarity over cleverness, and be accompanied by real documentation — not just a working demo.

**Language:** Python, all code/comments/docs in English.
**Orchestration framework:** [LangGraph](https://github.com/langchain-ai/langgraph)

## 2. Layered Architecture

```
┌─────────────────────────────────────────────┐
│  CLI (cli/)                                   │  ← thin entry point, argument parsing, I/O
├─────────────────────────────────────────────┤
│  Agent Core (agent/)                          │  ← reusable layer, no CLI-specific code
│    - LangGraph plan-execute graph             │
│    - Memory manager                           │
│    - LLM provider abstraction                 │
│    - MCP client (tool access)                 │
├─────────────────────────────────────────────┤
│  Local MCP Server (mcp_server/)               │  ← separate process, stdio + streaming HTTP
│    - modular tool registry (calculator, ...)  │
└─────────────────────────────────────────────┘
```

**Design rule:** `agent/` must never import anything from `cli/`. Any future integration (e.g. a FastAPI wrapper) should be able to import `agent/` directly and get the same behavior as the CLI.

## 3. Agent Graph — Plan & Execute, Multi-Agent

LangGraph state machine using a **plan-execute** pattern with specialized sub-agents rather than one monolithic prompt.

```
                     ┌───────────────┐
        user input ─►│  Supervisor    │  interprets request, builds/updates the plan,
                     │  (planner)     │  decides which specialist handles each step
                     └───────┬───────┘
                             │
           ┌─────────────────┼─────────────────┐
           ▼                 ▼                 ▼
   ┌───────────────┐ ┌───────────────┐ ┌───────────────────┐
   │ Research Agent │ │   DB Agent     │ │  (extensible: more  │
   │ web/wikipedia/  │ │  db + wolfram  │ │  specialists can be │
   │ wolfram alpha   │ │  alpha tools   │ │  added as graph      │
   └───────┬───────┘ └───────┬───────┘ │  nodes)               │
           │                 │         └───────────┬───────────┘
           └─────────────────┴─────────────────────┘
                             ▼
                    ┌───────────────────┐
                    │ Presenter / Writer │  synthesizes all step results
                    │ agent               │  into the final user-facing answer
                    └───────────────────┘
```

- **Supervisor:** owns the plan (list of steps), routes each step to the right specialist, decides when the plan is complete or needs revision (re-planning loop).
- **Research Agent:** web search (Tavily), Wikipedia — for external/general knowledge.
- **DB Agent:** database queries, Wolfram Alpha — for structured/factual/computational lookups.
- **Presenter/Writer Agent:** takes the accumulated step outputs and produces one coherent final answer — the only agent that talks "to the user".
- Each specialist agent is its own LangGraph node with its own system prompt and its own restricted tool set (via MCP) — do not give every agent every tool.
- Keep the graph genuinely extensible: adding a new specialist should mean adding a new node + edge, not restructuring the graph.

## 4. Memory

The agent must have memory, exposed through the Agent Core so any host application (CLI or otherwise) gets it "for free":

- **Short-term / working memory:** conversation state within a LangGraph thread (checkpointer).
- **Long-term memory:** persisted across CLI sessions — a simple local store (e.g. SQLite or a JSON-backed store to start; keep the interface abstract so the backend can be swapped later, e.g. for a vector store).
- Memory interface should live in `agent/memory/` behind a small abstract class (`BaseMemoryStore`), so switching persistence backend doesn't touch the graph code.

## 5. Local MCP Server

A separate, self-contained local MCP server (`mcp_server/`) exposing tools to the agent.

- **Transports:** must support **both** `stdio` and **streaming HTTP** — implement as two thin transport adapters over the same tool registry, not two separate servers.
- **Modularity:** tools live as individual modules (e.g. `mcp_server/tools/calculator.py`), auto-registered into a tool registry. Adding a new tool = adding one file, not editing a central dispatcher.
- **Starting tool set:** `calculator` (simple arithmetic). The list is expected to grow — design the registry accordingly from the start.

## 6. Tools (via MCP)

All tools the agent uses — including the local server above — are accessed **exclusively through MCP**, so the agent core never talks to a tool API directly.

| Tool | Notes |
|---|---|
| `database` | read access to a demo DB (choose an engine and schema suited for demoing the DB Agent, e.g. a small PostgreSQL/SQLite dataset with a few related tables) |
| `websearch` | Tavily API |
| `wikipedia` | Wikipedia search/lookup |
| `gmail` | Gmail API (read/compose — scope carefully, see §8) |
| `wolfram_alpha` | Wolfram Alpha API |
| `local_mcp` | this repo's own MCP server (§5), e.g. `calculator` |

**MCP connections config:** all MCP server endpoints (command for stdio servers, URL for HTTP servers, auth if needed) are declared in a single JSON file, e.g. `config/mcp_servers.json`:

```json
{
  "servers": [
    { "name": "local_tools", "transport": "stdio", "command": "python -m mcp_server.stdio_entry" },
    { "name": "local_tools_http", "transport": "http", "url": "http://localhost:8765/mcp" },
    { "name": "database", "transport": "stdio", "command": "..." },
    { "name": "websearch", "transport": "http", "url": "...", "api_key_env": "TAVILY_API_KEY" }
  ]
}
```

The agent reads this file at startup and connects to whichever servers are listed — no server list hard-coded in Python.

## 7. LLM Providers

Which LLM APIs are available is data, not code — declared in `config/llm_providers.json`, so providers can be added/removed/swapped without touching agent logic.

| Provider | Notes |
|---|---|
| **OpenAI API** | standard chat completion |
| **Gemini API** | Google Generative AI |
| **Local Ollama** | already running locally via Docker Compose (container `demo-ollama`, image `ollama/ollama:latest`). Port `11434` is published as `127.0.0.1:11434:11434`, so from this host use base URL `http://localhost:11434`. Model already pulled: `llama3.1:8b`. GPU passthrough is currently **commented out** in that compose file (CPU-only for now) — the NVIDIA GPU is available but only actively used by the Hugging Face module (§7.1) unless that compose file is edited to enable the `nvidia` device reservation for Ollama too. There's also an Open WebUI at `http://localhost:3000` for manually sanity-checking a model before wiring it into the agent. |
| **Hugging Face (local)** | see §7.1 |

Example shape of `config/llm_providers.json`:

```json
{
  "providers": {
    "openai": { "enabled": true, "api_key_env": "OPENAI_API_KEY", "default_model": "gpt-4.1" },
    "gemini": { "enabled": true, "api_key_env": "GEMINI_API_KEY", "default_model": "gemini-1.5-pro" },
    "ollama": { "enabled": true, "base_url": "http://localhost:11434", "default_model": "llama3.1:8b" },
    "huggingface": { "enabled": true, "default_model": "meta-llama/Meta-Llama-3-8B-Instruct" }
  }
}
```

Provider selection per agent node (supervisor / research / db / presenter) should also be configurable, not hard-coded — different specialists can reasonably use different providers.

### 7.1 Hugging Face local-inference module

A dedicated module (`agent/llm/huggingface_local.py`) that:
- Downloads a model by name from the Hugging Face Hub (respecting cache dir conventions, `HF_TOKEN` if the model is gated).
- Loads it into **GPU VRAM** (an NVIDIA GPU with **24GB VRAM** is available) — use appropriate quantization/dtype (e.g. bf16/fp16, or 4/8-bit via `bitsandbytes` for larger models) so common instruct models fit comfortably.
- Exposes the same generation interface as the other providers, so it's a drop-in choice in `llm_providers.json`.
- Include a comment/README note on how to pick model size vs. available VRAM, since this is the module most likely to need tuning per machine.

## 8. Configuration & Credentials

- **No credentials in code, ever.** All API keys/tokens are read from environment variables (or a local `.env`, gitignored) referenced by name from the JSON configs (`api_key_env` pattern shown above).
- Ship a `config/*.example.json` alongside each real config, and a `.env.example` listing required variable names with empty values.
- `gmail` tool requires OAuth — store the OAuth client config and token cache outside the repo (path configurable), never commit them.
- Add all secret-bearing files to `.gitignore` explicitly (`.env`, `config/mcp_servers.json`, `config/llm_providers.json` if they end up containing literal secrets instead of env references — prefer the env-reference pattern precisely to avoid this).

### 8.1 First-run setup wizard

The project ships with **empty configuration** — `config/llm_providers.json` and `.env` do not exist until the user creates them. On first launch (i.e. `cli/main.py` detects the config files are missing or incomplete), the CLI must run an **interactive setup wizard** before entering the normal chat loop:

- For each agent role (Supervisor, Research, DB, Presenter/Writer), ask the user which configured LLM provider it should use.
- For each provider the user selects, prompt for the required credentials (API key, or for Ollama/Hugging Face confirm the local endpoint/model instead) and write them to `.env` — never to a committed file.
- Persist the resulting provider/role mapping into `config/llm_providers.json`.
- At the end, write out a fully populated config so subsequent launches skip the wizard.
- The wizard must be re-runnable at any time via `/config` (see §11.1) without restarting the CLI.
- Keep the wizard logic in `agent/` (e.g. `agent/setup/wizard.py`), not `cli/`, per the layering rule in §2 — the CLI just invokes it.

## 9. Repository Structure

```
/
├── CLAUDE.md
├── cli/
│   ├── main.py                     # CLI entry point, slash-command dispatch (§11)
│   └── commands/                   # one module per slash command
│       ├── config_cmd.py
│       ├── usage_cmd.py
│       ├── tools_cmd.py
│       └── debug_cmd.py
├── agent/
│   ├── graph/                      # LangGraph plan-execute graph, one file per node
│   │   ├── supervisor.py
│   │   ├── research_agent.py
│   │   ├── db_agent.py
│   │   ├── presenter_agent.py
│   │   └── build_graph.py
│   ├── memory/
│   │   ├── base.py                 # BaseMemoryStore interface
│   │   └── sqlite_store.py
│   ├── llm/
│   │   ├── provider_registry.py    # reads config/llm_providers.json
│   │   ├── openai_provider.py
│   │   ├── gemini_provider.py
│   │   ├── ollama_provider.py
│   │   └── huggingface_local.py
│   ├── mcp_client/
│   │   └── client.py               # reads config/mcp_servers.json, connects to all
│   ├── setup/
│   │   └── wizard.py                # interactive first-run / `/config` wizard (§8.1)
│   └── monitoring/
│       └── usage_tracker.py         # per-agent token usage tracking (§11.1 `/usage`)
├── mcp_server/
│   ├── stdio_entry.py
│   ├── http_entry.py                # streaming HTTP transport
│   ├── registry.py                  # modular tool auto-registration
│   └── tools/
│       └── calculator.py
├── config/
│   ├── llm_providers.example.json
│   └── mcp_servers.example.json
├── docs/
│   ├── architecture.md
│   ├── memory.md
│   ├── mcp_server.md
│   └── setup.md
├── .env.example
└── .gitignore
```

## 10. Documentation

Required, not optional, given this is a learning project:
- `docs/architecture.md` — the graph diagram (as in §3), the layering rationale (§2), and how a step flows from user input to final answer.
- `docs/memory.md` — what's stored short-term vs. long-term, and how to swap the memory backend.
- `docs/mcp_server.md` — how to run the local server in both transport modes, and how to add a new tool module.
- `docs/setup.md` — required env vars, config files to copy from `.example`, and how to point at the existing local Ollama instance.
- Inline code comments should explain **why**, not just restate what the code does — this repo is meant to be read and learned from, including by the person building it.

## 11. CLI Slash Commands

The CLI supports `/`-prefixed commands, entered at the normal chat prompt. Typing `/` alone (or an unrecognized `/command`) shows a help listing of everything below with a one-line description each.

| Command | Behavior |
|---|---|
| `/config` | Re-runs the setup wizard (§8.1) — lets the user change which LLM provider each agent role uses and update stored credentials, without restarting the process. |
| `/exit` | Ends the CLI agent session cleanly (flush memory/usage state before exit). |
| `/usage` | Shows token usage **per agent** (Supervisor, Research, DB, Presenter/Writer — and per provider) for the current session, backed by the usage-tracking system below. |
| `/tools` | Lists all tools currently available to the agent, grouped by MCP server (§6), including which specialist agent(s) each tool is scoped to. |
| `/debug` | Toggles a verbose debug mode: while on, the CLI prints each step the agent takes in real time — tool calls (with arguments), which LLM/provider is invoked, and intermediate plan/routing decisions. |

Implement each command as its own module under `cli/commands/`, registered in a small command table in `cli/main.py` — adding a new slash command later should not require touching existing ones.

### 11.1 Token usage monitoring

`/usage` requires an actual tracking system, not a stub:

- Every LLM call made through `agent/llm/provider_registry.py` must record prompt/completion token counts (most provider SDKs return this in the response; for providers that don't, estimate with a tokenizer and note it's an estimate).
- Record usage keyed by **agent role** (Supervisor/Research/DB/Presenter) and by **provider**, so `/usage` can break it down both ways.
- Keep this in `agent/monitoring/usage_tracker.py`, updated in-memory during a session and optionally persisted (e.g. appended to the long-term memory store, §4) so usage can be reviewed across sessions later, not just the current one.
- `/debug` and `/usage` are related but distinct: `/debug` is a live, verbose trace of *what the agent is doing right now*; `/usage` is an aggregated, at-a-glance token/cost summary. Don't conflate the two into one mechanism.

## 12. Reference / Inspiration

Review `/home/wladiak/AI Kurz/AI Agents/aiag-rdcz-4` for script samples and for existing conventions (naming, config style, prior agent patterns) before inventing new ones.

## 13. Build Checklist

- [x] Scaffold repo structure (§9), add `.gitignore` and `.example` config files
- [x] Implement `BaseMemoryStore` + SQLite-backed implementation
- [x] Implement LLM provider registry + OpenAI, Gemini, Ollama providers (config-driven)
- [x] Implement Hugging Face local-inference module, test with a small model first before a large one
- [x] Implement local MCP server: registry + `calculator` tool, both stdio and HTTP-streaming entry points
- [x] Implement MCP client in `agent/mcp_client/` reading `config/mcp_servers.json`
- [x] Wire up remaining MCP tools one at a time: database → websearch (Tavily) → wikipedia → wolfram alpha → gmail
      *(wolfram + gmail are implemented and self-registering, but stay hidden until
      `WOLFRAM_APP_ID` / the Gmail OAuth token exist — see `/tools` for the live status)*
- [x] Build LangGraph plan-execute graph: Supervisor → Research/DB specialists → Presenter
- [x] Implement first-run setup wizard (§8.1): detect empty config, prompt for provider-per-role and credentials, persist to `.env`/`config/llm_providers.json`
- [x] Implement token usage tracker (§11.1) hooked into every LLM call site
- [x] Implement CLI slash commands (§11): `/config`, `/exit`, `/usage`, `/tools`, `/debug`, plus the bare-`/` help listing
- [x] Wire the CLI (`cli/main.py`) to the agent core, verify `agent/` has zero CLI imports
- [x] End-to-end test: one query needing research, one needing DB, one needing both, one needing the calculator via local MCP
- [x] Write `docs/*` per §10
- [x] Final pass: confirm no literal secrets anywhere in the repo (`git grep` for suspicious strings before first commit)

## 14. Conventions

- Every module gets a top-of-file docstring explaining its role in the architecture.
- Prefer explicit, verbose code over clever one-liners — this is for learning, not code golf.
- Keep specialist agents' system prompts in separate `.txt`/`.md` files under each node's folder, not inlined as Python string literals, so they're easy to read/edit independently of code.
- Config JSON files are the single source of truth for "what providers/tools exist" — the graph code should ask the registries, never hard-code a provider or tool name in agent logic.