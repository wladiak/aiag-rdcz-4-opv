# CLAUDE.md

Guidance for Claude (and future contributors) working in this repository.

## 1. Project Goal

Design and build a **no-code AI agent** that:
1. Works with a **database**
2. Uses **tools** (function calling)
3. Answers user queries through an **LLM**

**Platform:** [n8n](https://n8n.io) (self-hosted or n8n.cloud)
**Deliverable:** a single exported n8n workflow as a **JSON file** (`.json`), importable via n8n's "Import from File" feature.
**Working language:** English — all node names, agent prompts, system messages, table/column names, and code comments must be in English.

> Note: the original assignment also allowed LangFlow as an alternative platform. This project has settled on **n8n only** — do not build a parallel LangFlow flow unless explicitly requested again.

## 2. Architecture — Supervisor Pattern

This is a **multi-agent Supervisor architecture**, not a single flat agent.

```
                        ┌─────────────────────────┐
        User query ───► │   Supervisor Agent       │
                        │   LLM: local Ollama       │
                        │   (routes + aggregates)   │
                        └────────────┬─────────────┘
                                     │  (as Tools / Sub-workflow calls)
                 ┌───────────────────┴───────────────────┐
                 ▼                                       ▼
     ┌───────────────────────┐               ┌───────────────────────┐
     │  DB / SQL Sub-Agent    │               │  Research Sub-Agent    │
     │  LLM: Claude API       │               │  LLM: Gemini API       │
     │  Tool: Postgres Tool   │               │  Tools: Web Search,     │
     │                        │               │         Calculator      │
     └───────────────────────┘               └───────────────────────┘
```

### Supervisor
- **Node:** `AI Agent` (n8n LangChain agent node)
- **Model:** local **Ollama** (`Ollama Chat Model` node), e.g. `llama3.1:8b` or `qwen2.5:7b-instruct`
- **Role:** interprets the user's question, decides whether it needs database facts, general research, or both, delegates to the right sub-agent(s) via **"Call n8n Workflow Tool"** (or `AI Agent Tool`), and composes the final natural-language answer.
- **Does not** call external tools directly — it only orchestrates sub-agents.

### Sub-Agent 1 — DB/SQL Agent
- **Model:** Anthropic **Claude API** (`Anthropic Chat Model` node) — chosen for reliable structured/SQL generation.
- **Tool:** `Postgres Tool` (n8n native AI-agent DB tool) — executes read queries against the demo database.
- **Role:** turns natural-language data questions into safe, read-only SQL, executes them, and returns a factual answer/summary.

### Sub-Agent 2 — Research Agent
- **Model:** Google **Gemini API** (`Google Gemini Chat Model` node).
- **Tools:**
  - `Calculator Tool` (n8n built-in) — arithmetic/derived metrics.
  - `Web Search Tool` (HTTP Request to SerpAPI or Tavily) — general knowledge outside the DB.
- **Role:** handles questions that are not about the database (definitions, comparisons, calculations, external facts).

## 3. Database

**Choice:** PostgreSQL — natively supported by n8n's AI-agent `Postgres Tool`, easy to demo locally (Docker), and realistic for a business-query use case.

**Demo schema** (seed with `db/init.sql`):

```sql
CREATE TABLE customers (
    id SERIAL PRIMARY KEY,
    name TEXT NOT NULL,
    country TEXT NOT NULL
);

CREATE TABLE products (
    id SERIAL PRIMARY KEY,
    name TEXT NOT NULL,
    price NUMERIC(10,2) NOT NULL,
    category TEXT NOT NULL
);

CREATE TABLE orders (
    id SERIAL PRIMARY KEY,
    customer_id INTEGER REFERENCES customers(id),
    product_id INTEGER REFERENCES products(id),
    quantity INTEGER NOT NULL,
    order_date DATE NOT NULL
);
```

Seed with ~10–20 rows per table so demo queries ("top 3 customers by spend", "best-selling product category") return meaningful results.

**Guardrail:** the Postgres Tool must be configured/prompted for **read-only** queries (`SELECT` only). Do not grant the DB credential write/DDL permissions.

## 4. Tools Summary

| Tool | Node type | Used by | Purpose |
|---|---|---|---|
| Postgres Tool | `Postgres Tool` | DB/SQL Sub-Agent | Query the demo database |
| Calculator Tool | `Calculator Tool` | Research Sub-Agent | Math / derived metrics |
| Web Search Tool | `HTTP Request Tool` (SerpAPI/Tavily) | Research Sub-Agent | External/general knowledge |
| Sub-agent workflows | `Call n8n Workflow Tool` | Supervisor | Delegate to DB / Research agents |

Keep the tool set intentionally small — this is a demonstration, not a production system. Do not add more tools unless they clarify the Supervisor pattern.

## 5. Credentials / Environment

Configure these as n8n credentials (never hard-code keys in the JSON):

- `OLLAMA` — base URL of local Ollama instance (e.g. `http://localhost:11434`)
- `ANTHROPIC_API_KEY` — Claude API credential
- `GOOGLE_GEMINI_API_KEY` — Gemini API credential
- `POSTGRES` — host, port, db name, read-only user/password
- `SERPAPI_KEY` / `TAVILY_API_KEY` — web search credential

Before exporting the final workflow JSON for delivery, verify credentials are referenced by name only (n8n does this by default) and no secrets leak into the file.

## 6. Repository Structure

```
/
├── CLAUDE.md                          # this file
├── n8n/
│   └── supervisor-agent-workflow.json # main deliverable (exported n8n workflow)
├── db/
│   └── init.sql                       # demo schema + seed data
└── docs/
    └── architecture.md                # short write-up + diagram (optional)
```

## 7. Reference / Inspiration

Course material referenced for structure and node conventions:
`AI Kurz/AI Agents/aiag-rdcz-4/3_N8N`

This path is local to the course environment and was not accessible from this session — when working in the actual project repo, check that folder for existing n8n examples (naming conventions, credential setup, node layout) and mirror its style where reasonable, rather than inventing a new convention from scratch.

## 8. Build Checklist

- [ ] Stand up demo Postgres DB (Docker) and run `db/init.sql`
- [ ] Confirm local Ollama is running and the chosen model is pulled
- [ ] Build DB/SQL Sub-Agent workflow (Claude + Postgres Tool), test in isolation
- [ ] Build Research Sub-Agent workflow (Gemini + Calculator + Web Search), test in isolation
- [ ] Build Supervisor workflow (Ollama + Call-Workflow tools to both sub-agents)
- [ ] Test end-to-end with at least 3 sample queries:
  - one clearly DB-only ("Which customer spent the most?")
  - one clearly research-only ("What's 15% of 240, and what does that concept mean?")
  - one mixed/ambiguous, to verify routing
- [ ] Export final workflow(s) as JSON to `n8n/`
- [ ] Redact/verify no API keys are embedded in the exported JSON

## 9. Conventions

- Node names: `Supervisor Agent`, `DB Sub-Agent`, `Research Sub-Agent`, `Postgres Tool`, `Calculator Tool`, `Web Search Tool` — keep names descriptive and English.
- System prompts: short, explicit about scope (e.g., DB agent's prompt should state it only answers from the database and must not invent data).
- All demo data must be fictional — no real customer or personal data.

## 10. Notes
- there are sample workflows and agent in "/home/wladiak/AI Kurz/AI Agents/aiag-rdcz-4/3_N8N/", take inspiration from that
- there is a docker-compose.yml, adjust it as neccessary
-- in the docker compose, include also a web interface for Ollama
- deploy the n8n workflows using n8n tool