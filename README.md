# aiag-rdcz-4-opv

No-code AI agent built in n8n using a multi-agent Supervisor pattern: a local
Ollama-driven Supervisor routes questions to an OpenAI-powered DB/SQL Sub-Agent
(Postgres) and a Gemini-powered Research Sub-Agent (Calculator + Web Search).

See `CLAUDE.md` for the full design spec and `docs/architecture.md` for the
diagram and import instructions.

## Quick start

Requires Docker Desktop (on Windows: the WSL2 backend). The compose file runs
the whole stack — n8n, Postgres, Ollama, and Open WebUI — so nothing needs
installing on the host, and nothing is exposed off it.

1. `docker compose up -d` — starts all services, seeds Postgres from
   `db/init.sql`, and pulls the `llama3.1:8b`
   model. The first run downloads ~5 GB of model, so give it a few minutes:

   ```bash
   docker compose logs -f ollama-pull
   ```

2. Open n8n at <http://localhost:5678> and create the owner account.
3. Import the credentials and workflows, then activate the two sub-agents:

   ```bash
   docker compose exec n8n n8n import:credentials --input=/credentials/local-credentials.json
   docker compose exec n8n n8n import:workflow --separate --input=/workflows
   docker compose exec n8n n8n publish:workflow --id=dbSubAgent000001
   docker compose exec n8n n8n publish:workflow --id=researchAgent001
   docker compose restart n8n
   ```

   That covers the two credentials with no secrets in them — Postgres
   (`postgres:5432`, db `demo`, read-only user `demo_readonly`) and Ollama
   (`http://ollama:11434`). Inside the containers services are reached by
   service name, so `localhost` will not work.

4. Add your own API keys — copy the template, fill in the three `CHANGE_ME`
   values (OpenAI, Google Gemini, Tavily), and import it:

   ```bash
   cp credentials/api-credentials.example.json credentials/api-credentials.json
   docker compose exec n8n n8n import:credentials --input=/credentials/api-credentials.json
   docker compose restart n8n
   ```

   The credential IDs are fixed and already referenced by the workflow nodes,
   so this binds everything — there is nothing to select in the UI. The
   filled-in file is git-ignored.
5. Open the Supervisor workflow's chat panel and try the three sample
   queries from `CLAUDE.md` §8.

Other UIs the stack exposes:

| Service | URL |
|---|---|
| n8n editor | <http://localhost:5678> |
| Open WebUI (chat with the local Ollama models) | <http://localhost:3000> |
| Postgres | `localhost:5432`, db `demo` |

To stop: `docker compose down`. To also wipe the database, n8n credentials,
and downloaded model: `docker compose down -v`.

## Everything runs locally

Every published port is bound to `127.0.0.1`, so the stack is reachable from
this machine only — nothing is exposed to the LAN or the internet:

| Service | URL | Binding |
|---|---|---|
| n8n editor | <http://localhost:5678> | `127.0.0.1:5678` |
| Open WebUI | <http://localhost:3000> | `127.0.0.1:3000` |
| Ollama API | <http://localhost:11434> | `127.0.0.1:11434` |
| Postgres | `localhost:5432` | `127.0.0.1:5432` |

The only outbound traffic is from the sub-agents to the APIs they need —
OpenAI, Google Gemini, and Tavily. The Supervisor's LLM is local Ollama, and
the database never leaves the machine.

There is deliberately **no ingress**: no tunnel, no reverse proxy, no public
hostname. n8n webhooks (including the Supervisor's chat trigger) are
unauthenticated by design, so they must not be reachable from outside. Test the
Supervisor from the chat panel inside the n8n editor.


## Importing workflows from the CLI

`n8n/` is mounted read-only at `/workflows` in the n8n container, so the
workflows can be imported without the browser:

```bash
docker compose exec n8n n8n import:workflow --separate --input=/workflows
```

The workflow IDs are fixed in the JSON files and the Supervisor references the
sub-agents by those IDs, so nothing needs re-selecting in the UI afterwards.
The sub-agents do have to be activated — see step 3 above.

## Repository structure

```
/
├── CLAUDE.md                              # design spec
├── docker-compose.yml                     # full stack: n8n + Postgres + Ollama + Open WebUI
├── credentials/
│   ├── local-credentials.json         # Postgres + Ollama creds (no secrets)
│   └── api-credentials.example.json   # template for OpenAI / Gemini / Tavily keys
├── n8n/
│   ├── db-sub-agent-workflow.json         # OpenAI + Postgres Tool
│   ├── research-sub-agent-workflow.json   # Gemini + Calculator + Web Search
│   └── supervisor-agent-workflow.json     # Ollama + Call-Workflow tools (main deliverable)
├── db/
│   ├── init.sql                           # demo schema + seed data
│   └── readonly-user.sql                  # read-only role for the Postgres Tool
└── docs/
    └── architecture.md                    # diagram + import/testing instructions
```
