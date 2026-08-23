# Architecture

Supervisor pattern with three separate n8n workflows. The Supervisor delegates
to each sub-agent as a callable sub-workflow ("Call n8n Workflow Tool"), so
each agent can be built, tested, and swapped independently.

```
                        ┌─────────────────────────┐
        User query ───► │   Supervisor Agent       │
                        │   LLM: local Ollama      │
                        │   (routes + aggregates)  │
                        └────────────┬─────────────┘
                                     │  Call n8n Workflow Tool
                 ┌───────────────────┴───────────────────┐
                 ▼                                        ▼
     ┌───────────────────────┐               ┌────────────────────────┐
     │  DB Sub-Agent          │               │  Research Sub-Agent     │
     │  LLM: OpenAI API       │               │  LLM: Gemini API        │
     │  Tool: Postgres Tool   │               │  Tools: Calculator,      │
     │                        │               │         Web Search       │
     └───────────────────────┘               └────────────────────────┘
```

## Workflows

| File | Workflow ID | Trigger | Role |
|---|---|---|---|
| `n8n/db-sub-agent-workflow.json` | `dbSubAgent000001` | Execute Workflow Trigger (`query`) | Turns NL data questions into read-only SQL via the Postgres Tool |
| `n8n/research-sub-agent-workflow.json` | `researchAgent001` | Execute Workflow Trigger (`query`) | Answers general knowledge / calculation questions via Calculator + Web Search |
| `n8n/supervisor-agent-workflow.json` | `supervisorAgnt01` | Chat Trigger | Routes to the two sub-agents and composes the final answer |

The workflow IDs are **fixed in the JSON files**, and the Supervisor's two
`Call n8n Workflow Tool` nodes reference those exact IDs. Import the sub-agents
before the Supervisor and the references resolve by themselves — there is
nothing to re-select in the UI.

## Import

`n8n/` and `credentials/` are mounted read-only in the n8n container, so the
whole setup is three commands:

```bash
docker compose exec n8n n8n import:credentials --input=/credentials/local-credentials.json
docker compose exec n8n n8n import:workflow --separate --input=/workflows
docker compose exec n8n n8n publish:workflow --id=dbSubAgent000001
docker compose exec n8n n8n publish:workflow --id=researchAgent001
docker compose restart n8n
```

Or import each workflow through the n8n UI ("Import from File"), sub-agents
first, and add the credentials by hand.

### Why the container CLI and not `workflow_manager.py`

The course ships a deployment helper at
`3_N8N/00_N8N-API/workflow_manager.py` (`uv run workflow_manager.py import <folder>`),
which posts workflows to the n8n REST API. It is **not** usable for this
project: its `clean_workflow_json()` keeps only `name`, `nodes`, `connections`,
`settings`, and `staticData`, dropping the top-level workflow `id`. n8n then
assigns a fresh random ID on create, so the Supervisor's `Call DB Sub-Agent`
and `Call Research Sub-Agent` nodes — which reference `dbSubAgent000001` and
`researchAgent001` — would point at IDs that no longer exist, and both would
have to be re-selected by hand in the UI.

`n8n import:workflow` preserves the IDs in the file, which is what makes the
Supervisor work on a clean import. `workflow_manager.py` is still the better
tool for **backup** (`backup ./folder`) and for bulk credential creation against
a remote instance, where its API-key auth is the point.

## Sub-agents must be active

A sub-workflow that is not active refuses to run, and the Supervisor gets back
`Workflow is not active and cannot be executed`.

The two `publish:workflow` calls above are **not optional**, even though both
sub-agent JSONs carry `"active": true`: `import:workflow` ignores that flag and
prints `Deactivating workflow "DB Sub-Agent"` on every import. The restart is
required too — the CLI cannot change the state of a running instance, and says
so.

Verify with:

```bash
docker compose exec n8n n8n list:workflow
```

The Supervisor itself stays **inactive** — testing it from the editor's chat
panel does not need activation. Activate it only when you want its chat webhook
reachable from outside the editor.

## Credentials

Two credentials are created automatically by the setup below, because their
values come from `docker-compose.yml` and contain no personal secrets:

| Credential | Type | Used by | Value |
|---|---|---|---|
| `POSTGRES (demo read-only)` | `postgres` | Postgres Tool | host `postgres`, port `5432`, db `demo`, user/password `demo_readonly` |
| `OLLAMA (local)` | `ollamaApi` | Ollama Chat Model | base URL `http://ollama:11434` |

Note the hostnames: n8n runs in its own container, so `localhost` will not
resolve — services are addressed by their compose service name.

The remaining three need your own API keys. Rather than clicking through the
UI, copy the template and fill in the three `CHANGE_ME` values — the naming
follows the course convention in `3_N8N/00_N8N-API/credentials.config.example.yml`:

```bash
cp credentials/api-credentials.example.json credentials/api-credentials.json
# edit the three CHANGE_ME values, then:
docker compose exec n8n n8n import:credentials --input=/credentials/api-credentials.json
docker compose restart n8n
```

| Credential | Type | Node | Notes |
|---|---|---|---|
| `OpenAI account` | `openAiApi` | OpenAI Chat Model (DB Sub-Agent) | Model `gpt-5-mini` |
| `Google Gemini(PaLM) Api account` | `googlePalmApi` | Google Gemini Chat Model (Research Sub-Agent) | |
| `Tavily account (header auth)` | `httpHeaderAuth` | Web Search Tool (Research Sub-Agent) | Header `Authorization`, value `Bearer <your Tavily key>` |

The credential IDs in that template are **fixed**, and the workflow JSONs
already reference those exact IDs. So importing the filled-in file binds every
node automatically — nothing to select in the UI. (This is the one caveat the
course's own API README calls out: credentials created through the REST API get
a fresh random ID and therefore do *not* bind to imported workflows. Fixing both
ends of the ID is what avoids it.)

`credentials/api-credentials.json` is git-ignored, so real keys are never
committed.

### Two node choices that are not obvious

**The Gemini model must not be `gemini-2.5-flash`.** It still appears in
`models.list`, but `generateContent` returns 404 for keys issued to new users:
`"This model models/gemini-2.5-flash is no longer available to new users."`
That surfaces in the Supervisor as an opaque
`NodeOperationError: The resource you are requesting could not be found`,
thrown by `ToolWorkflowV2` — which merely re-wraps the sub-agent's error, so the
message points at the wrong node. The workflow uses `models/gemini-3.6-flash`
(Google's named replacement), verified to work on `v1beta` including function
calling. `gemini-3-flash-preview` and `gemini-3.5-flash` also work;
`gemini-flash-latest` returned 503 under load.

**The Web Search Tool is `n8n-nodes-base.httpRequestTool`, not
`@n8n/n8n-nodes-langchain.toolHttpRequest`.** In this n8n build the langchain
HTTP tool implements only `supplyData` and has no `execute` method, while the
engine invokes tool nodes through the execute path. Using it fails at runtime
with `has a "supplyData" method but no "execute" method`, and the agent reports
that the search returned no results. The base HTTP node used as a tool
(`HttpRequestV3`) has `execute` and works — the same nodes-as-tools pattern
already used for the Postgres Tool. Its search term comes from `$fromAI()` in
the JSON body rather than `placeholderDefinitions`.

### Why Tavily is a plain HTTP tool

The course credentials template lists a `tavilyApi` credential type, which comes
from a community node. This n8n build has no Tavily node or credential type
installed (`find … -iname '*tavily*'` returns nothing), so the Web Search Tool is
an HTTP Request tool against `api.tavily.com/search` with generic header auth.
Swap it for the native node if you ever install `n8n-nodes-tavily`.

## Read-only guardrail

Enforced in two independent places, so a prompt-injection or a confused model
cannot write to the database:

1. **Prompt** — the DB Sub-Agent's system message forbids anything but `SELECT`.
2. **Database role** — `db/readonly-user.sql` grants `demo_readonly` nothing but
   `CONNECT`, `USAGE`, and `SELECT`. A `DELETE` fails with
   `permission denied for table customers` regardless of what the model emits.

## Testing

Test each sub-agent in isolation first — open it in n8n and use **Execute
Workflow** with a sample `query` — then test the Supervisor from its chat panel
with the three sample queries in `CLAUDE.md` §8:

| Query | Expected route |
|---|---|
| Which customer spent the most? | DB Sub-Agent only |
| What's 15% of 240, and what does "gross margin" mean? | Research Sub-Agent only |
| What is our total revenue, and how does it compare to a typical small e-shop? | Both — DB first, then Research |

### Verified during the build

Both paths were executed against the running stack with the real models:

```
Supervisor (llama3.1:8b)
  └─► Call DB Sub-Agent  "Which customer spent the most in total?"
        └─► OpenAI gpt-5-mini -> Postgres Tool
              SUM(quantity * price) JOIN customers/orders/products, ORDER BY total DESC
  final answer: "Emma Wilson spent 897.00."   (confirmed correct against the DB)

Research Sub-Agent (gemini-3.6-flash)
  ├─► Calculator Tool   0.15 * 240 -> 36
  └─► Web Search Tool   "gross margin definition" -> 6.7 KB, Wikipedia/Investopedia cited
```

That confirms the sub-workflow references, `$fromAI` parameter passing, the
Postgres credential, the read-only role, and both research tools end to end.

One caveat behind the model split: with llama3.1:8b driving the *DB* agent, a
harder question ("which customer spent the most?") produced
`SELECT * FROM customers` and a wrong answer. The 8B local model is adequate for
routing, which is all the Supervisor does; SQL generation is why that sub-agent
runs on a hosted model.

### Note on the OpenAI model

The DB Sub-Agent uses `gpt-5-mini`, the n8n node's own default. The gpt-5 family
are reasoning models that **reject any non-default `temperature`**, so the node
deliberately sets no temperature — attempting `temperature: 0` (as the previous
Anthropic node did) returns an API error. Determinism comes from the system
prompt instead. If SQL quality disappoints, pick a larger model from the node's
dropdown; it reads the live model list from your account.
