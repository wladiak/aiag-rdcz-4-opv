# Setup

From a fresh clone to a working agent.

---

## 1. Requirements

* **Python 3.12** and [`uv`](https://docs.astral.sh/uv/)
* **At least one LLM provider** — an OpenAI or Gemini key, or a local Ollama
* Optional: Docker, for the demo PostgreSQL database
* Optional: an NVIDIA GPU, for the local Hugging Face provider

```bash
uv sync                          # core dependencies
uv sync --extra huggingface      # + torch, transformers, bitsandbytes (~3 GB)
uv sync --extra gmail            # + Google API client
```

---

## 2. First run

The repo ships with **no configuration**: neither `.env` nor
`config/llm_providers.json` exists. Just start it —

```bash
uv run agent
```

— and the setup wizard runs automatically. It asks which providers you have,
prompts for each key (hidden input), writes them to `.env`, and asks which
provider should drive each of the four agent roles.

Re-run it any time, without restarting:

```
/config
```

Or non-interactively from the shell:

```bash
uv run agent --setup     # run the wizard and exit
```

If you would rather write the files yourself:

```bash
cp .env.example .env
cp config/llm_providers.example.json config/llm_providers.json
cp config/mcp_servers.example.json  config/mcp_servers.json
```

---

## 3. Environment variables

All optional. The agent starts with whatever is configured and tells you what
is missing rather than refusing to run.

| Variable | For | Where to get it |
|---|---|---|
| `OPENAI_API_KEY` | OpenAI provider | platform.openai.com |
| `GEMINI_API_KEY` | Gemini provider | aistudio.google.com |
| `HF_TOKEN` | **Gated** Hugging Face repos only | huggingface.co/settings/tokens |
| `TAVILY_API_KEY` | Web search | tavily.com |
| `WOLFRAM_APP_ID` | Wolfram Alpha tool | developer.wolframalpha.com |
| `DATABASE_URL` | Demo database | see below |
| `GMAIL_CLIENT_SECRET_PATH` | Gmail tool | Google Cloud Console |
| `GMAIL_TOKEN_PATH` | Gmail tool | written by the authorize script |
| `MCP_LOG_LEVEL` | Debugging the tool server | `DEBUG` / `INFO` / `WARNING` |

`.env` is gitignored, written with mode `0600`, and a variable already set in
the real environment always wins over the file — so
`OPENAI_API_KEY=… uv run agent` works for a one-off.

---

## 4. Providers

### The local Ollama instance

The course already runs one in Docker (`demo-ollama`, port `11434`, with
`llama3.1:8b` pulled). No key needed:

```json
"ollama": {
  "enabled": true,
  "type": "ollama",
  "base_url": "http://localhost:11434",
  "default_model": "llama3.1:8b",
  "options": { "num_ctx": 16384 }
}
```

Check it is up before wiring it in:

```bash
curl http://localhost:11434/api/tags
docker start demo-ollama            # if it is not
```

There is an Open WebUI at `http://localhost:3000` for sanity-checking a model
by hand.

**Set `num_ctx`.** Ollama defaults to a small context window regardless of what
the model supports (`llama3.1:8b` advertises 131k), and a plan-execute run with
tool results attached overruns it easily. The symptom is not an error — it is
the model "forgetting" its earliest instructions.

> **Expect it to be slow if Ollama is running on CPU.** The course's
> `demo-ollama` compose file has GPU passthrough **commented out**. A full
> plan-execute turn is five or six model calls (plan → specialist → tool →
> specialist → review → present), so on CPU a question as small as
> *"what is 17 times 23?"* measured **4m53s** end to end on this hardware —
> correct answer, correct routing, just very slow.
>
> It is not broken; it is six CPU inferences. Options, cheapest first:
> * Uncomment the `nvidia` device reservation in that compose file and restart
>   the container — the same run drops to seconds.
> * Point some roles at a hosted provider; `supervisor` and `presenter` make
>   the most calls.
> * Use a smaller model (`ollama pull llama3.2:3b`) for the specialists.
>
> Run with `--debug` while you wait: seeing each step appear makes the
> difference between "it hung" and "it is working through the plan".

The provider probes `/api/tags` once at startup, so "container stopped" and
"model never pulled" surface as a clear message instead of a mid-run
`ConnectError`.

### Per-role providers

Different specialists can use different providers — that is the point of the
`roles` block:

```json
"roles": {
  "supervisor": { "provider": "openai" },
  "research":   { "provider": "openai", "model": "gpt-4.1-mini" },
  "db":         { "provider": "openai", "model": "gpt-4.1-mini" },
  "presenter":  { "provider": "openai" }
}
```

`model` is optional and overrides the provider's `default_model`.

A reasonable mixed setup: a cheap fast model for the specialists (they make the
most calls), a stronger one for the presenter (its output is the only text the
user reads).

### Local Hugging Face on the GPU

```json
"huggingface": {
  "enabled": true,
  "type": "huggingface",
  "api_key_env": "HF_TOKEN",
  "default_model": "meta-llama/Meta-Llama-3-8B-Instruct",
  "quantization": "none",
  "device_map": "auto",
  "max_new_tokens": 512
}
```

Weights alone, as a rule of thumb: **bf16 ≈ 2.0 GB per billion parameters**,
**8-bit ≈ 1.0**, **4-bit ≈ 0.6**. Then add the KV cache (0.5–2 GB for a few
thousand tokens on an 8B model), which is what actually OOMs you mid-generation.

On a 24 GB card: 7–8B in bf16 fits comfortably; 13–14B wants 8-bit or 4-bit;
32B needs 4-bit; 70B does not fit. Start at 7–8B, confirm the whole agent
works, and only then reach for something bigger — debugging a graph and a
quantisation config simultaneously is how an evening disappears.

> **This provider cannot call MCP tools.** Tool calling over raw
> `transformers` means parsing each model family's own invented syntax. Assign
> it to `supervisor` or `presenter`; point `research` and `db` at Ollama or a
> hosted provider. `bind_tools()` raises a message saying exactly this rather
> than silently ignoring the tools — which would produce an agent that never
> calls one and hallucinates the answers instead.
>
> The **supervisor** works here even though it needs a structured `Plan`
> object: `agent/llm/structured.py` normally obtains structured output *through*
> tool calling, and falls back to prompt-driven JSON when the model has no
> tool-calling API. That fallback is less reliable on a small local model, so
> if planning starts failing on this provider, suspect it first.

### Gated repositories

`meta-llama/*` requires accepting a licence on the Hub **and** an `HF_TOKEN`,
and fails with a 401 without one. `Qwen/Qwen2.5-7B-Instruct` is ungated,
tool-capable and the same size, which is why it is the shipped default.

### Several roles, one model

Assigning both `supervisor` and `presenter` to `huggingface` loads the weights
**once**, not twice. That is not automatic — the provider registry caches the
models it hands out per *role*, so each role would otherwise build its own
instance and load its own complete copy:

```
after supervisor load:  14.2 GB
after presenter load:   28.4 GB      ← one 7B model, on a 24 GB card
```

Past the card's capacity accelerate does not fail; it offloads layers to the
CPU and carries on, so the only symptom is an agent that works and is
inexplicably slow. `agent/llm/huggingface_local.py` therefore keeps a shared
weight cache keyed by `(model, quantization, device_map)`: the per-role wrapper
stays separate (so `/usage` can still attribute tokens per role), while the
tensors are shared.

### `device_map`: `auto` or `cuda:0`

Measured on this hardware with a warm page cache, the two are equivalent for
throughput (11–16 tok/s either way) once the model genuinely fits. The
difference is the **failure mode**:

* `"auto"` — if the weights do not fit, accelerate silently offloads to CPU and
  keeps working, slowly.
* `"cuda:0"` — forces GPU-only, and raises a CUDA OOM at load time if it does
  not fit.

Prefer `cuda:0` when you know the model fits: a loud failure beats a silent
slowdown. Either way, the provider logs a warning when it detects offloaded
modules, because that transformers notice is one grey line in the middle of a
download progress bar and is very easy to miss.

---

## 5. The demo database

The DB agent reads the course's existing `demo-postgres` container — a small
ecommerce schema (`customers`, `orders`, `products`).

```bash
docker ps | grep demo-postgres        # confirm it is running
uv run python scripts/setup_database.py
```

The script is idempotent. It creates the read-only role, grants `SELECT`
(including on future tables), then **reconnects as that role and tries an
`INSERT`, which must fail**:

```
Ensuring role 'demo_readonly' exists with SELECT-only access...
  granted CONNECT, USAGE, SELECT (including on future tables)

Tables visible to the agent (3):
  customers                15 rows
  orders                   20 rows
  products                 15 rows

Verifying read-only, as the agent: postgresql://demo_readonly:***@localhost:5432/demo
  SELECT works (15 customers)
  INSERT correctly refused - the role is read-only
```

That last check is the point. "The agent only has read access" is a claim, and
an unverified security claim is a wish — grants drift when someone recreates a
table or runs a migration as the wrong user.

Read-only is enforced in three independent layers: the database role
(`SELECT` only), a read-only transaction, and a statement allowlist in Python.
The guarantee comes from the database; the Python layer is there to give a
clear error message instead of a permission traceback.

To point at a different database, set `DATABASE_URL`. Any PostgreSQL will do —
`database_schema` reads `information_schema`, so it adapts to your schema.

---

## 6. Tools

### Web search (Tavily)

Set `TAVILY_API_KEY` in `.env`, then in `config/mcp_servers.json` set the
`tavily` server's `"enabled": true`. It is consumed as a **remote** MCP server;
nothing to install.

### Wolfram Alpha

Get a free AppID at developer.wolframalpha.com, set `WOLFRAM_APP_ID`, restart.
The tool registers itself automatically.

### Gmail

```bash
uv sync --extra gmail
```

Then create an OAuth client — Google Cloud Console → enable the **Gmail API** →
Credentials → OAuth client ID → **Desktop app** → download the JSON to
`credentials/gmail_client_secret.json` (that whole directory is gitignored).

```bash
uv run python scripts/gmail_authorize.py
```

Scopes requested are `gmail.readonly` and `gmail.compose` — **not**
`gmail.send`. The agent can read your mail and write a draft; a human presses
send. An autonomous agent that can send email has an irreversible action
reachable through a planning mistake, or through text in a web page it
searched.

Verify what registered:

```
/tools
```

---

## 7. Verifying the install

```bash
uv run python scripts/check_layering.py    # architecture rule (§2), free
uv run python scripts/setup_database.py    # DB + read-only proof, free
uv run python scripts/smoke_test.py        # 4 real questions - COSTS TOKENS
```

The smoke test asks one question per path (research / db / both / calculator)
and asserts on the **route**, not the answer text — a mis-routed step is a code
bug, a wrong answer is a prompt problem, and only the first should fail a test.

---

## 8. Daily use

```bash
uv run agent                                   # chat
uv run agent --debug                           # chat with the live trace on
uv run agent --thread research                 # a separate conversation
uv run agent -q "how many customers?"          # one-shot, scriptable
uv run agent --no-memory                       # do not save facts this session
```

| Command | Does |
|---|---|
| `/` | List all commands |
| `/config` | Re-run the setup wizard |
| `/tools` | Tools by MCP server and agent scope, plus what is missing and why |
| `/usage` | Tokens per agent role and per provider (`--all` for past sessions) |
| `/memory` | Show / forget / clear what the agent remembers about you |
| `/debug` | Toggle the live step-by-step trace |
| `/exit` | Flush usage, stop the tool servers, quit |

Ctrl-C and Ctrl-D route through the same clean shutdown as `/exit`.

---

## 9. Troubleshooting

**"No usable configuration found"** — the wizard did not complete, or every
provider's key is missing. Run `/config`.

**Every turn says a provider is unavailable** — `/tools` and `/config` both
print the specific reason (`OPENAI_API_KEY is not set`, `model 'x' is not
pulled`, `not reachable at http://localhost:11434`).

**`NotImplementedError: The SqliteSaver does not support async methods`** — an
old `data/` or a hand-edited checkpointer. The graph is async and needs
`AsyncSqliteSaver`; see `agent/memory/checkpointer.py`.

**MCP server unreachable** — `/tools` lists the reason per server. For
`local_tools`, run the entry point directly to see its stderr:
`uv run python -m mcp_server.stdio_entry`.

**The DB agent says it has no database tools** — `database_schema` and
`database_query` are only registered when the database actually answers at
startup, so `/tools` will show the reason under "Local tools not registered".
Start `demo-postgres`, run `scripts/setup_database.py`, then restart the CLI.

**A turn seems to hang** — it is almost certainly a local model on CPU. Press
Ctrl-C (it shuts down cleanly), restart with `--debug`, and watch which node is
working.

**The agent gives a confident wrong DB answer** — turn on `/debug` and read the
SQL it ran. Check the value spellings in `database_schema` output.

**Answers ignore something you told it earlier** — `/memory` shows what was
actually stored. Long-term memory keeps *facts about you*, not the content of
past conversations; those live in the checkpointer and only within one
`--thread`.

**Starting completely over:**

```bash
rm -rf data/                 # forget all conversations and all facts
rm .env config/*.json        # forget all configuration; the wizard runs again
```
