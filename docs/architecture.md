# Architecture

How the pieces fit, and why they are arranged this way. Read this first; the
other three documents go deeper on one layer each.

---

## 1. Three layers

```
┌───────────────────────────────────────────────────────────┐
│  CLI  (cli/)                                                │
│  argparse, the REPL, slash commands, rich rendering         │
├───────────────────────────────────────────────────────────┤
│  Agent Core  (agent/)                                       │
│  the graph · memory · provider registry · MCP client        │
├───────────────────────────────────────────────────────────┤
│  Local MCP Server  (mcp_server/)   ← separate PROCESS       │
│  modular tool registry, stdio + streaming HTTP              │
└───────────────────────────────────────────────────────────┘
```

The rule that gives this shape its value: **`agent/` never imports `cli/`.**

That is what makes the core embeddable. A FastAPI backend, a Discord bot or a
test harness imports `agent` and gets exactly the behaviour the CLI has:

```python
from agent import Agent

agent = Agent(thread_id="user-42")
await agent.start()
reply = await agent.ask("how many Czech customers do we have?")
await agent.close()
```

Two mechanisms keep the rule true rather than aspirational:

* **No printing in `agent/`.** Progress is published as `AgentEvent`s on a bus
  (`agent/monitoring/events.py`); the host decides what that looks like. The
  CLI subscribes a renderer; a web backend would stream the same events over a
  websocket.
* **Interaction is injected, not imported.** The setup wizard lives in
  `agent/setup/wizard.py` and asks its questions through a `WizardIO` protocol
  the host implements. The CLI implements it with `rich` prompts.

`scripts/check_layering.py` parses every file under `agent/` and fails on an
import from `cli/` or a call to `print()`. Run it in CI:

```bash
uv run python scripts/check_layering.py
```

An architectural rule nobody checks mechanically is a comment, not a rule.

---

## 2. The graph

A plan-execute state machine with specialised sub-agents (LangGraph).

```
                     ┌───────────────┐
        user input ─►│  Supervisor    │◄─────────────┐
                     │  (planner)     │              │
                     └───────┬───────┘              │
                             │ route on plan[i].assignee
              ┌──────────────┴──────────────┐       │
              ▼                             ▼       │
      ┌──────────────┐              ┌──────────────┐│
      │  Research    │              │      DB      ││
      │ web·wikipedia│              │ db·wolfram·  ││
      │              │              │  calculator  ││
      └──────┬───────┘              └──────┬───────┘│
             └─────────────────────────────┴────────┘
                             │ plan complete
                             ▼
                    ┌───────────────────┐
                    │ Presenter / Writer │──► answer ──► END
                    └───────────────────┘
```

| Node | File | Role |
|---|---|---|
| Supervisor | `agent/graph/supervisor.py` | Builds the plan, routes each step, decides when to revise or finish |
| Research | `agent/graph/research_agent.py` | Web search (Tavily) and Wikipedia |
| DB | `agent/graph/db_agent.py` | Read-only SQL, Wolfram Alpha, calculator |
| Presenter | `agent/graph/presenter_agent.py` | Turns findings into the answer the user reads |

Each node's system prompt is a separate `.md` file under
`agent/graph/prompts/`, loaded by `agent/graph/prompts.py`. Prompts are edited
far more often than the code around them, and they are edited as prose.

### Why routing is not an LLM decision

The textbook multi-agent pattern asks the model "who should act next?" on every
hop. Here it does not, because the plan already answers it: step 2 says
`assignee: "db"`, so the router is a dictionary lookup.

Handing that to a model buys nothing and costs the most valuable property in
the system. A mis-routed step does not raise — it quietly produces a worse
answer, and you find out by reading it.

So the model is used only where judgement is genuinely required:

* **planning** — turning a request into steps
* **reviewing** — after a step, deciding whether the plan still makes sense

and even review has a deterministic fast path: when the last step succeeded and
pending steps remain, "continue" is the only sensible answer and no call is
made. The LLM review runs only when the plan is exhausted or a step failed.

### The re-planning loop, in practice

Given *"What is the population of Prague, and how does that compare to the
number of customers in our database?"* the planner first produced a **one**-step
plan (research only). The review step then saw that no pending steps remained
while part of the request was unanswered, chose `revise`, and appended a `db`
step. Both specialists ran; the presenter compared the two findings.

That is the loop working as designed — and it is why the review prompt
explicitly forbids `finish` while any part of the request has no finding behind
it. Revisions are bounded by `AgentContext.max_revisions` (default 2) so a
model that keeps choosing `revise` degrades into "answer with what we have"
rather than looping until the recursion limit.

---

## 3. One turn, end to end

Asking *"How many orders did Czech customers place, and what percentage is
that?"*:

1. **`Agent.ask()`** recalls long-term memories relevant to the input
   (`agent/memory/extractor.py:recall`) and builds a fresh `AgentState`.
2. **Supervisor** renders `prompts/supervisor_plan.md`, gets a `Plan` object
   back via `agent/llm/structured.py`, and writes `next_node="db"`.
3. **Conditional edge** reads `next_node`. It does not re-decide.
4. **DB node** builds a ReAct sub-agent over only the tools scoped to the `db`
   role, and runs its own loop: `database_schema` → `database_query` →
   `calculator`. All of that traffic stays inside the sub-agent; only the
   condensed finding returns to the graph.
5. **Supervisor** attaches the finding to the step, sees no pending steps, and
   asks for a review. It gets `finish`.
6. **Presenter** renders `prompts/presenter_agent.md` with the findings and the
   recent conversation, and writes one answer.
7. **`Agent.ask()`** runs memory extraction out of band, then returns.

Throughout, every LLM call and tool call published an event. With `/debug` on
you see all of it live; `/usage` shows the aggregate afterwards.

---

## 4. Why sub-agents at all

The single thing that genuinely requires them is **context**.

A research step can burn five searches at several thousand characters each; a
DB step accumulates schema dumps and failed SQL. Inside a sub-agent, that noise
lives in the sub-agent's own message list and dies with it — the supervisor
only ever sees the finding.

The secondary reason is tool choice. Handed nine tools, a model reaches for web
search to answer a question about the local `orders` table. Handed two, it
cannot. Restricting the menu is the cheapest accuracy win available, and it is
enforced in one place — `tool_roles` in `config/mcp_servers.json`, applied by
`MCPToolHub.tools_for_role()`.

---

## 5. Adding a specialist

The graph is meant to grow by addition, not restructuring:

1. Write `agent/graph/prompts/<name>_agent.md`.
2. In `build_graph.py`:
   ```python
   graph.add_node("legal", build_specialist_node(context, role="legal",
                                                 prompt_name="legal_agent"))
   graph.add_edge("legal", SUPERVISOR_NODE)
   ```
   and add `"legal"` to the conditional-edge mapping.
3. Scope its tools in `config/mcp_servers.json` under `tool_roles`.
4. Add `"legal"` to `AGENT_ROLES` in `agent/config.py` and to the
   `assignee` literal in `supervisor.py`, so the planner can name it.

Nothing else changes. Usage tracking, debug tracing, memory and provider
selection all apply to the new node automatically, because they are properties
of the registry and the bus rather than of each node.

---

## 6. Configuration is data

Two JSON files are the single source of truth (`CLAUDE.md` §14):

| File | Answers |
|---|---|
| `config/llm_providers.json` | Which providers exist, and which one drives each role |
| `config/mcp_servers.json` | Which MCP servers to connect to, and which role may call each tool |

No provider name and no tool name is hard-coded in graph logic. The graph asks
the registries. The one deliberate exception is
`PROVIDER_TYPES` in `agent/llm/provider_registry.py`, which maps a provider
*type* to the class implementing it — that is code, and it has to be.

---

## 7. Where each concern lives

| Concern | Module |
|---|---|
| Plan-execute state machine | `agent/graph/` |
| Long-term memory | `agent/memory/sqlite_store.py` |
| Conversation checkpoints | `agent/memory/checkpointer.py` |
| Deciding what to remember | `agent/memory/extractor.py` |
| Provider selection + usage instrumentation | `agent/llm/provider_registry.py` |
| Structured output that survives small models | `agent/llm/structured.py` |
| MCP connections and role scoping | `agent/mcp_client/client.py` |
| Token accounting | `agent/monitoring/usage_tracker.py` |
| Live trace events | `agent/monitoring/events.py` |
| First-run setup | `agent/setup/wizard.py` |
| Tool implementations | `mcp_server/tools/` |
