# Memory

Two things are called "memory" and they are completely different mechanisms
with different lifetimes, different storage and different failure modes.

| | Short-term / working | Long-term |
|---|---|---|
| **What** | The conversation and the plan in progress | Durable facts about the user |
| **Scope** | One thread | All threads, all sessions |
| **Storage** | `data/checkpoints.db` | `data/memory.db` |
| **Written by** | LangGraph, automatically after each superstep | `agent/memory/extractor.py`, after each turn |
| **Read by** | LangGraph, on the next turn in the same thread | `Agent.ask()`, before planning |
| **Code** | `agent/memory/checkpointer.py` | `agent/memory/sqlite_store.py` |

They are separate files on purpose. Checkpoints are per-thread scratch you can
delete wholesale to unstick a conversation; memories are the thing you would be
annoyed to lose. In one file, "clear the working state" becomes a scary
operation instead of `rm data/checkpoints.db`.

---

## Short-term: the checkpointer

LangGraph persists the whole `AgentState` — messages, plan, step results,
routing decision — after every superstep, keyed by `thread_id`.

Three things fall out of that which a plain in-memory message list does not
give you:

1. **Continuity across restarts.** Quit the CLI, start it again with the same
   `--thread`, and the conversation is still there.
2. **State, not just messages.** The plan and completed steps are structured
   data, not something to be re-derived by parsing prose.
3. **Inspection.** `saver.list(config)` walks every superstep of a past run,
   which is how you debug a supervisor that routed wrongly three turns ago.

### Threads

```bash
uv run agent                      # thread "cli-default"
uv run agent --thread research    # a separate, parallel conversation
```

A stable default id is deliberate: a fresh UUID per launch would mean the
checkpointer writes history that nothing ever reads.

### The async trap

The graph is fully `async`, so it drives the checkpointer through
`aput`/`aget`. The commonly-seen `SqliteSaver` implements only the sync half
and raises

```
NotImplementedError: The SqliteSaver does not support async methods
```

on the first turn. Use `AsyncSqliteSaver` (with `aiosqlite`), which is what
`build_checkpointer()` returns. Most LangGraph tutorials are synchronous and
reach for the wrong one.

### Resetting

```bash
rm data/checkpoints.db        # forget all conversations, keep all facts
```

---

## Long-term: facts about the user

### The interface

`agent/memory/base.py` defines `BaseMemoryStore`:

```python
put(key, value, *, namespace="facts", metadata=None) -> MemoryRecord
get(key, *, namespace="facts")                       -> MemoryRecord | None
search(query, *, namespace="facts", limit=5)         -> list[MemoryRecord]
list_all(*, namespace="facts", limit=100)            -> list[MemoryRecord]
delete(key, *, namespace="facts")                    -> bool
close()                                              -> None
```

`(namespace, key)` is the identity, and `put` upserts on it. Namespaces keep
different kinds of memory from colliding in one store:

| Namespace | Holds |
|---|---|
| `facts` | What the agent knows about the user |
| `usage` | Per-session token totals, archived on exit (see `/usage --all`) |

### What gets remembered

After each turn, `MemoryExtractor` makes one small structured call and saves
only durable facts:

* **Saved** — who the user is, what they are working on long-term, stated
  preferences about how they want to be helped.
* **Not saved** — the question just asked, the answer just given, facts about
  the world, anything the user did not actually state.

The failure mode of automatic memory is not forgetting, it is remembering
everything: store "the user asked about Czech orders" and by session five the
prompt carries forty stale queries, crowding out the three facts that mattered.
So the extraction prompt spends most of its words on what *not* to keep, and
returning nothing is the expected outcome for most turns.

Extraction is a separate out-of-band call rather than a tool the agent may
choose, because a model concentrating on a SQL join does not stop to notice
that the user mentioned their name.

**The prompt is shown the keys already in the store.** Without that it renames
things between turns — one session stored both `project` and
`long_term_project` holding the identical sentence. Since `put` upserts on the
key, reusing it is the difference between *updating* a fact and accumulating
near-duplicates forever.

Turn extraction off entirely with `uv run agent --no-memory`.

### What gets recalled

Before planning, `recall()` combines:

* memories matching the user's input (`search`), and
* the most recently updated memories (`list_all`)

deduplicated, capped, and rendered into the supervisor's and presenter's
prompts.

The padding with recent facts is not laziness. The SQLite backend searches by
substring, so *"what's my name?"* matches nothing when the key is `name` and
the value is `Vlado` — neither contains the word "what". Always including the
small core of known facts keeps the agent useful until a semantic backend
replaces the search half.

### Inspecting and correcting it

```
/memory                    list everything remembered
/memory forget name        delete one fact
/memory clear              delete all of them
```

A store the user cannot see or correct is one they cannot trust.

---

## Swapping the backend

This is the reason `BaseMemoryStore` exists. The graph calls `search()`;
whether that is a `LIKE` query or a cosine distance is the backend's business.

To add a vector store:

1. Write `agent/memory/chroma_store.py` (or pgvector, or `sqlite-vec` — which
   is already an installed transitive dependency) subclassing
   `BaseMemoryStore`.
2. Implement the six abstract methods. `search()` embeds the query and returns
   records by similarity; everything else is ordinary CRUD.
3. Pass it in:
   ```python
   Agent(memory_store=ChromaMemoryStore(path="data/chroma"))
   ```

No change to `base.py`. No change to the graph. No change to the extractor —
it calls `put()` and does not care where the bytes land.

### The honest limitation of the SQLite backend

`search()` is substring matching over `key` and `value`. Ask it about "the
user's job" and it will not find "works as a paramedic". That is precisely the
failure a vector backend fixes.

SQLite is the default anyway because the *abstraction* is the deliverable, not
the backend. A vector store adds an embedding model, a service to run and a
similarity threshold to tune — three things to debug before you can tell
whether the **graph** is remembering the right things. `sqlite3 data/memory.db`
and reading the rows with your eyes is worth more during development.

The scan is not a performance concern: this table holds one person's facts, so
it is hundreds of rows. Reach for FTS5 when a scan actually hurts.

---

## Files

```
data/
├── memory.db        long-term facts + archived usage   (survives everything)
└── checkpoints.db   per-thread conversation state      (safe to delete)
```

Both are gitignored. `data/` is created on first run.
