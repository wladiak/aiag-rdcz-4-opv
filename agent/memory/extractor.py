"""Deciding what is worth remembering after a turn (CLAUDE.md §4).

A memory store nothing ever writes to is a schema, not a memory. This is the
writer: after each turn it looks at what was said and saves the durable facts.

>> WHAT COUNTS AS DURABLE, AND WHY THE BAR IS HIGH.
>> The failure mode of automatic memory is not forgetting - it is remembering
>> everything. Store "the user asked about Czech orders" and by session five
>> the prompt carries forty stale one-off queries, crowding out the three facts
>> that mattered and actively making answers worse. So the extractor is told to
>> return NOTHING most turns, and the prompt below spends most of its words on
>> what not to keep.
>>
>> Durable: who the user is, what they are working on, stated preferences about
>> how they want answers. Not durable: the question they just asked, the answer
>> they just got, anything derivable from the conversation history the
>> checkpointer already holds.

>> WHY IT IS A SEPARATE LLM CALL AND NOT A TOOL THE AGENT CAN CHOOSE TO USE.
>> A "remember_this" tool competes for attention with the tools that answer the
>> question, and a model concentrating on a SQL join does not stop to notice
>> that the user mentioned their name. Running extraction after the turn, out
>> of band, means it happens reliably and costs the answer nothing. The price
>> is one small call per turn, which is why `enabled` is a flag the host can
>> turn off.
"""

from __future__ import annotations

from pydantic import BaseModel, Field

from agent.llm.provider_registry import ProviderRegistry
from agent.llm.structured import StructuredOutputError, structured_call
from agent.memory.base import BaseMemoryStore
from agent.monitoring.events import EventBus, EventKind

# Which role's model does the extracting. The supervisor's, because it is
# already configured for structured output and this is the same kind of small
# classification job.
EXTRACTOR_ROLE = "supervisor"

MEMORY_NAMESPACE = "facts"

_PROMPT = """\
Below is one exchange between a user and an assistant. Extract ONLY facts that
will still be useful in a completely different conversation weeks from now.

Save:
- who the user is (name, role, employer, location, languages)
- what they are working on, long-term
- stated preferences about how they want to be helped ("always answer in
  Czech", "keep it short", "I use PostgreSQL not MySQL")

Do NOT save:
- the question that was just asked, or the answer that was just given
- anything about this specific task
- facts about the world - only facts about the USER
- anything the user did not actually state

Returning an empty list is the correct answer for most exchanges. Only save
something you would be confident asserting to the user later.

Use a short snake_case key ("name", "employer", "preferred_language") so that
re-learning the same fact overwrites it rather than duplicating it.

You have ALREADY stored these keys:
{existing_keys}

If a new fact belongs under one of those keys, REUSE THE EXACT KEY so the old
value is replaced. Only invent a new key for something genuinely new.

USER: {user_input}

ASSISTANT: {answer}
"""


class Fact(BaseModel):
    key: str = Field(description="Short snake_case identifier, e.g. 'employer'.")
    value: str = Field(description="The fact, in one short sentence.")


class ExtractedFacts(BaseModel):
    facts: list[Fact] = Field(
        default_factory=list,
        description="Durable facts about the user. Usually empty.",
    )


class MemoryExtractor:
    """Writes long-term memories after a turn."""

    def __init__(
        self,
        *,
        registry: ProviderRegistry,
        store: BaseMemoryStore,
        bus: EventBus,
        enabled: bool = True,
        max_facts_per_turn: int = 3,
    ) -> None:
        self._registry = registry
        self._store = store
        self._bus = bus
        self.enabled = enabled
        self._max_facts = max_facts_per_turn

    async def extract(self, user_input: str, answer: str) -> list[Fact]:
        if not self.enabled:
            return []

        # >> SHOW THE MODEL THE KEYS IT ALREADY USES.
        # >> Without this it renames things between turns - one session stored
        # >> both `project` and `long_term_project` holding the identical
        # >> sentence, because "what did I call this last time" is not
        # >> something a stateless call can know. Since the store upserts on
        # >> (namespace, key), reusing the key is the difference between
        # >> UPDATING a fact and accumulating near-duplicates of it forever.
        existing = self._store.list_all(namespace=MEMORY_NAMESPACE, limit=40)
        existing_keys = (
            "\n".join(f"- {record.key}: {record.value}" for record in existing)
            or "(none yet)"
        )

        try:
            model = self._registry.get_model(EXTRACTOR_ROLE)
            result = await structured_call(
                model,
                ExtractedFacts,
                _PROMPT.format(
                    user_input=user_input,
                    answer=answer,
                    existing_keys=existing_keys,
                ),
            )
        except StructuredOutputError as exc:
            self._bus.emit(EventKind.WARNING, f"memory extraction failed: {exc}")
            return []
        except Exception as exc:  # noqa: BLE001
            # >> MEMORY MUST NEVER BREAK A TURN. The user already has their
            # >> answer by the time this runs; failing to file a note about it
            # >> is not worth surfacing an error over.
            self._bus.emit(EventKind.WARNING, f"memory extraction error: {exc}")
            return []

        saved: list[Fact] = []
        for fact in result.facts[: self._max_facts]:
            key = fact.key.strip().lower().replace(" ", "_")
            if not key or not fact.value.strip():
                continue
            self._store.put(key, fact.value.strip(), namespace=MEMORY_NAMESPACE)
            saved.append(fact)
            self._bus.emit(
                EventKind.MEMORY_WRITE, f"{key} = {fact.value}", key=key
            )

        return saved


def recall(
    store: BaseMemoryStore,
    query: str,
    *,
    bus: EventBus | None = None,
    limit: int = 8,
) -> str:
    """Memories relevant to this turn, rendered for a prompt.

    >> SEARCH RESULTS *PLUS* THE MOST RECENT FACTS, NOT SEARCH ALONE.
    >> The SQLite backend searches by substring (see sqlite_store.py), so
    >> "what's my name?" finds nothing when the stored key is `name` and the
    >> value is "Vlado" - neither contains the word "what". Padding with the
    >> newest facts means the small core of things we know about the user is
    >> always present, and search only adds to it. A vector backend would make
    >> the search half work properly; this keeps the agent useful until then.
    """
    matched = store.search(query, namespace=MEMORY_NAMESPACE, limit=limit)
    recent = store.list_all(namespace=MEMORY_NAMESPACE, limit=limit)

    seen: set[str] = set()
    combined = []
    for record in [*matched, *recent]:
        if record.key in seen:
            continue
        seen.add(record.key)
        combined.append(record)
        if len(combined) >= limit:
            break

    if bus is not None and combined:
        bus.emit(
            EventKind.MEMORY_READ,
            f"{len(combined)} memory/memories recalled",
            keys=[record.key for record in combined],
        )

    return store.as_prompt_block(combined)
