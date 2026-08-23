"""The memory interface every backend must satisfy (CLAUDE.md §4).

Two very different things are both called "memory", and this file is only
about the second one:

  SHORT-TERM / working memory
      The messages of the conversation you are currently having. LangGraph
      already solves this with a *checkpointer* keyed by thread id, so we do
      not reimplement it - see agent/memory/checkpointer.py.

  LONG-TERM memory  <- this file
      Facts that must survive the process exiting: what the user told us about
      themselves last week, a summary of an old conversation, the running token
      bill. Not tied to a thread.

>> WHY AN ABSTRACT CLASS FOR SOMETHING THAT IS CURRENTLY ONE SQLITE FILE.
>> Because the interesting version of this project stores memories as
>> embeddings in a vector store and retrieves them by similarity, and the
>> difference between "swap the backend" and "rewrite the graph" is entirely
>> whether the graph was allowed to know it was talking to SQLite. The graph
>> calls `search()`; whether that is a LIKE query or a cosine distance is the
>> backend's business.
>>
>> Hence `search()` returns records in relevance order, and the SQLite backend
>> is honest that its "relevance" is just recency + substring matching. A
>> vector backend can drop in and the callers do not change.
"""

from __future__ import annotations

import abc
from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Any


@dataclass
class MemoryRecord:
    """One remembered fact.

    `namespace` is what keeps different kinds of memory from colliding in one
    store: "facts" for things the user told us, "summary" for compacted old
    conversations, "usage" for the token log (§11.1). A vector backend would
    map it to a collection; SQLite maps it to a column.
    """

    key: str
    value: str
    namespace: str = "facts"
    metadata: dict[str, Any] = field(default_factory=dict)
    created_at: datetime = field(default_factory=lambda: datetime.now(timezone.utc))
    updated_at: datetime = field(default_factory=lambda: datetime.now(timezone.utc))

    def as_prompt_line(self) -> str:
        """Render for injection into a system prompt."""
        return f"- {self.key}: {self.value}"


class BaseMemoryStore(abc.ABC):
    """Long-term memory. Implementations live beside this file.

    Deliberately small. Every method here is one the graph actually calls; an
    interface with speculative methods on it is an interface nobody can
    implement cheaply, which defeats the point of having one.
    """

    @abc.abstractmethod
    def put(
        self,
        key: str,
        value: str,
        *,
        namespace: str = "facts",
        metadata: dict[str, Any] | None = None,
    ) -> MemoryRecord:
        """Store or overwrite a memory. (key, namespace) together are the id."""

    @abc.abstractmethod
    def get(self, key: str, *, namespace: str = "facts") -> MemoryRecord | None:
        """Fetch one memory by exact key, or None."""

    @abc.abstractmethod
    def search(
        self,
        query: str,
        *,
        namespace: str = "facts",
        limit: int = 5,
    ) -> list[MemoryRecord]:
        """Return up to `limit` memories relevant to `query`, best first.

        What "relevant" means is the backend's choice - substring matching
        today, embedding similarity tomorrow. Callers must not assume either.
        """

    @abc.abstractmethod
    def list_all(self, *, namespace: str = "facts", limit: int = 100) -> list[MemoryRecord]:
        """Return recent memories in a namespace, newest first."""

    @abc.abstractmethod
    def delete(self, key: str, *, namespace: str = "facts") -> bool:
        """Remove a memory. True if something was actually removed."""

    @abc.abstractmethod
    def close(self) -> None:
        """Release the backend's resources (file handles, connections)."""

    # -- convenience shared by every backend ------------------------------
    # Concrete on purpose: it is pure composition over the abstract methods, so
    # making each backend reimplement it would only create ways to disagree.

    def remember_many(self, facts: dict[str, str], *, namespace: str = "facts") -> None:
        """Store several facts at once."""
        for key, value in facts.items():
            self.put(key, value, namespace=namespace)

    def as_prompt_block(self, records: list[MemoryRecord]) -> str:
        """Format records for a system prompt, or "" if there are none.

        Returning "" rather than "no memories" matters: an empty string can be
        dropped from the prompt entirely, whereas a placeholder sentence
        teaches the model that having no memories is a thing worth mentioning
        to the user.
        """
        if not records:
            return ""
        lines = "\n".join(record.as_prompt_line() for record in records)
        return f"What you remember about this user from earlier sessions:\n{lines}"

    # Context-manager sugar, so hosts can do `with SqliteMemoryStore(...) as m:`
    def __enter__(self) -> BaseMemoryStore:
        return self

    def __exit__(self, *exc_info: object) -> None:
        self.close()
