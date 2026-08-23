"""Long-term memory backed by a single SQLite file (CLAUDE.md §4).

>> WHY SQLITE AND NOT A VECTOR DATABASE, IN A PROJECT THAT CLEARLY WANTS ONE.
>> Because the abstraction (base.py) is the deliverable, not the backend. A
>> vector store adds an embedding model, a service to run and a similarity
>> threshold to tune - three things to debug before you can tell whether the
>> GRAPH is remembering the right things. SQLite has none of that and is one
>> file you can open with `sqlite3 data/memory.db` and read with your eyes,
>> which during development is worth more than semantic search.
>>
>> The honest limitation, stated plainly because this repo is for learning:
>> search() below is substring matching. Ask it about "the user's job" and it
>> will not find "works as a paramedic". That is exactly the failure a vector
>> backend fixes, and swapping it in means writing one new class here - no
>> change to base.py and no change to the graph.
"""

from __future__ import annotations

import json
import sqlite3
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from agent.memory.base import BaseMemoryStore, MemoryRecord

# One table, one namespace column. Not one table per namespace: namespaces are
# data, and a new one (say, "tool_notes") should not need a migration.
_SCHEMA = """
CREATE TABLE IF NOT EXISTS memories (
    namespace  TEXT NOT NULL,
    key        TEXT NOT NULL,
    value      TEXT NOT NULL,
    metadata   TEXT NOT NULL DEFAULT '{}',
    created_at TEXT NOT NULL,
    updated_at TEXT NOT NULL,
    PRIMARY KEY (namespace, key)
);

CREATE INDEX IF NOT EXISTS idx_memories_updated
    ON memories (namespace, updated_at DESC);
"""


def _now() -> str:
    """UTC, ISO-8601. Stored as TEXT because SQLite has no date type and
    ISO-8601 in UTC sorts correctly as a string - which is what the index
    above relies on."""
    return datetime.now(timezone.utc).isoformat()


def _parse_time(raw: str) -> datetime:
    try:
        return datetime.fromisoformat(raw)
    except ValueError:
        # A hand-edited row should not take the whole store down.
        return datetime.now(timezone.utc)


class SqliteMemoryStore(BaseMemoryStore):
    """BaseMemoryStore over a SQLite file."""

    def __init__(self, path: Path | str) -> None:
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)

        # check_same_thread=False: LangGraph may run nodes on a worker thread,
        # and this connection is guarded by SQLite's own locking plus the fact
        # that every method below is a single short statement.
        self._connection = sqlite3.connect(self.path, check_same_thread=False)
        self._connection.row_factory = sqlite3.Row

        # WAL lets the CLI read memories while the MCP server or a second
        # process writes, instead of erroring with "database is locked".
        self._connection.execute("PRAGMA journal_mode=WAL;")
        self._connection.executescript(_SCHEMA)
        self._connection.commit()

    # -- BaseMemoryStore ---------------------------------------------------

    def put(
        self,
        key: str,
        value: str,
        *,
        namespace: str = "facts",
        metadata: dict[str, Any] | None = None,
    ) -> MemoryRecord:
        now = _now()
        payload = json.dumps(metadata or {})

        # UPSERT that preserves created_at. Remembering the same fact twice
        # should update it, not create a duplicate and not reset its age -
        # "how long have I known this" is information we would rather keep.
        self._connection.execute(
            """
            INSERT INTO memories (namespace, key, value, metadata, created_at, updated_at)
            VALUES (?, ?, ?, ?, ?, ?)
            ON CONFLICT(namespace, key) DO UPDATE SET
                value      = excluded.value,
                metadata   = excluded.metadata,
                updated_at = excluded.updated_at
            """,
            (namespace, key, value, payload, now, now),
        )
        self._connection.commit()

        stored = self.get(key, namespace=namespace)
        assert stored is not None  # we just wrote it
        return stored

    def get(self, key: str, *, namespace: str = "facts") -> MemoryRecord | None:
        row = self._connection.execute(
            "SELECT * FROM memories WHERE namespace = ? AND key = ?",
            (namespace, key),
        ).fetchone()
        return self._to_record(row) if row else None

    def search(
        self,
        query: str,
        *,
        namespace: str = "facts",
        limit: int = 5,
    ) -> list[MemoryRecord]:
        """Substring match on key and value, newest first.

        >> The `%` wrapping makes this an unindexed full scan. That is fine and
        >> will stay fine: this table holds a person's facts, so it is hundreds
        >> of rows, not millions. Reach for FTS5 when a scan actually hurts,
        >> not before.
        """
        needle = f"%{query.strip().lower()}%"
        rows = self._connection.execute(
            """
            SELECT * FROM memories
            WHERE namespace = ?
              AND (LOWER(key) LIKE ? OR LOWER(value) LIKE ?)
            ORDER BY updated_at DESC
            LIMIT ?
            """,
            (namespace, needle, needle, limit),
        ).fetchall()
        return [self._to_record(row) for row in rows]

    def list_all(self, *, namespace: str = "facts", limit: int = 100) -> list[MemoryRecord]:
        rows = self._connection.execute(
            "SELECT * FROM memories WHERE namespace = ? ORDER BY updated_at DESC LIMIT ?",
            (namespace, limit),
        ).fetchall()
        return [self._to_record(row) for row in rows]

    def delete(self, key: str, *, namespace: str = "facts") -> bool:
        cursor = self._connection.execute(
            "DELETE FROM memories WHERE namespace = ? AND key = ?",
            (namespace, key),
        )
        self._connection.commit()
        return cursor.rowcount > 0

    def close(self) -> None:
        self._connection.close()

    # -- extras beyond the interface --------------------------------------
    # Used by /usage for cross-session totals (§11.1). Not on BaseMemoryStore
    # because it is an append-only log, not keyed memory - a vector backend
    # would have no sensible answer for it.

    def append_event(self, namespace: str, payload: dict[str, Any]) -> None:
        """Append a timestamped, unkeyed record - a log line, not a fact."""
        now = _now()
        self.put(
            key=f"{now}-{id(payload):x}",
            value=json.dumps(payload),
            namespace=namespace,
            metadata={"kind": "event"},
        )

    def namespaces(self) -> list[str]:
        rows = self._connection.execute(
            "SELECT DISTINCT namespace FROM memories ORDER BY namespace"
        ).fetchall()
        return [row["namespace"] for row in rows]

    # -- internals ---------------------------------------------------------

    @staticmethod
    def _to_record(row: sqlite3.Row) -> MemoryRecord:
        try:
            metadata = json.loads(row["metadata"])
        except (json.JSONDecodeError, TypeError):
            metadata = {}
        return MemoryRecord(
            key=row["key"],
            value=row["value"],
            namespace=row["namespace"],
            metadata=metadata,
            created_at=_parse_time(row["created_at"]),
            updated_at=_parse_time(row["updated_at"]),
        )
