"""Read-only SQL against the demo database (CLAUDE.md §6).

Points at the course's existing `demo-postgres` container - a small ecommerce
schema (customers / orders / products) that is realistic enough to demo the DB
Agent without inventing a dataset. Run `uv run python scripts/setup_database.py`
once to create the read-only role and check the connection.

Two tools, and the split is deliberate:

    database_schema   what tables and columns exist
    database_query    run one SELECT

>> WHY NOT ONE TOOL THAT TAKES SQL AND FIGURES IT OUT.
>> Because a model that has not seen the schema writes SQL against the schema
>> it IMAGINES, and the failure is not an error - it is `SELECT total FROM
>> orders` where the column is `quantity`, which errors, and then three more
>> guesses. Making schema inspection a separate cheap call, and saying so in
>> the query tool's description, turns "guess, fail, retry" into "look, then
>> ask". The DB agent's system prompt tells it to call schema first.

────────────────────────────────────────────────────────────────────────────
 THREE INDEPENDENT LAYERS OF READ-ONLY, BECAUSE ONE IS NOT ENOUGH
────────────────────────────────────────────────────────────────────────────
 1. The DATABASE ROLE has only SELECT. This is the layer that actually
    matters - it holds even if every line of Python below is wrong, and it is
    the only one an attacker cannot argue with.
 2. A READ-ONLY TRANSACTION (`SET TRANSACTION READ ONLY`). Postgres refuses
    writes inside it regardless of grants.
 3. A STATEMENT ALLOWLIST in Python. The weakest layer and the first one a
    determined string would slip past - it is here to give a clear error
    message ("this tool only runs SELECT") rather than a permission-denied
    traceback, not to provide the security.

 The ordering is the point: the guarantee comes from the database, and the
 Python is for ergonomics. A tool whose safety rests on regexes over
 model-written SQL is a tool that is one clever prompt from being wrong.
"""

from __future__ import annotations

import os
import re
from typing import Any

from mcp_server.registry import mcp_tool

DEFAULT_DATABASE_URL = "postgresql://demo_readonly:demo_readonly@localhost:5432/demo"

# Rows returned to the model, not rows the query may touch. A SELECT returning
# 50k rows would blow the context window and cost more than the answer is
# worth; the model can add its own aggregation if it needs more.
MAX_ROWS = 50

# Milliseconds. A runaway cross join must not wedge the tool server.
STATEMENT_TIMEOUT_MS = 10_000

# A text column with at most this many distinct values gets those values listed
# in the schema output. See _enum_like_values() for why this matters so much.
MAX_DISTINCT_TO_SHOW = 12

# Layer 3 (see above): the only statement shapes this tool will attempt.
_ALLOWED_START = re.compile(r"^\s*(SELECT|WITH)\b", re.IGNORECASE)
# Multiple statements in one string is how "; DROP TABLE" arrives. psycopg
# would refuse anyway with parameters, but the error would be obscure.
_STATEMENT_SEPARATOR = re.compile(r";\s*\S")


def _database_url() -> str:
    return os.environ.get("DATABASE_URL", DEFAULT_DATABASE_URL)


def _connect() -> Any:
    import psycopg

    return psycopg.connect(_database_url(), connect_timeout=5)


def _redact(url: str) -> str:
    """Never put a password in a message that reaches a model or a log."""
    if "@" not in url or "//" not in url:
        return url
    scheme, rest = url.split("//", 1)
    credentials, host = rest.split("@", 1)
    return f"{scheme}//{credentials.split(':', 1)[0]}:***@{host}"


def _requires_database() -> str | None:
    """Probe the database once, at registration time.

    >> WITHOUT THIS, A TEACHER CLONING THE REPO WITH NO POSTGRES GETS THE WORST
    >> OF BOTH WORLDS: the DB agent is handed database_schema and
    >> database_query, calls them, and receives a connection error it then has
    >> to explain to the user - having spent two model calls to discover that a
    >> tool it was offered never worked.
    >>
    >> That is the same reasoning already applied to wolfram_alpha and gmail
    >> (see the `requires` note in mcp_server/registry.py), and the database was
    >> simply an oversight: it is the one optional dependency that is a running
    >> SERVICE rather than a missing env var, so it did not look optional.
    >>
    >> The cost is one TCP connect at server start, and the trade-off is the
    >> same as for the others: a database that comes up later stays hidden
    >> until the agent restarts. Worth it - "the tool is not there" is a state
    >> the planner handles well, and "the tool is there and always fails" is
    >> one it handles badly.
    """
    import psycopg

    try:
        with psycopg.connect(_database_url(), connect_timeout=3):
            return None
    except Exception as exc:  # noqa: BLE001 - any failure means unusable
        return (
            f"cannot reach {_redact(_database_url())} ({type(exc).__name__}) - "
            f"start the demo-postgres container and run "
            f"scripts/setup_database.py, or set DATABASE_URL in .env"
        )


def _format_rows(columns: list[str], rows: list[tuple[Any, ...]]) -> str:
    """Render a result set as a compact text table.

    >> Text, not JSON. The consumer is a language model reading this inside a
    >> prompt, and an aligned table costs meaningfully fewer tokens than
    >> repeating every key on every row - as well as being what the model has
    >> seen most of in training. JSON would only be right if a program were
    >> parsing it, and none is.
    """
    if not rows:
        return "(0 rows)"

    cells = [[_render(value) for value in row] for row in rows]
    widths = [
        max(len(column), *(len(row[index]) for row in cells))
        for index, column in enumerate(columns)
    ]

    header = " | ".join(column.ljust(widths[i]) for i, column in enumerate(columns))
    divider = "-+-".join("-" * width for width in widths)
    body = "\n".join(
        " | ".join(cell.ljust(widths[i]) for i, cell in enumerate(row)) for row in cells
    )
    return f"{header}\n{divider}\n{body}\n({len(rows)} row{'s' if len(rows) != 1 else ''})"


def _render(value: Any) -> str:
    if value is None:
        return "NULL"  # distinguishable from an empty string, which matters
    return str(value)


@mcp_tool(
    requires=_requires_database,
    description=(
        "Show the demo database schema: every table, its columns and types, "
        "the foreign keys between tables, and the actual values found in "
        "low-cardinality text columns such as category or country. ALWAYS call "
        "this before database_query, so you write SQL against the real column "
        "names and the real spelling of the values. Takes no arguments."
    )
)
def database_schema() -> str:
    """List tables, columns, foreign keys and category-like values."""
    try:
        with _connect() as connection, connection.cursor() as cursor:
            cursor.execute(
                """
                SELECT table_name, column_name, data_type, is_nullable
                FROM information_schema.columns
                WHERE table_schema = 'public'
                ORDER BY table_name, ordinal_position
                """
            )
            columns = cursor.fetchall()

            distinct_values = _enum_like_values(cursor)

            cursor.execute(
                """
                SELECT
                    tc.table_name, kcu.column_name,
                    ccu.table_name  AS foreign_table,
                    ccu.column_name AS foreign_column
                FROM information_schema.table_constraints tc
                JOIN information_schema.key_column_usage kcu
                    ON tc.constraint_name = kcu.constraint_name
                JOIN information_schema.constraint_column_usage ccu
                    ON tc.constraint_name = ccu.constraint_name
                WHERE tc.constraint_type = 'FOREIGN KEY'
                  AND tc.table_schema = 'public'
                ORDER BY tc.table_name
                """
            )
            foreign_keys = cursor.fetchall()
    except Exception as exc:  # noqa: BLE001 - surfaced to the model, see below
        return _connection_error(exc)

    if not columns:
        return (
            "The database is reachable but has no tables in the 'public' schema. "
            "Run: uv run python scripts/setup_database.py"
        )

    tables: dict[str, list[str]] = {}
    for table, column, data_type, nullable in columns:
        suffix = "" if nullable == "YES" else " NOT NULL"
        values = distinct_values.get((table, column))
        hint = f"  -- values: {', '.join(values)}" if values else ""
        tables.setdefault(table, []).append(
            f"    {column} {data_type}{suffix}{hint}"
        )

    blocks = [f"TABLE {table}\n" + "\n".join(lines) for table, lines in tables.items()]

    if foreign_keys:
        relations = "\n".join(
            f"    {table}.{column} -> {foreign_table}.{foreign_column}"
            for table, column, foreign_table, foreign_column in foreign_keys
        )
        blocks.append(f"FOREIGN KEYS\n{relations}")

    return "\n\n".join(blocks)


@mcp_tool(
    requires=_requires_database,
    description=(
        "Run one read-only SQL SELECT against the demo database and return the "
        "rows as a text table. PostgreSQL dialect. Call database_schema first "
        "to learn the real table and column names. Only SELECT and WITH "
        f"statements are permitted - no INSERT, UPDATE, DELETE or DDL. At most "
        f"{MAX_ROWS} rows come back, so use aggregation (COUNT, SUM, GROUP BY) "
        "rather than selecting everything and counting yourself. Example: "
        "'SELECT c.country, COUNT(*) FROM orders o JOIN customers c ON "
        "c.id = o.customer_id GROUP BY c.country ORDER BY 2 DESC'."
    )
)
def database_query(sql: str) -> str:
    """Execute one read-only SELECT."""
    statement = sql.strip().rstrip(";")

    if not statement:
        return "Error: no SQL provided."
    if not _ALLOWED_START.match(statement):
        return (
            "Error: this tool only runs SELECT (or WITH ... SELECT) statements. "
            "The database account has read-only access; writes are not possible "
            "through this agent."
        )
    if _STATEMENT_SEPARATOR.search(statement):
        return "Error: only one statement at a time - remove the ';'."

    try:
        with _connect() as connection:
            # Layer 2. autocommit=False is psycopg's default, so this applies to
            # the transaction the cursor below runs in.
            connection.read_only = True
            with connection.cursor() as cursor:
                cursor.execute(f"SET LOCAL statement_timeout = {STATEMENT_TIMEOUT_MS}")
                cursor.execute(statement)  # type: ignore[arg-type]

                if cursor.description is None:
                    return "(the statement returned no result set)"

                columns = [description[0] for description in cursor.description]
                rows = cursor.fetchmany(MAX_ROWS + 1)
    except Exception as exc:  # noqa: BLE001
        return _query_error(exc)

    truncated = len(rows) > MAX_ROWS
    table = _format_rows(columns, rows[:MAX_ROWS])
    if truncated:
        table += (
            f"\n\n[truncated at {MAX_ROWS} rows - add LIMIT, or aggregate, to see "
            f"a complete answer]"
        )
    return table


def _enum_like_values(cursor: Any) -> dict[tuple[str, str], list[str]]:
    """For each short text column, the actual distinct values it contains.

    >> THIS EXISTS BECAUSE OF A REAL WRONG ANSWER, AND IT IS THE MOST USEFUL
    >> THING IN THIS FILE.
    >> Asked "how many products are in the electronics category", the DB agent
    >> read the schema, saw `category text`, wrote
    >>
    >>     SELECT COUNT(*) FROM products WHERE category = 'electronics'
    >>
    >> got 0, and reported - confidently, with a citation of its own SQL -
    >> that there are no electronics products. The column contains
    >> 'Electronics'. Nothing errored. The user gets a plausible, sourced,
    >> completely wrong answer, which is the worst failure an agent can have.
    >>
    >> No prompt reliably fixes this, because the model has no way to KNOW the
    >> casing; it can only guess and hope. Listing the real values in the
    >> schema removes the guess entirely - the model writes 'Electronics'
    >> because it has read 'Electronics'.
    >>
    >> The general principle for any tool an agent uses: when the tool knows
    >> something the model would otherwise have to guess, the tool should say
    >> it. Cheap here (one grouped scan of small tables) and it eliminates a
    >> whole class of silent errors.
    """
    cursor.execute(
        """
        SELECT table_name, column_name
        FROM information_schema.columns
        WHERE table_schema = 'public'
          AND data_type IN ('text', 'character varying', 'character')
        ORDER BY table_name, ordinal_position
        """
    )
    text_columns = cursor.fetchall()

    from psycopg import sql as _sql

    found: dict[tuple[str, str], list[str]] = {}
    for table, column in text_columns:
        try:
            cursor.execute(
                _sql.SQL(
                    "SELECT DISTINCT {column} FROM {table} "
                    "WHERE {column} IS NOT NULL ORDER BY 1 LIMIT {limit}"
                ).format(
                    column=_sql.Identifier(column),
                    table=_sql.Identifier(table),
                    # +1 so we can tell "exactly at the limit" from "more than
                    # the limit" and skip the column rather than mislead.
                    limit=_sql.Literal(MAX_DISTINCT_TO_SHOW + 1),
                )
            )
            values = [row[0] for row in cursor.fetchall()]
        except Exception:  # noqa: BLE001 - a schema hint must never break schema
            continue

        # Skip free-text columns (names, descriptions): listing 12 arbitrary
        # product names is noise, and the model does not need exact spellings
        # of things it will match with LIKE anyway.
        if 0 < len(values) <= MAX_DISTINCT_TO_SHOW:
            found[(table, column)] = [str(value) for value in values]

    return found


def _connection_error(exc: Exception) -> str:
    return (
        f"Error: cannot reach the database ({type(exc).__name__}: {exc}).\n"
        f"Check that the demo-postgres container is running "
        f"(docker ps) and that DATABASE_URL in .env is correct, then run "
        f"uv run python scripts/setup_database.py to verify."
    )


def _query_error(exc: Exception) -> str:
    """Return the database's own error text to the model, on purpose.

    >> Handing a raw driver error back to an LLM is normally a bad habit. Here
    >> it is the single most useful thing we can do: Postgres errors are
    >> unusually good ("column o.total does not exist ... perhaps you meant
    >> o.quantity"), and the model can act on that and fix its own query on the
    >> next turn. Replacing it with "query failed" throws away the fix.
    >>
    >> Safe because the connection string never appears in a Postgres syntax or
    >> permission error - and because the account can only read three demo
    >> tables in the first place.
    """
    return f"SQL error: {type(exc).__name__}: {exc}"
