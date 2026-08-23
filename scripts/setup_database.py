"""Prepare the demo database for the DB agent (CLAUDE.md §6).

    uv run python scripts/setup_database.py

Idempotent. Run it once, or any time the connection stops working.

What it does:
  1. Connects as the admin role and confirms the demo schema is there.
  2. Creates/repairs the READ-ONLY role the agent connects as.
  3. Reconnects AS THAT ROLE and proves a write is rejected.

>> STEP 3 IS THE WHOLE POINT AND IS NOT DECORATION.
>> "The agent only has read access" is a claim, and an unverified security
>> claim is a wish. This script tries an actual INSERT through the actual
>> connection string the agent will use, and fails loudly if it succeeds.
>> Grants drift - someone runs a migration as the wrong user, someone
>> recreates a table and the grant does not follow it - and the failure mode
>> is silent until an agent deletes something.
"""

from __future__ import annotations

import os
import sys

import psycopg
from dotenv import load_dotenv
from psycopg import sql

load_dotenv()

# The admin connection. Matches the demo-postgres container's POSTGRES_USER /
# POSTGRES_PASSWORD / POSTGRES_DB.
ADMIN_URL = os.environ.get("DATABASE_ADMIN_URL", "postgresql://demo:demo@localhost:5432/demo")
AGENT_URL = os.environ.get(
    "DATABASE_URL", "postgresql://demo_readonly:demo_readonly@localhost:5432/demo"
)

READONLY_USER = "demo_readonly"
READONLY_PASSWORD = "demo_readonly"


def main() -> int:
    print(f"Admin connection: {_redact(ADMIN_URL)}")
    try:
        with psycopg.connect(ADMIN_URL, connect_timeout=5) as connection:
            connection.autocommit = True  # CREATE ROLE cannot run in a transaction
            ensure_readonly_role(connection)
            report_schema(connection)
    except psycopg.OperationalError as exc:
        print(f"\nFAILED to connect as admin: {exc}")
        print("Is the demo-postgres container running?  docker ps | grep postgres")
        return 1

    return verify_readonly()


def ensure_readonly_role(connection: psycopg.Connection) -> None:
    print(f"\nEnsuring role {READONLY_USER!r} exists with SELECT-only access...")
    with connection.cursor() as cursor:
        cursor.execute("SELECT 1 FROM pg_roles WHERE rolname = %s", (READONLY_USER,))
        exists = cursor.fetchone() is not None

        # >> DDL CANNOT TAKE BOUND PARAMETERS. `ALTER ROLE x PASSWORD %s` fails
        # >> with "syntax error at or near $1" - Postgres only accepts
        # >> parameters where a VALUE is expected, and a role password in DDL
        # >> is not one. psycopg.sql.Literal does the quoting server-side-safely
        # >> instead, which is the correct fix; f-stringing the password in
        # >> would be the injection bug this whole file is about avoiding.
        verb = sql.SQL("ALTER ROLE") if exists else sql.SQL("CREATE ROLE")
        cursor.execute(
            sql.SQL("{verb} {role} LOGIN PASSWORD {password}").format(
                verb=verb,
                role=sql.Identifier(READONLY_USER),
                password=sql.Literal(READONLY_PASSWORD),
            )
        )
        print("  already existed - password reset to the documented one" if exists
              else "  created")

        role = sql.Identifier(READONLY_USER)
        for statement in (
            sql.SQL("GRANT CONNECT ON DATABASE demo TO {role}"),
            sql.SQL("GRANT USAGE ON SCHEMA public TO {role}"),
            sql.SQL("GRANT SELECT ON ALL TABLES IN SCHEMA public TO {role}"),
            # So that a table created later is readable too, without re-running.
            sql.SQL(
                "ALTER DEFAULT PRIVILEGES IN SCHEMA public "
                "GRANT SELECT ON TABLES TO {role}"
            ),
        ):
            cursor.execute(statement.format(role=role))
        print("  granted CONNECT, USAGE, SELECT (including on future tables)")


def report_schema(connection: psycopg.Connection) -> None:
    with connection.cursor() as cursor:
        cursor.execute(
            "SELECT table_name FROM information_schema.tables "
            "WHERE table_schema = 'public' ORDER BY table_name"
        )
        tables = [row[0] for row in cursor.fetchall()]

        if not tables:
            print("\nWARNING: no tables in the 'public' schema - the DB agent will "
                  "have nothing to query.")
            return

        print(f"\nTables visible to the agent ({len(tables)}):")
        for table in tables:
            cursor.execute(
                sql.SQL("SELECT COUNT(*) FROM {}").format(sql.Identifier(table))
            )
            count = cursor.fetchone()[0]  # type: ignore[index]
            print(f"  {table:<20} {count:>6} rows")


def verify_readonly() -> int:
    """Connect as the agent's own role and confirm writes are refused."""
    print(f"\nVerifying read-only, as the agent: {_redact(AGENT_URL)}")
    try:
        with psycopg.connect(AGENT_URL, connect_timeout=5) as connection:
            with connection.cursor() as cursor:
                cursor.execute("SELECT COUNT(*) FROM customers")
                print(f"  SELECT works ({cursor.fetchone()[0]} customers)")  # type: ignore[index]

            # Deliberately attempt a write. It must fail.
            try:
                with connection.cursor() as cursor:
                    cursor.execute(
                        "INSERT INTO customers (name, country) VALUES ('_probe', 'XX')"
                    )
            except psycopg.errors.InsufficientPrivilege:
                connection.rollback()
                print("  INSERT correctly refused - the role is read-only")
                return 0

            connection.rollback()
            print(
                "\n*** SECURITY PROBLEM: the agent's role was able to INSERT.\n"
                "*** It has more than SELECT. Revoke the extra grants before "
                "using the DB agent."
            )
            return 2

    except psycopg.OperationalError as exc:
        print(f"  FAILED: {exc}")
        print("  Fix DATABASE_URL in .env, then re-run this script.")
        return 1


def _redact(url: str) -> str:
    """Never print a password, even a demo one - the habit is the point."""
    if "@" not in url or "//" not in url:
        return url
    scheme, rest = url.split("//", 1)
    credentials, host = rest.split("@", 1)
    user = credentials.split(":", 1)[0]
    return f"{scheme}//{user}:***@{host}"


if __name__ == "__main__":
    sys.exit(main())
