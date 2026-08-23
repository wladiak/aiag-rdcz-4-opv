-- Read-only role for the DB Sub-Agent's Postgres Tool.
-- Runs after init.sql (see docker-compose.yml mount order), so the tables exist.
-- Enforces the CLAUDE.md guardrail at the database level, not just in the prompt.

CREATE USER demo_readonly WITH PASSWORD 'demo_readonly';

GRANT CONNECT ON DATABASE demo TO demo_readonly;
GRANT USAGE ON SCHEMA public TO demo_readonly;
GRANT SELECT ON ALL TABLES IN SCHEMA public TO demo_readonly;

-- Cover any table added to the schema later by the demo owner.
ALTER DEFAULT PRIVILEGES IN SCHEMA public GRANT SELECT ON TABLES TO demo_readonly;

-- No object creation, no writes.
REVOKE CREATE ON SCHEMA public FROM demo_readonly;
