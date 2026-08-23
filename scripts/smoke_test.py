"""End-to-end check of the four paths through the graph (CLAUDE.md §13).

    uv run python scripts/smoke_test.py

Asks one question per path and reports which specialists actually ran:

    1. research only   - needs web/Wikipedia
    2. db only         - needs the demo database
    3. both            - must produce a two-step plan (or revise into one)
    4. calculator      - must reach our own MCP server

>> IT ASSERTS ON THE *ROUTE*, NOT ON THE ANSWER TEXT.
>> Checking that the answer contains "7" would be checking the model, which
>> changes wording between runs and between providers - a test that fails for
>> no reason gets deleted. What this repo can meaningfully assert is that the
>> plumbing works: the supervisor routed to the right specialist, the tool
>> server answered, the presenter produced something. A wrong-but-well-routed
>> answer is a prompt problem; a mis-routed one is a code problem, and only the
>> second is what a smoke test should catch.
>>
>> It costs real tokens - it makes real calls to whatever you configured. That
>> is the point: everything below the model is already unit-testable, and the
>> failures this catches (a transport that will not connect, a callback that
>> silently detached) only appear in a real run.
"""

from __future__ import annotations

import asyncio
import sys

from agent import Agent

CASES: list[tuple[str, str, set[str]]] = [
    (
        "research",
        "Who designed the Eiffel Tower, and in what year was it completed?",
        {"research"},
    ),
    (
        "db",
        "How many customers do we have in the database, and from which countries?",
        {"db"},
    ),
    (
        "both",
        "What is the population of Prague, and how many customers do we have "
        "in the database?",
        {"research", "db"},
    ),
    (
        "calculator",
        "Using the calculator tool, what is 2 to the power of 40?",
        {"db"},
    ),
]


async def main() -> int:
    # A dedicated thread and no memory extraction: a smoke test must not
    # pollute the conversation history or the user's remembered facts.
    agent = Agent(thread_id="smoke-test", extract_memories=False)

    if not agent.is_configured:
        print("Not configured yet. Run:  uv run agent --setup")
        return 1

    await agent.start()

    inventory = agent.tool_inventory()
    print("Connected MCP servers:")
    for server, tools in inventory.items():
        print(f"  {server}: {', '.join(tool['name'] for tool in tools)}")
    for name, reason in agent.tools.connection_errors.items():
        print(f"  {name}: UNREACHABLE - {reason}")
    print()

    failures = 0
    for label, question, expected in CASES:
        print(f"── {label} " + "─" * (60 - len(label)))
        print(f"Q: {question}")

        reply = await agent.ask(question)
        used = set(reply.used_specialists)

        print(f"A: {reply.answer.strip()[:400]}")
        print(f"   plan: {[(s['assignee'], s['status']) for s in reply.plan]}")

        if expected <= used:
            print(f"   PASS - routed to {sorted(used) or ['(none)']}")
        else:
            missing = sorted(expected - used)
            print(f"   FAIL - expected {sorted(expected)}, got {sorted(used)}; "
                  f"missing {missing}")
            failures += 1
        print()

    print("── usage " + "─" * 52)
    for role, aggregate in agent.tracker.by_role().items():
        marker = " (estimated)" if aggregate.usage.estimated else ""
        print(
            f"  {role:<12} {aggregate.calls:>2} calls  "
            f"{aggregate.usage.total_tokens:>7,} tokens{marker}"
        )
    total = agent.tracker.total()
    cost = f"  ${total.cost_usd:.4f}" if total.has_cost else ""
    print(f"  {'TOTAL':<12} {total.calls:>2} calls  "
          f"{total.usage.total_tokens:>7,} tokens{cost}")

    await agent.close()

    print()
    print("All paths OK." if not failures else f"{failures} case(s) failed.")
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(asyncio.run(main()))
