"""Enforce the layering rule (CLAUDE.md §2).

    uv run python scripts/check_layering.py

§2's design rule is "`agent/` must never import anything from `cli/`". This
script checks it and exits non-zero if it is violated.

>> WHY A SCRIPT AND NOT JUST A SENTENCE IN THE README.
>> Because the rule is invisible at the moment it is broken. Adding `from
>> cli.console import console` inside a node makes everything work perfectly -
>> the CLI still runs, the tests still pass - and the damage only appears
>> months later when someone tries to import `agent` from a web service and
>> drags in rich, argparse and a REPL. An architectural rule nobody checks
>> mechanically is a comment, not a rule.
>>
>> It also checks the second, subtler half: `agent/` must not print. A stray
>> print() in a node corrupts the stdio MCP protocol if the code is ever run
>> inside a tool server, and it means a host cannot control its own output.
"""

from __future__ import annotations

import ast
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
AGENT_DIR = REPO_ROOT / "agent"

FORBIDDEN_IMPORT_ROOTS = {"cli"}

# print() is banned in agent/ - use the event bus (agent/monitoring/events.py).
# mcp_server/ is exempt: it is a separate process with its own stdout rules,
# and it already routes human-readable output to stderr.
BANNED_CALLS = {"print"}


def check_file(path: Path) -> list[str]:
    problems: list[str] = []
    tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
    relative = path.relative_to(REPO_ROOT)

    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                root = alias.name.split(".")[0]
                if root in FORBIDDEN_IMPORT_ROOTS:
                    problems.append(
                        f"{relative}:{node.lineno} imports {alias.name!r} - "
                        f"agent/ must not depend on {root}/ (§2)"
                    )

        elif isinstance(node, ast.ImportFrom):
            # level > 0 is a relative import, which cannot reach outside agent/.
            if node.level == 0 and node.module:
                root = node.module.split(".")[0]
                if root in FORBIDDEN_IMPORT_ROOTS:
                    problems.append(
                        f"{relative}:{node.lineno} imports from {node.module!r} - "
                        f"agent/ must not depend on {root}/ (§2)"
                    )

        elif isinstance(node, ast.Call):
            func = node.func
            if isinstance(func, ast.Name) and func.id in BANNED_CALLS:
                problems.append(
                    f"{relative}:{node.lineno} calls {func.id}() - agent/ must not "
                    f"write to stdout; publish an AgentEvent instead (§2, §11)"
                )

    return problems


def main() -> int:
    files = sorted(AGENT_DIR.rglob("*.py"))
    if not files:
        print("No Python files found under agent/ - is the repo intact?")
        return 1

    problems: list[str] = []
    for path in files:
        problems.extend(check_file(path))

    if problems:
        print(f"Layering violations ({len(problems)}):\n")
        for problem in problems:
            print(f"  {problem}")
        print("\nSee CLAUDE.md §2 and the docstring in agent/__init__.py.")
        return 1

    print(f"OK - {len(files)} files under agent/ respect the layering rule (§2):")
    print("  no imports from cli/, no direct stdout writes.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
