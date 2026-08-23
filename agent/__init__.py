"""Agent Core - the reusable layer (CLAUDE.md §2).

Everything an application needs to run the agent lives under this package: the
LangGraph plan-execute graph, memory, the LLM provider registry, the MCP client
and the usage tracker.

>> THE ONE INVARIANT OF THIS PACKAGE: it must never import from `cli`.
>> That is what makes it embeddable - a FastAPI wrapper, a Discord bot or a
>> test harness can `from agent import Agent` and get exactly the behaviour the
>> CLI has, with no CLI machinery attached. Anything that needs to *talk to a
>> human* (printing, prompting, colours) is expressed as a callback the host
>> supplies, never as a `print()` in here.
>>
>> There is a test for this in scripts/check_layering.py - it greps the package
>> for `import cli` and fails the build. An architectural rule nobody checks is
>> a comment, not a rule.
"""

from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:  # pragma: no cover - import-time only for type checkers
    from agent.core import Agent, AgentReply

__all__ = ["Agent", "AgentReply"]


def __getattr__(name: str) -> Any:
    """Expose `agent.Agent` without importing the graph at package-import time.

    >> WHY LAZY. Importing `agent.core` pulls in LangGraph and every provider
    >> binding - a second or two of import time and a lot of memory. Plenty of
    >> code only wants `agent.config` (the setup wizard, the MCP server, a
    >> script that reads the usage log), and none of it should pay for the
    >> graph. PEP 562 module __getattr__ gives us the tidy `from agent import
    >> Agent` spelling without the cost.
    """
    if name in __all__:
        from agent import core

        return getattr(core, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
