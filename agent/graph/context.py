"""What every graph node needs, in one object.

LangGraph nodes are `state -> partial state` functions, which leaves nowhere to
put the things a node needs but that are not conversation state: the provider
registry, the MCP connections, the memory store, the event bus.

>> THE ALTERNATIVES, AND WHY THIS ONE.
>>   * Module-level globals - works until you want two agents in one process
>>     (a test suite, a web backend serving two users), then silently shares a
>>     memory store between them.
>>   * Stuffing them into AgentState - the checkpointer would try to SERIALISE
>>     a database connection and a subprocess handle every superstep. It cannot.
>>   * LangGraph's `context_schema` - genuinely the intended mechanism, but it
>>     threads a second typed object through every signature for no benefit
>>     here, because our nodes are built by a factory anyway.
>>
>> So: build the nodes as closures over one AgentContext (see build_graph.py).
>> Dependencies are explicit, nothing global, and two agents in one process are
>> simply two contexts.
"""

from __future__ import annotations

from dataclasses import dataclass

from agent.llm.provider_registry import ProviderRegistry
from agent.mcp_client.client import MCPToolHub
from agent.memory.base import BaseMemoryStore
from agent.monitoring.events import EventBus
from agent.monitoring.usage_tracker import UsageTracker


@dataclass
class AgentContext:
    """Everything the graph needs that is not conversation state."""

    registry: ProviderRegistry
    tools: MCPToolHub
    memory: BaseMemoryStore
    bus: EventBus
    tracker: UsageTracker

    # Bounds on the plan-execute loop. Here rather than as constants in
    # supervisor.py so a host can tighten them - a web backend serving
    # strangers wants a much smaller ceiling than a local CLI.
    max_steps: int = 6
    max_revisions: int = 2
