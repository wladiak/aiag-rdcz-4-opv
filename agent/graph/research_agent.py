"""The Research specialist node (CLAUDE.md §3).

Scope: the public internet - web search (Tavily, via its hosted MCP server) and
Wikipedia. Which tools it actually gets is decided by `tool_roles` in
config/mcp_servers.json, not here; this module only names the role.

>> WHY RESEARCH AND DB ARE SEPARATE NODES RATHER THAN ONE AGENT WITH ALL THE
>> TOOLS. Two reasons that both show up immediately in practice:
>>
>>   1. TOOL CHOICE DEGRADES WITH TOOL COUNT. Handed nine tools, a model
>>      reaches for web search to answer a question about our own orders table.
>>      Handed two, it cannot. Restricting the menu is the cheapest accuracy
>>      win available in an agent.
>>   2. THE PROMPTS WANT TO SAY OPPOSITE THINGS. Research is told to search
>>      before answering and to cite sources; DB is told to inspect the schema
>>      first and to trust the database over its own memory. Merged into one
>>      prompt those become hedged general advice, and the model follows
>>      neither.

The whole implementation is the shared factory in specialist.py - see the note
there about why this file is thin on purpose.
"""

from __future__ import annotations

from collections.abc import Awaitable, Callable

from agent.graph.context import AgentContext
from agent.graph.specialist import build_specialist_node
from agent.graph.state import AgentState

ROLE = "research"
PROMPT = "research_agent"


def build_research_node(
    context: AgentContext,
) -> Callable[[AgentState], Awaitable[AgentState]]:
    return build_specialist_node(context, role=ROLE, prompt_name=PROMPT)
