"""The Data specialist node (CLAUDE.md §3).

Scope: the demo database (read-only) plus exact computation - the calculator
and Wolfram Alpha. See research_agent.py for why the tool sets are split rather
than merged.

>> WHY THE CALCULATOR LIVES WITH THE DATABASE AND NOT WITH RESEARCH.
>> Both of this node's jobs are "produce a number that is exactly right":
>> `SELECT SUM(...)` and `sqrt(2) * 1.4` are the same kind of task, and the
>> same prompt discipline serves both - use the tool, show the query, do not
>> compute in your head. Research's discipline is the opposite kind: find a
>> source, quote it, admit when you cannot. Grouping tools by the DISCIPLINE
>> they need, rather than by what they technically are, is what makes a
>> specialist prompt coherent enough for a small model to follow.
"""

from __future__ import annotations

from collections.abc import Awaitable, Callable

from agent.graph.context import AgentContext
from agent.graph.specialist import build_specialist_node
from agent.graph.state import AgentState

ROLE = "db"
PROMPT = "db_agent"


def build_db_node(
    context: AgentContext,
) -> Callable[[AgentState], Awaitable[AgentState]]:
    return build_specialist_node(context, role=ROLE, prompt_name=PROMPT)
