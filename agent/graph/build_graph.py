"""Assembles the plan-execute graph (CLAUDE.md §3).

                     ┌───────────────┐
        user input ─►│  Supervisor    │◄──────────────┐
                     │  (planner)     │               │
                     └───────┬───────┘               │
                             │ route on plan[i].assignee
              ┌──────────────┼──────────────┐        │
              ▼              ▼              ▼        │
      ┌──────────────┐ ┌──────────┐   (add more      │
      │  Research    │ │    DB    │    specialists   │
      │ web/wikipedia│ │ db/wolfram│   here)         │
      └──────┬───────┘ └────┬─────┘                  │
             └──────────────┴─────────────────────────┘
                             │ plan complete
                             ▼
                    ┌───────────────────┐
                    │ Presenter / Writer │──► final answer ──► END
                    └───────────────────┘

>> ADDING A SPECIALIST IS THREE LINES, AND THAT IS THE DESIGN GOAL (§3).
>>   1. a prompt file in prompts/
>>   2. `graph.add_node("x", build_specialist_node(context, role="x", ...))`
>>      plus `graph.add_edge("x", "supervisor")`
>>   3. a `tool_roles` entry in config/mcp_servers.json scoping its tools
>> Nothing else changes - not the supervisor, not the router, not the state.
>> The router already dispatches on whatever string the plan names, and the
>> loop back to the supervisor is uniform for every specialist.
"""

from __future__ import annotations

from typing import Any

from langgraph.graph import END, START, StateGraph

from agent.graph.context import AgentContext
from agent.graph.db_agent import build_db_node
from agent.graph.presenter_agent import build_presenter_node
from agent.graph.research_agent import build_research_node
from agent.graph.state import AgentState
from agent.graph.supervisor import (
    DB_NODE,
    PRESENTER_NODE,
    RESEARCH_NODE,
    build_supervisor_node,
    route_from_supervisor,
)

SUPERVISOR_NODE = "supervisor"

# Safety net on the whole graph. max_steps bounds the PLAN; this bounds actual
# node executions, catching a routing bug that ping-pongs between two nodes.
# It is a backstop, not a design parameter - hitting it means something is
# wrong, and LangGraph raises rather than looping forever.
RECURSION_LIMIT = 40


def build_graph(context: AgentContext, checkpointer: Any = None) -> Any:
    """Compile the graph. `checkpointer` gives it short-term memory (§4)."""
    graph = StateGraph(AgentState)

    graph.add_node(SUPERVISOR_NODE, build_supervisor_node(context))
    graph.add_node(RESEARCH_NODE, build_research_node(context))
    graph.add_node(DB_NODE, build_db_node(context))
    graph.add_node(PRESENTER_NODE, build_presenter_node(context))

    graph.add_edge(START, SUPERVISOR_NODE)

    # The only branch in the graph. The supervisor has already decided and
    # written `next_node`; route_from_supervisor just reads it, so the decision
    # exists in exactly one place and /debug reports the real one.
    graph.add_conditional_edges(
        SUPERVISOR_NODE,
        route_from_supervisor,
        {
            RESEARCH_NODE: RESEARCH_NODE,
            DB_NODE: DB_NODE,
            PRESENTER_NODE: PRESENTER_NODE,
        },
    )

    # Every specialist returns to the supervisor - that loop IS plan-execute.
    graph.add_edge(RESEARCH_NODE, SUPERVISOR_NODE)
    graph.add_edge(DB_NODE, SUPERVISOR_NODE)

    graph.add_edge(PRESENTER_NODE, END)

    return graph.compile(checkpointer=checkpointer)
