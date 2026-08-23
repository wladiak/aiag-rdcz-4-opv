"""The state every graph node reads and writes (CLAUDE.md §3).

In LangGraph a node is `state -> partial state`, and the reducers on this
TypedDict decide how those partials merge. Getting the reducers right IS the
design work; the nodes themselves are then almost trivial.

>> WHY THE PLAN IS A LIST OF OBJECTS AND NOT A STRING.
>> The tempting version is `plan: str` holding markdown the supervisor wrote.
>> It reads nicely in a log and it is useless to route on: to run a step you
>> need to know WHICH specialist owns it and WHETHER it is finished, and
>> re-deriving that by parsing prose on every turn means an LLM call (slow,
>> and wrong sometimes) or a regex (wrong more often). Structured steps make
>> routing a dictionary lookup, and "is the plan complete" a boolean, which is
>> also what makes the whole thing inspectable in /debug.
"""

from __future__ import annotations

import operator
from typing import Annotated, Any, Literal, TypedDict

from langchain_core.messages import AnyMessage
from langgraph.graph.message import add_messages

# Who can own a step. Kept in sync with AGENT_ROLES minus the two that are not
# step executors: the supervisor plans, the presenter writes the answer.
Specialist = Literal["research", "db"]

StepStatus = Literal["pending", "done", "failed"]


class PlanStep(TypedDict):
    """One unit of work the supervisor assigned to one specialist."""

    description: str      # written FOR the specialist - it is their instruction
    assignee: Specialist
    status: StepStatus
    result: str           # what the specialist found; "" until it runs


class AgentState(TypedDict, total=False):
    """The graph's working state for one turn.

    Persisted by the checkpointer after every superstep (agent/memory/
    checkpointer.py), which is what makes a plan survive a restart.
    """

    # -- conversation ------------------------------------------------------
    # add_messages is LangGraph's reducer: nodes return only the NEW messages
    # and it appends them, deduplicating by id. Without it, a node returning
    # `messages` would REPLACE the history - which is the single most common
    # way to build an agent with amnesia.
    messages: Annotated[list[AnyMessage], add_messages]

    # The current turn's question, kept separately from `messages` so a node
    # can see the actual request without walking the history to find it.
    user_input: str

    # -- the plan ----------------------------------------------------------
    # No reducer: the supervisor is the single writer, so last-write-wins is
    # correct and a merge reducer would only hide bugs where two nodes both
    # think they own the plan.
    plan: list[PlanStep]
    current_step: int
    revisions: int              # bounded, see supervisor.py

    # Which node runs next. The conditional edge reads this rather than
    # recomputing the decision - so /debug shows exactly what was decided, and
    # the routing logic exists in one place.
    next_node: str

    # -- accumulated results ----------------------------------------------
    # operator.add so parallel specialists (a future fan-out with Send) append
    # rather than clobber each other. It costs nothing today and is the
    # difference between "add a parallel step" being a one-line change and a
    # debugging session.
    findings: Annotated[list[str], operator.add]

    # -- memory (§4) -------------------------------------------------------
    # Long-term memories relevant to this turn, already rendered for a prompt.
    # Retrieved once by the supervisor and reused, rather than each node
    # hitting the store with its own guess at a query.
    memory_context: str

    # -- output ------------------------------------------------------------
    final_answer: str

    # Free-form diagnostics for /debug. Never shown to the user.
    scratch: dict[str, Any]


def new_state(user_input: str, memory_context: str = "") -> AgentState:
    """A fresh state for one user turn.

    Note what is NOT reset: `messages`, which the checkpointer carries over
    from the previous turn in the same thread. Everything plan-related IS
    reset - a new question gets a new plan, and leaving the old one in place
    is how you get an agent that answers the previous question.
    """
    return AgentState(
        user_input=user_input,
        messages=[],
        plan=[],
        current_step=0,
        revisions=0,
        next_node="",
        findings=[],
        memory_context=memory_context,
        final_answer="",
        scratch={},
    )


def render_plan(plan: list[PlanStep]) -> str:
    """The plan as text, for a prompt or for /debug."""
    if not plan:
        return "(no plan yet)"
    symbols = {"pending": "[ ]", "done": "[x]", "failed": "[!]"}
    return "\n".join(
        f"{index + 1}. {symbols.get(step['status'], '[ ]')} "
        f"({step['assignee']}) {step['description']}"
        for index, step in enumerate(plan)
    )


def render_findings(plan: list[PlanStep]) -> str:
    """Everything the specialists found, for the presenter's prompt."""
    completed = [step for step in plan if step["status"] == "done" and step["result"]]
    if not completed:
        return "(no findings)"
    return "\n\n".join(
        f"--- Step {index + 1} ({step['assignee']}): {step['description']}\n"
        f"{step['result']}"
        for index, step in enumerate(plan)
        if step in completed
    )
