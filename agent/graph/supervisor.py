"""The Supervisor node: owns the plan and the routing (CLAUDE.md §3).

This node runs more than once per turn. It is the loop's hub:

    START -> supervisor -> research/db -> supervisor -> ... -> presenter -> END

First visit it PLANS. Every later visit it REVIEWS: mark the finished step,
decide whether to continue, revise or finish, and name the next node.

>> WHY ROUTING IS A DICTIONARY LOOKUP AND ONLY *REVIEWING* USES A MODEL.
>> The textbook LLM supervisor asks the model "who should act next?" on every
>> hop. That spends a call to answer a question the plan already answers -
>> step 2 says `assignee: "db"`, so the router is `plan[i]["assignee"]`. Worse,
>> it fails SILENTLY: a mis-routed step does not error, it just quietly
>> produces a worse answer, and on a local model it is the least reliable
>> component in the system.
>>
>> So the model is used only where judgement is actually required - writing the
>> plan, and deciding after a step whether the plan still makes sense - and
>> the control flow is ordinary Python. That is also what makes /debug's
>> routing lines trustworthy: they report a decision, not a guess about one.

>> AND WHY REVIEW HAS A DETERMINISTIC FAST PATH.
>> When the last step succeeded and pending steps remain, "continue" is the
>> only sensible answer, and asking a model to confirm it costs a call per step
>> for nothing. The LLM review runs only when there is a real decision: the
>> plan is exhausted (finish? or is something missing?) or a step failed
>> (revise? or accept the failure?). Same behaviour, a fraction of the tokens.
"""

from __future__ import annotations

from collections.abc import Awaitable, Callable
from typing import Literal

from langchain_core.messages import HumanMessage, SystemMessage
from pydantic import BaseModel, Field

from agent.graph.context import AgentContext
from agent.graph.prompts import render
from agent.graph.state import AgentState, PlanStep, render_findings, render_plan
from agent.llm.structured import StructuredOutputError, structured_call
from agent.monitoring.events import EventKind

ROLE = "supervisor"

# Node names, so a typo is an ImportError rather than a silently dead edge.
RESEARCH_NODE = "research"
DB_NODE = "db"
PRESENTER_NODE = "presenter"


# -- what we ask the model for ---------------------------------------------


class PlannedStep(BaseModel):
    """One step, as the model is asked to produce it."""

    description: str = Field(
        description=(
            "A self-contained instruction addressed to the specialist. Include "
            "everything they need - they cannot see the conversation."
        )
    )
    assignee: Literal["research", "db"] = Field(
        description=(
            "'research' for the public internet (web, Wikipedia). "
            "'db' for our own database, arithmetic and exact quantities."
        )
    )


class Plan(BaseModel):
    """The supervisor's plan for this request."""

    steps: list[PlannedStep] = Field(
        default_factory=list,
        description=(
            "The steps, in order. Use as few as possible - usually one. Leave "
            "EMPTY if the request needs no lookup at all (a greeting, a "
            "question about this conversation, rewriting text the user "
            "supplied)."
        ),
    )


class Review(BaseModel):
    """The supervisor's decision after a step finished."""

    action: Literal["continue", "finish", "revise"] = Field(
        description=(
            "'continue' to run the next pending step, 'finish' to answer the "
            "user now, 'revise' to replace the remaining steps."
        )
    )
    reason: str = Field(description="One short sentence. Shown in debug output.")
    replacement_steps: list[PlannedStep] = Field(
        default_factory=list,
        description="Only when action is 'revise': the new remaining steps.",
    )


# -- the node ---------------------------------------------------------------


def build_supervisor_node(
    context: AgentContext,
) -> Callable[[AgentState], Awaitable[AgentState]]:
    """Create the supervisor node bound to this agent's dependencies."""

    async def supervisor(state: AgentState) -> AgentState:
        context.bus.emit(EventKind.NODE_START, "supervisor", role=ROLE)

        if not state.get("plan") and state.get("current_step", 0) == 0:
            return await _plan(context, state)
        return await _review(context, state)

    return supervisor


async def _plan(context: AgentContext, state: AgentState) -> AgentState:
    """First visit: turn the request into steps."""
    prompt = render(
        "supervisor_plan",
        memory_context=state.get("memory_context") or "(nothing remembered yet)",
        user_input=state["user_input"],
    )

    try:
        model = context.registry.get_model(ROLE)
        plan_result = await structured_call(model, Plan, prompt)
        steps = plan_result.steps[: context.max_steps]
    except StructuredOutputError as exc:
        # >> A PLANNING FAILURE MUST NOT BE A TURN FAILURE. If the model could
        # >> not produce a plan object, the user still asked a question. An
        # >> empty plan routes straight to the presenter, which answers from
        # >> the model's own knowledge - degraded, but an answer. The warning
        # >> goes to /debug so the cause is not invisible.
        context.bus.emit(
            EventKind.WARNING,
            f"planning failed ({exc}) - answering directly without a plan",
            role=ROLE,
        )
        steps = []

    plan: list[PlanStep] = [
        PlanStep(
            description=step.description,
            assignee=step.assignee,
            status="pending",
            result="",
        )
        for step in steps
    ]

    if not plan:
        context.bus.emit(
            EventKind.PLAN_CREATED,
            "no plan needed - answering directly",
            role=ROLE,
        )
        return AgentState(plan=[], current_step=0, next_node=PRESENTER_NODE)

    context.bus.emit(
        EventKind.PLAN_CREATED,
        f"{len(plan)} step(s)",
        role=ROLE,
        plan=render_plan(plan),
    )
    next_node = plan[0]["assignee"]
    context.bus.emit(
        EventKind.ROUTE_DECIDED, f"step 1 -> {next_node}", role=ROLE
    )
    return AgentState(plan=plan, current_step=0, next_node=next_node)


async def _review(context: AgentContext, state: AgentState) -> AgentState:
    """Later visits: record the finished step, then decide what is next."""
    plan = list(state.get("plan", []))
    index = state.get("current_step", 0)

    # The specialist that just ran left its output in `findings`; attach it to
    # the step it belongs to. Nodes cannot write to plan[i] themselves without
    # racing the supervisor for ownership of the plan.
    findings = state.get("findings", [])
    if 0 <= index < len(plan) and findings:
        latest = findings[-1]
        plan[index] = {
            **plan[index],
            "status": "failed" if _looks_like_failure(latest) else "done",
            "result": latest,
        }

    next_index = index + 1
    remaining = next_index < len(plan)
    last_failed = 0 <= index < len(plan) and plan[index]["status"] == "failed"

    # -- the deterministic fast path (see the module docstring) -------------
    if remaining and not last_failed:
        next_node = plan[next_index]["assignee"]
        context.bus.emit(
            EventKind.ROUTE_DECIDED,
            f"step {next_index + 1} -> {next_node}",
            role=ROLE,
        )
        return AgentState(plan=plan, current_step=next_index, next_node=next_node)

    # -- the genuine decision -----------------------------------------------
    revisions = state.get("revisions", 0)
    if revisions >= context.max_revisions:
        # Without this bound, a model that keeps deciding "revise" loops until
        # the recursion limit and the user gets a stack trace instead of the
        # partial answer we already have.
        context.bus.emit(
            EventKind.WARNING,
            f"revision limit ({context.max_revisions}) reached - presenting "
            f"what we have",
            role=ROLE,
        )
        return AgentState(plan=plan, current_step=next_index, next_node=PRESENTER_NODE)

    decision = await _ask_for_review(context, state, plan)

    if decision.action == "revise" and decision.replacement_steps:
        kept = plan[: index + 1]
        new_steps: list[PlanStep] = [
            PlanStep(
                description=step.description,
                assignee=step.assignee,
                status="pending",
                result="",
            )
            for step in decision.replacement_steps[: context.max_steps - len(kept)]
        ]
        if new_steps:
            revised = kept + new_steps
            context.bus.emit(
                EventKind.PLAN_REVISED,
                decision.reason,
                role=ROLE,
                plan=render_plan(revised),
            )
            next_node = new_steps[0]["assignee"]
            context.bus.emit(
                EventKind.ROUTE_DECIDED,
                f"step {len(kept) + 1} -> {next_node}",
                role=ROLE,
            )
            return AgentState(
                plan=revised,
                current_step=len(kept),
                revisions=revisions + 1,
                next_node=next_node,
            )

    if decision.action == "continue" and remaining:
        next_node = plan[next_index]["assignee"]
        context.bus.emit(
            EventKind.ROUTE_DECIDED,
            f"step {next_index + 1} -> {next_node} ({decision.reason})",
            role=ROLE,
        )
        return AgentState(plan=plan, current_step=next_index, next_node=next_node)

    context.bus.emit(
        EventKind.ROUTE_DECIDED, f"presenter ({decision.reason})", role=ROLE
    )
    return AgentState(plan=plan, current_step=next_index, next_node=PRESENTER_NODE)


async def _ask_for_review(
    context: AgentContext, state: AgentState, plan: list[PlanStep]
) -> Review:
    pending = [
        f"{index + 1}. {step['description']}"
        for index, step in enumerate(plan)
        if step["status"] == "pending"
    ]
    prompt = render(
        "supervisor_review",
        plan=render_plan(plan),
        # Spelled out rather than left for the model to infer from the [x]/[ ]
        # markers. When the answer is "none", saying so is what makes the
        # "the plan missed something" branch of the prompt reachable - the
        # model has to notice there is nothing left before it can conclude the
        # plan was incomplete.
        pending="none - every step has run" if not pending else "\n".join(pending),
        findings=render_findings(plan),
        user_input=state["user_input"],
    )
    try:
        model = context.registry.get_model(ROLE)
        return await structured_call(
            model,
            Review,
            [SystemMessage(content="You are the Supervisor."), HumanMessage(content=prompt)],
        )
    except StructuredOutputError as exc:
        # Same principle as planning: degrade to the safe option (answer with
        # what we have) rather than failing the user's turn.
        context.bus.emit(
            EventKind.WARNING, f"review failed ({exc}) - finishing", role=ROLE
        )
        return Review(action="finish", reason="review call failed")


def _looks_like_failure(result: str) -> bool:
    """Heuristic: did the specialist report that it could not do the step?

    >> A HEURISTIC, AND ONLY USED TO DECIDE WHETHER TO *THINK HARDER*.
    >> It never discards a result and never lies to the user - a false positive
    >> costs one extra supervisor review call, and a false negative just means
    >> the plan continues as normal. That is the only place a string match on
    >> model output belongs: choosing whether to spend a call, never deciding
    >> what the user is told.
    """
    if not result.strip():
        return True
    lowered = result.lower()
    return any(
        phrase in lowered
        for phrase in (
            "could not find",
            "couldn't find",
            "no results",
            "not found",
            "unable to",
            "error:",
            "i don't have access",
        )
    )


def route_from_supervisor(state: AgentState) -> str:
    """The conditional edge. Reads the decision; does not re-make it."""
    return state.get("next_node") or PRESENTER_NODE
