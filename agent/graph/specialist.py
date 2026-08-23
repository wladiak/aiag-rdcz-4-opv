"""The shared body of every specialist node (CLAUDE.md §3).

research_agent.py and db_agent.py are each ten lines on top of this, because
they differ in exactly three things: their role name (which picks their LLM
provider and their tool scope), their prompt file, and nothing else.

>> WHY A FACTORY RATHER THAN TWO SIMILAR FILES.
>> §3 wants the graph "genuinely extensible: adding a new specialist should
>> mean adding a new node + edge, not restructuring the graph". That promise is
>> only real if adding one is cheap. With this factory a fifth specialist is a
>> prompt file, a config line scoping its tools, and one `add_node` call. With
>> two hand-written copies it would be a third copy - and the day someone fixes
>> a bug in one of them, the others keep it.

>> WHY EACH SPECIALIST RUNS ITS OWN AGENT LOOP WITH ITS OWN MESSAGE LIST.
>> This is the one thing that genuinely needs sub-agents rather than one big
>> prompt. A research step can burn five searches at several thousand
>> characters each; a db step accumulates schema dumps and failed SQL. All of
>> that noise stays INSIDE the specialist's loop, and only the condensed
>> finding comes back to the graph. That is not tidiness - it is the difference
>> between a multi-step run that fits in the context window and one that dies
>> halfway through with the supervisor having forgotten its own plan.
"""

from __future__ import annotations

from collections.abc import Awaitable, Callable

from langchain.agents import create_agent
from langchain.agents.middleware import ModelCallLimitMiddleware
from langchain_core.messages import AIMessage, HumanMessage

from agent.graph.context import AgentContext
from agent.graph.prompts import render
from agent.graph.state import AgentState
from agent.monitoring.events import EventKind

# How many model calls one specialist may make on one step. A ReAct loop with
# a flaky tool will otherwise call it forever; this turns "hangs and bills you"
# into "reports what it managed to find".
MAX_MODEL_CALLS_PER_STEP = 8


def build_specialist_node(
    context: AgentContext,
    *,
    role: str,
    prompt_name: str,
) -> Callable[[AgentState], Awaitable[AgentState]]:
    """Create a tool-using specialist node for one role."""

    async def specialist(state: AgentState) -> AgentState:
        step_index = state.get("current_step", 0)
        plan = state.get("plan", [])

        if not (0 <= step_index < len(plan)):
            # Defensive: the supervisor owns current_step, so this means a bug
            # in routing rather than anything the user did. Report it as a
            # finding so the turn still completes.
            return AgentState(
                findings=[f"Error: {role} was routed to a step that does not exist."]
            )

        step = plan[step_index]
        context.bus.emit(
            EventKind.NODE_START, step["description"], role=role, step=step_index + 1
        )

        tools = context.tools.tools_for_role(role)
        prior = _prior_findings(plan, step_index)

        system_prompt = render(
            prompt_name,
            tool_list=_describe_tools(tools),
            prior_findings=prior,
            step=step["description"],
        )

        try:
            model = context.registry.get_model(role)
        except Exception as exc:  # noqa: BLE001 - reported as a finding, below
            message = f"Error: no usable model for the {role} role ({exc})."
            context.bus.emit(EventKind.ERROR, message, role=role)
            return AgentState(findings=[message])

        if not tools:
            # >> NO TOOLS IS A DEGRADED MODE, NOT A CRASH. The MCP server may
            # >> be down, or nothing may be scoped to this role yet. Running the
            # >> model without tools still produces something, and the prompt
            # >> already forbids inventing facts - so the usual outcome is an
            # >> honest "I could not look this up", which the supervisor can act
            # >> on. Refusing to run would lose the whole turn instead.
            context.bus.emit(
                EventKind.WARNING,
                f"no tools available to {role} - answering without them",
                role=role,
            )
            reply = await model.ainvoke(
                [
                    HumanMessage(content=system_prompt),
                ]
            )
            finding = _text_of(reply)
        else:
            executor = create_agent(
                model=model,
                tools=tools,
                system_prompt=system_prompt,
                middleware=[
                    ModelCallLimitMiddleware(
                        run_limit=MAX_MODEL_CALLS_PER_STEP,
                        # "end" not "error": hitting the ceiling should return
                        # the partial work, not throw away the turn.
                        exit_behavior="end",
                    )
                ],
                name=f"{role}_agent",
            )
            result = await executor.ainvoke(
                {"messages": [HumanMessage(content=step["description"])]}
            )
            finding = _last_ai_text(result.get("messages", []))

        finding = finding.strip() or f"({role} produced no output for this step)"

        context.bus.emit(
            EventKind.NODE_END,
            f"{len(finding)} chars",
            role=role,
            preview=finding[:200],
        )

        # Only `findings` is returned. The specialist does NOT write to `plan` -
        # the supervisor attaches this result to the right step on its next
        # visit. One writer per field is what keeps concurrent steps safe.
        return AgentState(findings=[finding])

    return specialist


def _prior_findings(plan: list, step_index: int) -> str:
    """Earlier steps' results, so step 2 can build on step 1."""
    done = [
        f"- ({step['assignee']}) {step['description']}\n  {step['result']}"
        for step in plan[:step_index]
        if step.get("result")
    ]
    return "\n".join(done) if done else "(none - this is the first step)"


def _describe_tools(tools: list) -> str:
    """The tool list for the prompt.

    The model also receives the tool schemas through the API's own tool-calling
    channel, so this is redundant in principle. In practice, naming the tools
    in the system prompt measurably improves whether small models remember to
    use them at all - and it is what makes "call database_schema first" a
    sentence the model can connect to something concrete.
    """
    if not tools:
        return "(none available right now - say so if the step needs one)"
    return "\n".join(f"- `{tool.name}`: {tool.description}" for tool in tools)


def _text_of(message: object) -> str:
    content = getattr(message, "content", "")
    if isinstance(content, str):
        return content
    # Some providers return content as a list of typed blocks.
    if isinstance(content, list):
        return "\n".join(
            block.get("text", "")
            for block in content
            if isinstance(block, dict) and block.get("type") == "text"
        )
    return str(content)


def _last_ai_text(messages: list) -> str:
    """The final assistant message of the sub-agent's loop - its report.

    Walks backwards for the last AIMessage with actual text: the true last
    message may be a tool result, and an AIMessage that only carries tool_calls
    has empty content.
    """
    for message in reversed(messages):
        if isinstance(message, AIMessage):
            text = _text_of(message)
            if text.strip():
                return text
    return ""
