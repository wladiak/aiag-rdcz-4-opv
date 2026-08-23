"""The Presenter / Writer node (CLAUDE.md §3).

The last node, and the only one whose output the user ever reads. Everything
before it wrote FOR the supervisor, in note form; this turns the notes into an
answer.

>> WHY A SEPARATE NODE INSTEAD OF LETTING THE LAST SPECIALIST ANSWER.
>> Three things that all break if you skip it:
>>
>>   1. TWO SPECIALISTS, ONE ANSWER. When a question needed both a database
>>      lookup and a web search, neither specialist saw the other's work.
>>      Somebody has to hold both, and that somebody is this node.
>>   2. VOICE. A specialist prompt optimised for "report facts tersely to your
>>      supervisor, cite sources, no pleasantries" produces exactly that -
>>      which reads like a machine log when handed to a person. The register
>>      the user should get is a different instruction, and instructions that
>>      pull in opposite directions inside one prompt get followed weakly.
>>   3. NO TOOLS ON PURPOSE. This node cannot search, cannot query, cannot
>>      calculate. Its only material is the findings, so anything it states was
>>      actually looked up - the structure itself limits the blast radius of a
>>      hallucination, rather than relying on the prompt asking nicely.
>>
>> It also handles the no-plan case: a greeting, or a question about the
>> conversation itself, routes straight here with empty findings, and the same
>> prompt answers from the conversation and memory alone.
"""

from __future__ import annotations

from collections.abc import Awaitable, Callable

from langchain_core.messages import AIMessage, HumanMessage, SystemMessage

from agent.graph.context import AgentContext
from agent.graph.prompts import render
from agent.graph.specialist import _text_of
from agent.graph.state import AgentState, render_findings
from agent.monitoring.events import EventKind

ROLE = "presenter"

# How much prior conversation to include. The findings and the prompt are
# already large; the checkpointer holds the full history regardless, so this
# only bounds what one call pays for.
HISTORY_MESSAGES = 10


def build_presenter_node(
    context: AgentContext,
) -> Callable[[AgentState], Awaitable[AgentState]]:
    async def presenter(state: AgentState) -> AgentState:
        context.bus.emit(EventKind.NODE_START, "writing the answer", role=ROLE)

        plan = state.get("plan", [])
        system_prompt = render(
            "presenter_agent",
            memory_context=state.get("memory_context") or "(nothing remembered yet)",
            user_input=state["user_input"],
            findings=render_findings(plan),
        )

        # The conversation history matters here and nowhere else: "what did you
        # just say?" and "make that shorter" are answerable only from it. The
        # specialists deliberately do not get it (see specialist.py).
        history = list(state.get("messages", []))[-HISTORY_MESSAGES:]

        try:
            model = context.registry.get_model(ROLE)
            reply = await model.ainvoke(
                [SystemMessage(content=system_prompt), *history,
                 HumanMessage(content=state["user_input"])]
            )
            answer = _text_of(reply).strip()
        except Exception as exc:  # noqa: BLE001
            # The last node in the graph. If it fails there is nothing further
            # to fall back to, so hand over the raw findings rather than
            # nothing - an ugly answer beats a traceback.
            context.bus.emit(EventKind.ERROR, f"presenter failed: {exc}", role=ROLE)
            raw = render_findings(plan)
            answer = (
                f"I could not compose a final answer ({exc}). Here is what the "
                f"team found:\n\n{raw}"
            )

        if not answer:
            answer = "I was not able to produce an answer for that."

        context.bus.emit(EventKind.NODE_END, f"{len(answer)} chars", role=ROLE)

        # Both `final_answer` (what the host prints) and `messages` (what the
        # checkpointer carries into the next turn) - the pair of them is what
        # makes the conversation continuous.
        return AgentState(
            final_answer=answer,
            messages=[
                HumanMessage(content=state["user_input"]),
                AIMessage(content=answer),
            ],
        )

    return presenter
