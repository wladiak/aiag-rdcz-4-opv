"""The debug event bus (CLAUDE.md §11, `/debug`).

`/debug` has to print "each step the agent takes in real time - tool calls
(with arguments), which LLM/provider is invoked, and intermediate plan/routing
decisions". The agent core is where all of that happens, and the agent core is
forbidden from printing (§2).

>> SO THE CORE EMITS, THE HOST DECIDES.
>> Every interesting moment inside `agent/` publishes an AgentEvent to a bus.
>> The CLI subscribes and renders; a web backend would stream the same events
>> over a websocket; a test asserts on them. Nobody has to scrape stdout, and
>> `agent/` still contains zero `print()`.
>>
>> The bus is ALWAYS running, whether or not /debug is on. Toggling /debug
>> subscribes and unsubscribes a renderer - it does not turn instrumentation on
>> and off. That is deliberate: the bug you want to see is the one that already
>> happened, and an event stream that only exists while you are watching is one
>> you can never turn on in time. Cost is a few dataclasses per turn.
>>
>> Distinct from agent/monitoring/usage_tracker.py on purpose (§11.1): this is
>> the live trace of what is happening NOW, that is the aggregated bill. They
>> read the same underlying LLM calls and answer different questions.
"""

from __future__ import annotations

import time
from collections.abc import Callable
from dataclasses import dataclass, field
from enum import Enum
from typing import Any


class EventKind(str, Enum):
    """What happened. `str`-valued so it renders and serialises readably."""

    PLAN_CREATED = "plan_created"        # supervisor produced a plan
    PLAN_REVISED = "plan_revised"        # supervisor changed it mid-run
    ROUTE_DECIDED = "route_decided"      # supervisor picked a specialist
    NODE_START = "node_start"            # a graph node began
    NODE_END = "node_end"                # a graph node finished
    LLM_CALL = "llm_call"                # about to hit a provider
    LLM_RESULT = "llm_result"            # provider answered (carries usage)
    TOOL_CALL = "tool_call"              # about to run an MCP tool
    TOOL_RESULT = "tool_result"          # tool answered
    MEMORY_READ = "memory_read"
    MEMORY_WRITE = "memory_write"
    WARNING = "warning"                  # degraded but continuing
    ERROR = "error"


@dataclass
class AgentEvent:
    """One thing that happened, with enough context to render a trace line."""

    kind: EventKind
    message: str
    role: str | None = None          # which agent role (supervisor/research/...)
    detail: dict[str, Any] = field(default_factory=dict)
    timestamp: float = field(default_factory=time.time)

    def summary(self) -> str:
        """A single line, for a terminal trace."""
        who = f"[{self.role}] " if self.role else ""
        return f"{who}{self.kind.value}: {self.message}"


Subscriber = Callable[[AgentEvent], None]


class EventBus:
    """Synchronous fan-out to zero or more subscribers.

    Synchronous because /debug is meant to print a step *as it happens*, and
    handing events to a queue drained later reorders them relative to the
    agent's own output - which turns a trace into a puzzle.
    """

    def __init__(self) -> None:
        self._subscribers: list[Subscriber] = []

    def subscribe(self, subscriber: Subscriber) -> Callable[[], None]:
        """Register a listener; returns the function that unregisters it.

        Returning an unsubscribe closure rather than exposing `unsubscribe()`
        means the caller cannot accidentally remove somebody else's listener,
        and `/debug` off is just calling the thing `/debug` on handed you.
        """
        self._subscribers.append(subscriber)

        def unsubscribe() -> None:
            if subscriber in self._subscribers:
                self._subscribers.remove(subscriber)

        return unsubscribe

    def publish(self, event: AgentEvent) -> None:
        """Deliver to every subscriber.

        >> A broken subscriber must never take the agent down with it. The
        >> renderer is UI code in someone else's layer; if it throws, the right
        >> outcome is a missing trace line, not a failed answer to the user.
        """
        for subscriber in list(self._subscribers):
            try:
                subscriber(event)
            except Exception:  # noqa: BLE001 - see the note above
                pass

    # -- ergonomic shorthands used throughout agent/ ------------------------

    def emit(
        self,
        kind: EventKind,
        message: str,
        *,
        role: str | None = None,
        **detail: Any,
    ) -> None:
        """`bus.emit(EventKind.TOOL_CALL, "calculator", role="db", args={...})`"""
        self.publish(AgentEvent(kind=kind, message=message, role=role, detail=detail))


# A module-level default bus, so code that does not care about wiring can just
# import it. The Agent creates its own instance and passes it explicitly; this
# one exists so a standalone script or notebook is not forced to.
default_bus = EventBus()
