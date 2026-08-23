"""The Agent facade - the whole core behind one class (CLAUDE.md §2).

This is what a host application imports. The CLI uses it; a FastAPI backend
would use exactly the same three calls and get identical behaviour:

    agent = Agent()
    await agent.start()
    reply = await agent.ask("how many Czech customers do we have?")
    await agent.close()

>> WHAT THIS CLASS IS FOR, GIVEN THE GRAPH ALREADY EXISTS.
>> LangGraph gives you a compiled graph you invoke with a state dict and a
>> config. Everything AROUND that is still real work and none of it is
>> CLI-specific: opening MCP connections, wiring the provider registry to the
>> usage tracker, recalling memories before the turn and writing them after,
>> choosing a thread id. Without a facade, every host reimplements that
>> sequence - and the second implementation is subtly different, which is how
>> "the web version behaves differently from the CLI" starts.
>>
>> Note what is NOT here: no printing, no input(), no colours, no argparse.
>> Progress reaches the host through the event bus (§11) and the answer comes
>> back as a return value. That is the §2 rule made concrete - `agent/` never
>> imports `cli/`, and scripts/check_layering.py enforces it.
"""

from __future__ import annotations

import uuid
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from agent.config import DATA_DIR, ensure_data_dir, load_environment
from agent.graph.build_graph import RECURSION_LIMIT, build_graph
from agent.graph.context import AgentContext
from agent.graph.state import PlanStep, new_state
from agent.llm.provider_registry import ProviderRegistry
from agent.mcp_client.client import MCPToolHub
from agent.memory.base import BaseMemoryStore
from agent.memory.checkpointer import DEFAULT_CHECKPOINT_FILENAME, build_checkpointer
from agent.memory.extractor import MemoryExtractor, recall
from agent.memory.sqlite_store import SqliteMemoryStore
from agent.monitoring.events import EventBus, EventKind
from agent.monitoring.usage_tracker import UsageTracker

MEMORY_FILENAME = "memory.db"


@dataclass
class AgentReply:
    """One answer, plus what it took to produce it."""

    answer: str
    plan: list[PlanStep] = field(default_factory=list)
    thread_id: str = ""

    @property
    def used_specialists(self) -> list[str]:
        return sorted({step["assignee"] for step in self.plan})


class Agent:
    """The reusable agent core."""

    def __init__(
        self,
        *,
        thread_id: str | None = None,
        data_dir: Path | None = None,
        memory_store: BaseMemoryStore | None = None,
        bus: EventBus | None = None,
        extract_memories: bool = True,
    ) -> None:
        load_environment()

        directory = data_dir or ensure_data_dir()
        directory.mkdir(parents=True, exist_ok=True)

        # >> A STABLE DEFAULT THREAD ID, NOT A RANDOM ONE. LangGraph keys
        # >> checkpoints by thread, so a fresh uuid per launch would mean the
        # >> CLI never remembers the previous session's conversation - the
        # >> checkpointer would be writing history nothing ever reads. Hosts
        # >> that genuinely want isolation (a web backend, one thread per user)
        # >> pass their own.
        self.thread_id = thread_id or "cli-default"
        self.session_id = f"session-{uuid.uuid4().hex[:8]}"

        self.bus = bus or EventBus()
        self.memory: BaseMemoryStore = memory_store or SqliteMemoryStore(
            directory / MEMORY_FILENAME
        )
        self.tracker = UsageTracker(self.session_id, store=self.memory)
        self.registry = ProviderRegistry(tracker=self.tracker, bus=self.bus)
        self.tools = MCPToolHub(bus=self.bus)

        self.extractor = MemoryExtractor(
            registry=self.registry,
            store=self.memory,
            bus=self.bus,
            enabled=extract_memories,
        )

        self.context = AgentContext(
            registry=self.registry,
            tools=self.tools,
            memory=self.memory,
            bus=self.bus,
            tracker=self.tracker,
        )

        # Opened in start(), not here: it needs an event loop (aiosqlite), and
        # __init__ must stay callable from synchronous code - the CLI builds the
        # Agent before it starts the loop, and so would a test.
        self._checkpoint_path = directory / DEFAULT_CHECKPOINT_FILENAME
        self._checkpointer: Any = None
        self._graph: Any = None
        self._started = False

    # -- lifecycle ---------------------------------------------------------

    @property
    def is_configured(self) -> bool:
        """False on a first run, which is the CLI's cue to run the wizard."""
        return self.registry.is_configured()

    async def start(self) -> None:
        """Connect to the MCP servers and compile the graph."""
        if self._started:
            return
        if self._checkpointer is None:
            self._checkpointer = await build_checkpointer(self._checkpoint_path)
        await self.tools.connect()
        self._graph = build_graph(self.context, checkpointer=self._checkpointer)
        self._started = True

    async def reload_config(self) -> None:
        """Re-read both config files and reconnect. Backs `/config` (§8.1).

        Rebuilding the graph is necessary, not paranoia: the nodes are closures
        over the context, and the tool list they capture changed.
        """
        self.registry.reload()
        self.tools.reload_config()
        await self.tools.close()
        await self.tools.connect()
        self._graph = build_graph(self.context, checkpointer=self._checkpointer)
        self._started = True

    async def close(self) -> None:
        """Flush usage, close MCP subprocesses and the database handles."""
        self.tracker.flush_to_store()
        await self.tools.close()
        if self._checkpointer is not None:
            await self._checkpointer.conn.close()
            self._checkpointer = None
        self.memory.close()
        self._started = False

    # -- the one method that matters ---------------------------------------

    async def ask(self, user_input: str) -> AgentReply:
        """Answer one user turn."""
        if not self._started:
            await self.start()

        memory_context = recall(self.memory, user_input, bus=self.bus)
        state = new_state(user_input, memory_context=memory_context)

        config = {
            "configurable": {"thread_id": self.thread_id},
            "recursion_limit": RECURSION_LIMIT,
        }

        try:
            result = await self._graph.ainvoke(state, config=config)
        except Exception as exc:  # noqa: BLE001
            # >> ONE BAD TURN MUST NOT END THE SESSION. The CLI is a REPL: an
            # >> exception escaping here kills the process and takes the
            # >> conversation with it. Returning the failure as an answer lets
            # >> the user rephrase, or run /debug and try again.
            self.bus.emit(EventKind.ERROR, f"turn failed: {type(exc).__name__}: {exc}")
            return AgentReply(
                answer=(
                    f"Something went wrong while answering that "
                    f"({type(exc).__name__}: {exc}). Try /debug to see where, "
                    f"or /config if a provider is misconfigured."
                ),
                thread_id=self.thread_id,
            )

        answer = result.get("final_answer") or "(no answer produced)"
        await self.extractor.extract(user_input, answer)

        return AgentReply(
            answer=answer,
            plan=result.get("plan", []),
            thread_id=self.thread_id,
        )

    # -- introspection, for the slash commands ------------------------------

    def tool_inventory(self) -> dict[str, list[dict[str, Any]]]:
        """Tools grouped by MCP server, with their role scopes. Backs /tools."""
        grouped: dict[str, list[dict[str, Any]]] = {}
        for handle in self.tools.handles:
            grouped.setdefault(handle.server, []).append(
                {
                    "name": handle.name,
                    "description": handle.description,
                    "roles": handle.roles,
                }
            )
        return grouped

    def memories(self, limit: int = 50) -> list[Any]:
        return self.memory.list_all(namespace="facts", limit=limit)


__all__ = ["Agent", "AgentReply", "DATA_DIR"]
