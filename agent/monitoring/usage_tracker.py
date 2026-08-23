"""Per-agent, per-provider token accounting (CLAUDE.md §11.1).

Backs `/usage`. The requirement is explicit that this is a real system and not
a stub, so the design constraint worth stating is: **every LLM call is recorded
at exactly one choke point**, in agent/llm/provider_registry.py.

>> WHY ONE CHOKE POINT MATTERS MORE THAN THE COUNTING ITSELF.
>> The failure mode of usage tracking is not a wrong number, it is a MISSING
>> one - a node that quietly uses a model nobody instrumented, so the total is
>> plausible and wrong. If every model in the system can only be obtained from
>> the registry, and the registry wraps what it hands out, then instrumentation
>> is not something a new node has to remember to do. Adding a fifth specialist
>> gets tracking for free, which is the only way it stays correct.
>>
>> ESTIMATES ARE LABELLED, NEVER SILENTLY MIXED IN.
>> Ollama and some local backends do not always return token counts. We fall
>> back to a tiktoken estimate, but every record carries `estimated`, and
>> /usage says so. A number you cannot trust is worse than no number if you do
>> not know which one you have.
"""

from __future__ import annotations

import threading
from collections import defaultdict
from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:  # avoid a hard dependency: usage tracking works without memory
    from agent.memory.base import BaseMemoryStore

# Namespace inside the long-term store where sessions are archived (§4).
USAGE_NAMESPACE = "usage"


@dataclass(frozen=True)
class TokenUsage:
    """Tokens for one LLM call."""

    prompt_tokens: int = 0
    completion_tokens: int = 0
    estimated: bool = False

    @property
    def total_tokens(self) -> int:
        return self.prompt_tokens + self.completion_tokens

    def __add__(self, other: TokenUsage) -> TokenUsage:
        return TokenUsage(
            prompt_tokens=self.prompt_tokens + other.prompt_tokens,
            completion_tokens=self.completion_tokens + other.completion_tokens,
            # "estimated" is sticky: a total containing one estimate is an
            # estimate. Rounding that away would be the exact dishonesty the
            # flag exists to prevent.
            estimated=self.estimated or other.estimated,
        )


@dataclass
class UsageRecord:
    """One LLM call, with everything /usage needs to slice by."""

    role: str
    provider: str
    model: str
    usage: TokenUsage
    cost_usd: float | None = None
    timestamp: datetime = field(default_factory=lambda: datetime.now(timezone.utc))

    def to_dict(self) -> dict[str, Any]:
        return {
            "role": self.role,
            "provider": self.provider,
            "model": self.model,
            "prompt_tokens": self.usage.prompt_tokens,
            "completion_tokens": self.usage.completion_tokens,
            "total_tokens": self.usage.total_tokens,
            "estimated": self.usage.estimated,
            "cost_usd": self.cost_usd,
            "timestamp": self.timestamp.isoformat(),
        }


@dataclass
class UsageAggregate:
    """Rolled-up numbers for one role, or one provider, or everything."""

    calls: int = 0
    usage: TokenUsage = field(default_factory=TokenUsage)
    cost_usd: float = 0.0
    has_cost: bool = False   # False => we have no pricing, so don't show $0.00

    def add(self, record: UsageRecord) -> None:
        self.calls += 1
        self.usage = self.usage + record.usage
        if record.cost_usd is not None:
            self.cost_usd += record.cost_usd
            self.has_cost = True


class UsageTracker:
    """In-memory accumulator for a session, optionally archived to long-term
    memory so `/usage --all` can look back across sessions."""

    def __init__(self, session_id: str, store: BaseMemoryStore | None = None) -> None:
        self.session_id = session_id
        self._store = store
        self._records: list[UsageRecord] = []
        # Records arrive from LangGraph worker threads; the list append and the
        # counters below must not interleave.
        self._lock = threading.Lock()

    # -- writing -----------------------------------------------------------

    def record(
        self,
        *,
        role: str,
        provider: str,
        model: str,
        usage: TokenUsage,
        cost_usd: float | None = None,
    ) -> UsageRecord:
        entry = UsageRecord(
            role=role, provider=provider, model=model, usage=usage, cost_usd=cost_usd
        )
        with self._lock:
            self._records.append(entry)
        return entry

    # -- reading -----------------------------------------------------------

    @property
    def records(self) -> list[UsageRecord]:
        with self._lock:
            return list(self._records)

    def by_role(self) -> dict[str, UsageAggregate]:
        """Totals keyed by agent role - the primary view §11.1 asks for."""
        return self._aggregate(lambda record: record.role)

    def by_provider(self) -> dict[str, UsageAggregate]:
        """Totals keyed by provider - the second view §11.1 asks for."""
        return self._aggregate(lambda record: record.provider)

    def by_role_and_provider(self) -> dict[tuple[str, str], UsageAggregate]:
        """The cross-tab, for when one role used more than one provider."""
        return self._aggregate(lambda record: (record.role, record.provider))

    def total(self) -> UsageAggregate:
        combined = UsageAggregate()
        for record in self.records:
            combined.add(record)
        return combined

    def _aggregate(self, key_of: Any) -> dict[Any, UsageAggregate]:
        buckets: dict[Any, UsageAggregate] = defaultdict(UsageAggregate)
        for record in self.records:
            buckets[key_of(record)].add(record)
        return dict(buckets)

    def is_empty(self) -> bool:
        return not self.records

    # -- persistence (§4, §11.1: "optionally persisted") --------------------

    def flush_to_store(self) -> None:
        """Archive this session's totals into long-term memory.

        Called on clean exit (`/exit`). Stores the ROLLED-UP session, not every
        call: the per-call detail is a debugging aid whose value expires with
        the session, while "this session cost 41k tokens" is the thing you
        actually want three weeks later. Writing every call would grow the
        memory database without bound for no benefit.
        """
        if self._store is None or self.is_empty():
            return

        total = self.total()
        payload = {
            "session_id": self.session_id,
            "finished_at": datetime.now(timezone.utc).isoformat(),
            "calls": total.calls,
            "prompt_tokens": total.usage.prompt_tokens,
            "completion_tokens": total.usage.completion_tokens,
            "total_tokens": total.usage.total_tokens,
            "estimated": total.usage.estimated,
            "cost_usd": round(total.cost_usd, 6) if total.has_cost else None,
            "by_role": {
                role: aggregate.usage.total_tokens
                for role, aggregate in self.by_role().items()
            },
            "by_provider": {
                provider: aggregate.usage.total_tokens
                for provider, aggregate in self.by_provider().items()
            },
        }
        self._store.put(
            key=self.session_id,
            value=_compact_json(payload),
            namespace=USAGE_NAMESPACE,
            metadata={"kind": "session_usage"},
        )

    def historical_sessions(self, limit: int = 20) -> list[dict[str, Any]]:
        """Past sessions, newest first, for `/usage --all`."""
        if self._store is None:
            return []
        import json

        sessions: list[dict[str, Any]] = []
        for record in self._store.list_all(namespace=USAGE_NAMESPACE, limit=limit):
            try:
                sessions.append(json.loads(record.value))
            except json.JSONDecodeError:
                continue
        return sessions


def _compact_json(payload: dict[str, Any]) -> str:
    import json

    return json.dumps(payload, separators=(",", ":"))
