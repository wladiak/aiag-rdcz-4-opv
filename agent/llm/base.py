"""What every LLM provider must look like (CLAUDE.md §7).

The registry (provider_registry.py) reads config/llm_providers.json and turns
each entry into one of these. The graph then asks the registry for "the model
for the research role" and gets back a LangChain `BaseChatModel` - it never
learns which vendor answered.

>> WHY LANGCHAIN'S BaseChatModel IS THE COMMON CURRENCY, RATHER THAN OUR OWN
>> `generate(prompt) -> str` INTERFACE.
>> Because the agent needs TOOL CALLING, and tool calling is where provider
>> differences are worst - OpenAI wants {"type":"function","function":{...}},
>> Anthropic wants input_schema, Ollama wants something else again (the
>> reference repo's CLAUDE.md documents exactly this pain). A hand-rolled
>> interface would have to re-solve that translation for every provider we add.
>> `bind_tools()` already has, so a provider's job here is reduced to: build a
>> configured chat model, and say honestly whether it is usable right now.
>>
>> The abstraction we DO own is provider *selection and lifecycle* - what is
>> enabled, which key it needs, whether it is reachable, what it costs. That is
>> the part LangChain has no opinion about and the part §7 cares about.
"""

from __future__ import annotations

import abc
from dataclasses import dataclass, field
from typing import Any

from langchain_core.language_models import BaseChatModel


@dataclass
class ProviderSpec:
    """One entry from config/llm_providers.json, parsed.

    Mirrors the JSON shape in §7 with two additions: `pricing`, so /usage can
    report money as well as tokens, and `extra`, so a provider-specific knob
    (say, `num_ctx` for Ollama) can be set from config without this dataclass
    growing a field per vendor.
    """

    name: str
    enabled: bool = True
    default_model: str = ""
    api_key_env: str | None = None
    base_url: str | None = None
    # {"input_per_1m": 2.50, "output_per_1m": 10.00} - USD per million tokens.
    pricing: dict[str, float] = field(default_factory=dict)
    extra: dict[str, Any] = field(default_factory=dict)

    @classmethod
    def from_json(cls, name: str, payload: dict[str, Any]) -> ProviderSpec:
        known = {"enabled", "default_model", "api_key_env", "base_url", "pricing"}
        return cls(
            name=name,
            enabled=bool(payload.get("enabled", True)),
            default_model=str(payload.get("default_model", "")),
            api_key_env=payload.get("api_key_env"),
            base_url=payload.get("base_url"),
            pricing=dict(payload.get("pricing", {})),
            # Anything we did not recognise is kept, not dropped. Silently
            # discarding a key the user carefully added to the config is a
            # deeply annoying way to spend an afternoon.
            extra={key: value for key, value in payload.items() if key not in known},
        )

    def to_json(self) -> dict[str, Any]:
        """Round-trip back to config form (the setup wizard rewrites the file)."""
        payload: dict[str, Any] = {"enabled": self.enabled}
        if self.default_model:
            payload["default_model"] = self.default_model
        if self.api_key_env:
            payload["api_key_env"] = self.api_key_env
        if self.base_url:
            payload["base_url"] = self.base_url
        if self.pricing:
            payload["pricing"] = self.pricing
        payload.update(self.extra)
        return payload


class ProviderUnavailable(RuntimeError):
    """This provider cannot serve a request, and why.

    Raised instead of returning None so the reason travels with the failure.
    "openai is not available" sends you to the wrong place; "OPENAI_API_KEY is
    not set - run /config" sends you to the right one.
    """


class BaseLLMProvider(abc.ABC):
    """A configured, buildable LLM backend."""

    def __init__(self, spec: ProviderSpec) -> None:
        self.spec = spec

    @property
    def name(self) -> str:
        return self.spec.name

    @abc.abstractmethod
    def check_availability(self) -> str | None:
        """None if usable; otherwise a human-readable reason it is not.

        >> Called by the setup wizard, by /tools and before the first real
        >> request - so it must be CHEAP and must not raise. An availability
        >> check that costs a network round-trip per call gets removed from the
        >> hot path by the next person, and then nothing checks anything.
        """

    @abc.abstractmethod
    def build_model(self, model: str | None = None, **kwargs: Any) -> BaseChatModel:
        """Return a chat model, defaulting to `spec.default_model`.

        Raises ProviderUnavailable if it cannot.
        """

    # -- shared helpers ----------------------------------------------------

    def resolve_model_name(self, model: str | None) -> str:
        chosen = model or self.spec.default_model
        if not chosen:
            raise ProviderUnavailable(
                f"Provider {self.name!r} has no default_model set in "
                f"config/llm_providers.json and none was requested."
            )
        return chosen

    def estimate_cost(self, prompt_tokens: int, completion_tokens: int) -> float | None:
        """USD for one call, or None when no pricing is configured.

        None rather than 0.0, deliberately: a local Ollama model genuinely
        costs nothing, but an OpenAI call with no pricing block configured also
        would report 0.0, and those must not look the same in /usage.
        """
        if not self.spec.pricing:
            return None
        input_rate = self.spec.pricing.get("input_per_1m", 0.0)
        output_rate = self.spec.pricing.get("output_per_1m", 0.0)
        return (prompt_tokens * input_rate + completion_tokens * output_rate) / 1_000_000

    def describe(self) -> str:
        reason = self.check_availability()
        status = "ready" if reason is None else f"unavailable ({reason})"
        return f"{self.name} [{self.spec.default_model or 'no default model'}] - {status}"
