"""The single place a model can come from (CLAUDE.md §7, §11.1, §14).

Reads config/llm_providers.json and answers one question for the graph:

    "give me the model for the RESEARCH role"

The graph never names a vendor. §14 puts it as a rule: config JSON is the
source of truth for what providers exist, and agent logic asks the registry.

>> THIS CLASS IS ALSO THE USAGE-TRACKING CHOKE POINT, AND THAT IS NOT AN
>> ACCIDENT OF LAYOUT. §11.1 needs every LLM call counted. Rather than trusting
>> four graph nodes to each attach a callback, `get_model()` attaches it on the
>> way out. A node physically cannot obtain an untracked model without
>> importing a provider directly - which is the thing §14 forbids anyway. One
>> rule enforcing two requirements.

Config shape (see config/llm_providers.example.json):

    {
      "providers": {
        "openai": { "enabled": true, "type": "openai",
                    "api_key_env": "OPENAI_API_KEY",
                    "default_model": "gpt-4.1",
                    "pricing": { "input_per_1m": 2.5, "output_per_1m": 10.0 } },
        "ollama": { "enabled": true, "base_url": "http://localhost:11434",
                    "default_model": "llama3.1:8b" }
      },
      "roles": {
        "supervisor": { "provider": "openai" },
        "research":   { "provider": "openai", "model": "gpt-4.1-mini" },
        "db":         { "provider": "ollama" },
        "presenter":  { "provider": "openai" }
      }
    }

`type` is optional and defaults to the entry's key, which is what lets you have
two OpenAI-compatible entries ("openai" and "openrouter") with different keys
and base URLs.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

from langchain_core.language_models import BaseChatModel

from agent.config import (
    AGENT_ROLES,
    LLM_PROVIDERS_PATH,
    load_environment,
    read_json,
    write_json,
)
from agent.llm.base import BaseLLMProvider, ProviderSpec, ProviderUnavailable
from agent.llm.gemini_provider import GeminiProvider
from agent.llm.huggingface_local import HuggingFaceLocalProvider
from agent.llm.ollama_provider import OllamaProvider
from agent.llm.openai_provider import OpenAIProvider
from agent.llm.tracking import UsageTrackingCallback
from agent.monitoring.events import EventBus, EventKind, default_bus
from agent.monitoring.usage_tracker import UsageTracker

# The only hard-coded mapping in the system: provider TYPE -> the class that
# implements it. Adding a vendor is one import and one line here, plus a JSON
# entry - no change to the graph, the CLI or the wizard.
PROVIDER_TYPES: dict[str, type[BaseLLMProvider]] = {
    "openai": OpenAIProvider,
    "gemini": GeminiProvider,
    "ollama": OllamaProvider,
    "huggingface": HuggingFaceLocalProvider,
}


class ProviderRegistry:
    """Providers and role assignments, loaded from JSON."""

    def __init__(
        self,
        *,
        config_path: Path = LLM_PROVIDERS_PATH,
        tracker: UsageTracker | None = None,
        bus: EventBus | None = None,
    ) -> None:
        # >> LOAD .env HERE, NOT ONLY IN Agent.__init__.
        # >> Idempotent (python-dotenv will not override a variable that is
        # >> already set), and it removes a genuinely confusing failure: build a
        # >> ProviderRegistry on its own - which the setup wizard, a test and any
        # >> diagnostic script all do - and without this every provider reports
        # >> "OPENAI_API_KEY is not set" while the key sits in .env two
        # >> directories up. The component that reads secrets should be the one
        # >> that ensures they are loaded.
        load_environment()

        self.config_path = config_path
        self._tracker = tracker
        self._bus = bus or default_bus

        self._providers: dict[str, BaseLLMProvider] = {}
        self._roles: dict[str, dict[str, Any]] = {}
        # Built models are cached per (role, model): constructing a ChatOpenAI
        # is cheap, but a HuggingFaceLocal holds 16 GB of weights, and building
        # a second one per turn would OOM the card on turn two.
        self._model_cache: dict[tuple[str, str | None], BaseChatModel] = {}

        self.reload()

    # -- loading -----------------------------------------------------------

    def reload(self) -> None:
        """Re-read the config from disk.

        Called on construction and again by /config after the wizard rewrites
        the file - which is what makes the wizard re-runnable "without
        restarting the CLI" (§8.1).
        """
        payload = read_json(self.config_path)

        self._providers = {}
        for name, entry in (payload.get("providers") or {}).items():
            spec = ProviderSpec.from_json(name, entry)
            provider_type = str(entry.get("type", name)).lower()
            provider_class = PROVIDER_TYPES.get(provider_type)

            if provider_class is None:
                self._bus.emit(
                    EventKind.WARNING,
                    f"Unknown provider type {provider_type!r} for entry {name!r} - "
                    f"skipping. Known types: {', '.join(sorted(PROVIDER_TYPES))}",
                )
                continue

            self._providers[name] = provider_class(spec)

        self._roles = dict(payload.get("roles") or {})
        self._model_cache.clear()

    def is_configured(self) -> bool:
        """True when the config is complete enough to skip the wizard (§8.1).

        Complete means: the file exists, at least one provider is actually
        usable, and every role points at one of them. A config naming a role's
        provider that no longer exists is INCOMPLETE, not broken-at-runtime -
        the wizard should offer to fix it rather than the graph exploding on
        the first turn.
        """
        if not self._providers or not self._roles:
            return False
        if not self.available_providers():
            return False
        return all(
            self._roles.get(role, {}).get("provider") in self._providers
            for role in AGENT_ROLES
        )

    # -- inspection --------------------------------------------------------

    @property
    def providers(self) -> dict[str, BaseLLMProvider]:
        return dict(self._providers)

    def available_providers(self) -> dict[str, BaseLLMProvider]:
        """Only the ones that could serve a request right now."""
        return {
            name: provider
            for name, provider in self._providers.items()
            if provider.check_availability() is None
        }

    def role_assignments(self) -> dict[str, dict[str, Any]]:
        return dict(self._roles)

    def provider_for_role(self, role: str) -> str | None:
        return self._roles.get(role, {}).get("provider")

    def model_name_for_role(self, role: str) -> str | None:
        assignment = self._roles.get(role, {})
        explicit = assignment.get("model")
        if explicit:
            return str(explicit)
        provider_name = assignment.get("provider")
        provider = self._providers.get(str(provider_name))
        return provider.spec.default_model if provider else None

    def describe(self) -> list[str]:
        return [provider.describe() for provider in self._providers.values()]

    # -- the thing the graph actually calls ---------------------------------

    def get_model(self, role: str, **kwargs: Any) -> BaseChatModel:
        """The chat model for an agent role, instrumented for §11.1.

        Raises ProviderUnavailable with an actionable message rather than
        returning None - see the note in agent/llm/base.py.
        """
        assignment = self._roles.get(role)
        if not assignment:
            raise ProviderUnavailable(
                f"No provider assigned to the {role!r} role. Run /config to "
                f"choose one."
            )

        provider_name = str(assignment.get("provider", ""))
        provider = self._providers.get(provider_name)
        if provider is None:
            raise ProviderUnavailable(
                f"Role {role!r} is assigned to provider {provider_name!r}, which "
                f"is not defined in {self.config_path.name}. Run /config."
            )

        model_name = assignment.get("model") or provider.spec.default_model
        cache_key = (role, model_name)

        if cache_key not in self._model_cache:
            model = provider.build_model(model_name, **kwargs)
            self._model_cache[cache_key] = self._instrument(
                model, role=role, provider=provider, model_name=model_name
            )

        return self._model_cache[cache_key]

    def _instrument(
        self,
        model: BaseChatModel,
        *,
        role: str,
        provider: BaseLLMProvider,
        model_name: str,
    ) -> BaseChatModel:
        """Attach the usage/debug callback to a freshly built model."""
        if self._tracker is None:
            return model

        callback = UsageTrackingCallback(
            tracker=self._tracker,
            bus=self._bus,
            role=role,
            provider=provider.name,
            model=model_name,
            cost_fn=provider.estimate_cost,
        )
        # >> SET THE MODEL'S `callbacks` FIELD - DO NOT USE with_config().
        # >>
        # >> `model.with_config(callbacks=[cb])` is the idiomatic-looking
        # >> spelling and it silently loses the callback here. It returns a
        # >> RunnableBinding wrapping the model; calling `.bind_tools()` on THAT
        # >> produces a fresh `_ChatModelBinding` whose config is `{}`. The
        # >> callback is simply gone, with no error.
        # >>
        # >> This was not theoretical - it is how the first end-to-end run of
        # >> this project behaved. /usage reported ONLY the presenter's tokens,
        # >> because the presenter is the one node that calls the model plainly.
        # >> The supervisor (bind_tools, for structured output) and both
        # >> specialists (bind_tools, inside create_agent) each went completely
        # >> unmetered, and the total looked entirely plausible. That is exactly
        # >> the failure mode the choke-point design was meant to prevent.
        # >>
        # >> Setting the field instead attaches the handler to the MODEL OBJECT,
        # >> and every binding derived from it keeps a reference to that same
        # >> object - so bind_tools, with_structured_output and create_agent's
        # >> internal wrapping all stay instrumented. Mutation is safe because
        # >> build_model() returned a fresh instance that only this cache entry
        # >> holds.
        existing = list(model.callbacks or []) if hasattr(model, "callbacks") else []
        model.callbacks = [*existing, callback]
        return model

    # -- writing (used only by the setup wizard, §8.1) ----------------------

    def save(self) -> None:
        """Persist the current providers + role assignments back to JSON."""
        payload = {
            "providers": {
                name: provider.spec.to_json()
                for name, provider in self._providers.items()
            },
            "roles": self._roles,
        }
        write_json(self.config_path, payload)

    def set_role(self, role: str, provider: str, model: str | None = None) -> None:
        assignment: dict[str, Any] = {"provider": provider}
        if model:
            assignment["model"] = model
        self._roles[role] = assignment
        self._model_cache.clear()  # the old cached model is now the wrong one

    def upsert_provider(self, spec: ProviderSpec, provider_type: str | None = None) -> None:
        resolved_type = (provider_type or spec.name).lower()
        provider_class = PROVIDER_TYPES.get(resolved_type)
        if provider_class is None:
            raise ValueError(
                f"Unknown provider type {resolved_type!r}. "
                f"Known: {', '.join(sorted(PROVIDER_TYPES))}"
            )
        if provider_type and provider_type != spec.name:
            spec.extra["type"] = provider_type
        self._providers[spec.name] = provider_class(spec)
        self._model_cache.clear()
