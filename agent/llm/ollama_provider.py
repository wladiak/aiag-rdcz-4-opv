"""Local Ollama models (CLAUDE.md §7).

Points at the `demo-ollama` container the course already runs:
`127.0.0.1:11434`, with `llama3.1:8b` pulled. There is an Open WebUI on
http://localhost:3000 for sanity-checking a model by hand before wiring it in.
"""

from __future__ import annotations

from typing import Any

import httpx
from langchain_core.language_models import BaseChatModel

from agent.llm.base import BaseLLMProvider, ProviderUnavailable

DEFAULT_BASE_URL = "http://localhost:11434"


class OllamaProvider(BaseLLMProvider):
    """Local inference through the Ollama HTTP API.

    >> THE ONE PROVIDER WITH NO API KEY AND THEREFORE A DIFFERENT FAILURE MODE.
    >> For OpenAI/Gemini, "unavailable" means a missing key, which is knowable
    >> instantly from the environment. Here it means "the container is not
    >> running" or "that model was never pulled" - both of which need a network
    >> call to find out, and both of which are *extremely* common (the container
    >> gets stopped; the model name has a typo).
    >>
    >> So this check does hit the network, with a short timeout, and caches the
    >> answer for the process. Paying ~5ms once to turn a confusing mid-run
    >> ConnectError into "Ollama is not reachable at http://localhost:11434" at
    >> startup is a trade worth making. The cache is what keeps it off the hot
    >> path - see the note on check_availability() in base.py.
    """

    def __init__(self, spec: Any) -> None:
        super().__init__(spec)
        self._availability: str | None | object = _UNCHECKED

    @property
    def base_url(self) -> str:
        return self.spec.base_url or DEFAULT_BASE_URL

    def check_availability(self) -> str | None:
        if not self.spec.enabled:
            return "disabled in config/llm_providers.json"
        if self._availability is not _UNCHECKED:
            return self._availability  # type: ignore[return-value]

        self._availability = self._probe()
        return self._availability  # type: ignore[return-value]

    def _probe(self) -> str | None:
        try:
            response = httpx.get(f"{self.base_url}/api/tags", timeout=3.0)
            response.raise_for_status()
        except httpx.HTTPError as exc:
            return f"not reachable at {self.base_url} ({type(exc).__name__})"

        wanted = self.spec.default_model
        if not wanted:
            return None

        pulled = {entry.get("name", "") for entry in response.json().get("models", [])}
        if wanted in pulled:
            return None
        # Ollama treats "llama3.1" and "llama3.1:latest" as the same thing;
        # only complain when the base name is genuinely absent.
        if any(name.split(":")[0] == wanted.split(":")[0] for name in pulled):
            return None
        return f"model {wanted!r} is not pulled (try: ollama pull {wanted})"

    def refresh(self) -> None:
        """Forget the cached probe - used by /config after the user changes
        the model or starts the container."""
        self._availability = _UNCHECKED

    def build_model(self, model: str | None = None, **kwargs: Any) -> BaseChatModel:
        reason = self.check_availability()
        if reason is not None:
            raise ProviderUnavailable(f"ollama: {reason}")

        from langchain_ollama import ChatOllama

        return ChatOllama(
            model=self.resolve_model_name(model),
            base_url=self.base_url,
            temperature=kwargs.pop("temperature", 0),
            # num_ctx comes from the config's `extra` block if set. Worth
            # knowing: Ollama defaults to a small context window regardless of
            # what the model supports (llama3.1:8b advertises 131k), and a
            # plan-execute run with tool results attached overruns it easily -
            # the symptom is the model "forgetting" the earliest instructions.
            **{**self.spec.extra.get("options", {}), **kwargs},
        )


# Sentinel distinct from None, because None is a MEANINGFUL cached result here
# ("checked, and it is fine").
_UNCHECKED = object()
