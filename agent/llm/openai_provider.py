"""OpenAI chat models (CLAUDE.md §7)."""

from __future__ import annotations

from typing import Any

from langchain_core.language_models import BaseChatModel

from agent.config import resolve_secret
from agent.llm.base import BaseLLMProvider, ProviderUnavailable


class OpenAIProvider(BaseLLMProvider):
    """Standard OpenAI chat completions via langchain-openai."""

    def check_availability(self) -> str | None:
        if not self.spec.enabled:
            return "disabled in config/llm_providers.json"
        if not self.spec.api_key_env:
            return "no api_key_env declared in config/llm_providers.json"
        if resolve_secret(self.spec.api_key_env) is None:
            return f"{self.spec.api_key_env} is not set (run /config)"
        return None

    def build_model(self, model: str | None = None, **kwargs: Any) -> BaseChatModel:
        reason = self.check_availability()
        if reason is not None:
            raise ProviderUnavailable(f"openai: {reason}")

        from langchain_openai import ChatOpenAI

        return ChatOpenAI(
            model=self.resolve_model_name(model),
            api_key=resolve_secret(self.spec.api_key_env),
            # base_url lets one provider entry point at an OpenAI-COMPATIBLE
            # server too (LiteLLM, vLLM, LM Studio, OpenRouter). The course repo
            # runs several of these, and supporting them costs one line here
            # rather than a class each.
            base_url=self.spec.base_url or None,
            # temperature=0 by default: every role in this graph does planning,
            # routing or extraction, where the same input producing a different
            # answer on Tuesday is a bug rather than creativity. The presenter
            # can override it per call.
            temperature=kwargs.pop("temperature", 0),
            # >> WITHOUT THIS, STREAMED RESPONSES CARRY NO TOKEN COUNTS AT ALL.
            # >> An OpenAI-compatible server only emits a usage block on a
            # >> streamed response when the request asked for one
            # >> (stream_options: {include_usage: true}); this is that flag.
            # >> Leave it off and §11.1's /usage reports zeros for every
            # >> streamed turn while looking perfectly healthy.
            stream_usage=True,
            **kwargs,
        )
