"""Google Gemini chat models (CLAUDE.md §7)."""

from __future__ import annotations

from typing import Any

from langchain_core.language_models import BaseChatModel

from agent.config import resolve_secret
from agent.llm.base import BaseLLMProvider, ProviderUnavailable


class GeminiProvider(BaseLLMProvider):
    """Google Generative AI via langchain-google-genai."""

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
            raise ProviderUnavailable(f"gemini: {reason}")

        from langchain_google_genai import ChatGoogleGenerativeAI

        return ChatGoogleGenerativeAI(
            model=self.resolve_model_name(model),
            google_api_key=resolve_secret(self.spec.api_key_env),
            temperature=kwargs.pop("temperature", 0),
            # >> Gemini's safety filters can return a response with NO
            # >> candidates at all, which surfaces downstream as an empty
            # >> message rather than an error. Asking for the block reason to
            # >> be raised turns a mystifying blank answer into a message that
            # >> names the filter that fired.
            convert_system_message_to_human=kwargs.pop(
                "convert_system_message_to_human", False
            ),
            **kwargs,
        )
