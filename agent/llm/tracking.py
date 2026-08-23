"""The LangChain callback that feeds /usage and /debug (CLAUDE.md §11, §11.1).

One handler, attached by the provider registry to every model it hands out, so
that instrumentation is a property of *getting a model* rather than something
each graph node has to remember.

>> WHY A CALLBACK AND NOT A WRAPPER CLASS AROUND BaseChatModel.
>> A wrapper has to re-expose the model's whole surface - invoke, ainvoke,
>> stream, astream, batch, bind_tools, with_structured_output - and the day it
>> misses one, that path silently stops being tracked. Callbacks are the
>> mechanism LangChain itself routes ALL of those through, so `.with_config
>> (callbacks=[...])` covers every call style including ones added later, and
>> including calls made deep inside a `create_agent` loop.
"""

from __future__ import annotations

from typing import Any
from uuid import UUID

from langchain_core.callbacks import BaseCallbackHandler
from langchain_core.messages import BaseMessage
from langchain_core.outputs import LLMResult

from agent.monitoring.events import EventBus, EventKind
from agent.monitoring.usage_tracker import TokenUsage, UsageTracker


class UsageTrackingCallback(BaseCallbackHandler):
    """Records tokens per (role, provider, model) and narrates for /debug."""

    def __init__(
        self,
        *,
        tracker: UsageTracker,
        bus: EventBus,
        role: str,
        provider: str,
        model: str,
        cost_fn: Any = None,
    ) -> None:
        self._tracker = tracker
        self._bus = bus
        self._role = role
        self._provider = provider
        self._model = model
        self._cost_fn = cost_fn
        # Prompts are kept per run_id, not in one attribute: a supervisor can
        # have several calls in flight (parallel Sends), and a single
        # `self._last_prompt` would attribute one call's tokens to another.
        self._pending_prompts: dict[UUID, str] = {}

    # -- request side ------------------------------------------------------

    def on_chat_model_start(
        self,
        serialized: dict[str, Any],
        messages: list[list[BaseMessage]],
        *,
        run_id: UUID,
        **kwargs: Any,
    ) -> None:
        flattened = "\n".join(
            str(message.content) for batch in messages for message in batch
        )
        self._pending_prompts[run_id] = flattened

        self._bus.emit(
            EventKind.LLM_CALL,
            f"{self._provider}/{self._model}",
            role=self._role,
            messages=sum(len(batch) for batch in messages),
            chars=len(flattened),
        )

    # -- response side -----------------------------------------------------

    def on_llm_end(self, response: LLMResult, *, run_id: UUID, **kwargs: Any) -> None:
        prompt_text = self._pending_prompts.pop(run_id, "")
        usage = self._extract_usage(response, prompt_text)
        cost = None
        if self._cost_fn is not None:
            cost = self._cost_fn(usage.prompt_tokens, usage.completion_tokens)

        self._tracker.record(
            role=self._role,
            provider=self._provider,
            model=self._model,
            usage=usage,
            cost_usd=cost,
        )

        self._bus.emit(
            EventKind.LLM_RESULT,
            f"{self._provider}/{self._model} "
            f"({usage.prompt_tokens} in / {usage.completion_tokens} out"
            f"{', estimated' if usage.estimated else ''})",
            role=self._role,
            **{
                "prompt_tokens": usage.prompt_tokens,
                "completion_tokens": usage.completion_tokens,
                "estimated": usage.estimated,
                "cost_usd": cost,
            },
        )

    def on_llm_error(self, error: BaseException, *, run_id: UUID, **kwargs: Any) -> None:
        self._pending_prompts.pop(run_id, None)
        self._bus.emit(
            EventKind.ERROR,
            f"{self._provider}/{self._model} failed: {error}",
            role=self._role,
        )

    # -- counting ----------------------------------------------------------

    def _extract_usage(self, response: LLMResult, prompt_text: str) -> TokenUsage:
        """Prefer what the provider reported; estimate only as a last resort.

        Three places a count can hide, checked in order of trustworthiness:
          1. `message.usage_metadata` - the modern, normalised location.
          2. `llm_output["token_usage"]` - the older per-vendor dict, still
             what some integrations populate.
          3. tiktoken, counting the text ourselves and flagging it estimated.
        """
        completion_text_parts: list[str] = []

        for batch in response.generations:
            for generation in batch:
                message = getattr(generation, "message", None)
                if message is None:
                    completion_text_parts.append(generation.text)
                    continue

                completion_text_parts.append(str(message.content))
                metadata = getattr(message, "usage_metadata", None)
                if metadata:
                    return TokenUsage(
                        prompt_tokens=int(metadata.get("input_tokens", 0)),
                        completion_tokens=int(metadata.get("output_tokens", 0)),
                        estimated=False,
                    )

        legacy = (response.llm_output or {}).get("token_usage") or {}
        if legacy:
            return TokenUsage(
                prompt_tokens=int(
                    legacy.get("prompt_tokens", legacy.get("input_tokens", 0))
                ),
                completion_tokens=int(
                    legacy.get("completion_tokens", legacy.get("output_tokens", 0))
                ),
                estimated=False,
            )

        return TokenUsage(
            prompt_tokens=estimate_tokens(prompt_text),
            completion_tokens=estimate_tokens("".join(completion_text_parts)),
            estimated=True,
        )


# tiktoken loads a BPE table from disk on first use; cache the encoder rather
# than paying for that on every untracked call.
_ENCODER: Any = None


def estimate_tokens(text: str) -> int:
    """Approximate token count for providers that report none.

    >> This uses OpenAI's cl100k_base tokenizer regardless of which model
    >> actually ran, so for a Llama or Gemma model it is the WRONG tokenizer -
    >> typically within about 10-20%, which is fine for "roughly how much did
    >> this session cost" and useless for billing. That inaccuracy is precisely
    >> why every estimate carries the `estimated` flag up to /usage rather than
    >> being quietly averaged into exact numbers.
    """
    global _ENCODER  # noqa: PLW0603 - a module-level cache is the point

    if not text:
        return 0

    if _ENCODER is None:
        try:
            import tiktoken

            _ENCODER = tiktoken.get_encoding("cl100k_base")
        except Exception:  # noqa: BLE001 - tiktoken is optional at runtime
            _ENCODER = False  # remember the failure; do not retry every call

    if _ENCODER is False:
        # ~4 characters per token is the standard back-of-envelope for English.
        return max(1, len(text) // 4)

    return len(_ENCODER.encode(text))
