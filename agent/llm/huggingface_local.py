"""Local inference on the GPU, straight from Hugging Face (CLAUDE.md §7.1).

This is the only provider that runs the model IN THIS PROCESS: transformers
downloads the weights from the Hub, loads them into VRAM, and generation
happens inside the CLI's own Python. No server, no HTTP, no Ollama.

────────────────────────────────────────────────────────────────────────────
 PICKING A MODEL FOR YOUR VRAM  (§7.1 asks for this note explicitly)
────────────────────────────────────────────────────────────────────────────
Rule of thumb for weights alone:

    bf16/fp16   ≈ 2.0 GB per billion parameters
    8-bit       ≈ 1.0 GB per billion parameters
    4-bit (nf4) ≈ 0.6 GB per billion parameters

Then add the KV cache, which people forget and which is what actually OOMs
you mid-generation: roughly 0.5-2 GB for a few thousand tokens of context on
an 8B model, and it scales with BOTH context length and batch size.

On the 24 GB card this repo was written against (RTX 3090):

    | Model size | bf16      | 8-bit     | 4-bit     |
    |------------|-----------|-----------|-----------|
    | 7-8B       | ✅ ~16 GB | ✅ ~9 GB  | ✅ ~6 GB  |
    | 13-14B     | ⚠️ ~28 GB | ✅ ~15 GB | ✅ ~9 GB  |
    | 32-34B     | ❌        | ⚠️ ~34 GB | ✅ ~20 GB |
    | 70B        | ❌        | ❌        | ❌ ~40 GB |

    ✅ fits with headroom   ⚠️ tight or needs offload   ❌ will not fit

Start at 7-8B in bf16, confirm the whole agent works, and only then reach for
a bigger model in 4-bit. Debugging a graph and a quantisation config at the
same time is how an evening disappears.

────────────────────────────────────────────────────────────────────────────
 >> THE HONEST LIMITATION: TOOL CALLING
────────────────────────────────────────────────────────────────────────────
>> `bind_tools()` is NOT supported here, and the class says so loudly rather
>> than pretending. Tool calling over raw transformers means rendering tools
>> into the chat template, then parsing the model's free text back into
>> structured calls - per model family, because every family invented its own
>> syntax. Ollama and vLLM already ship that parser; re-implementing it badly
>> in a learning repo would teach the wrong lesson.
>>
>> What this means in practice: use this provider for the SUPERVISOR and
>> PRESENTER roles, which reason and write prose. Point the RESEARCH and DB
>> roles - the ones that must call MCP tools - at Ollama or a hosted provider.
>> That per-role provider choice is exactly what §7 built the config for, and
>> this is the case that justifies it.
>>
>> A CORRECTION THAT COST A BROKEN RUN, worth recording because the reasoning
>> was subtly wrong the first time:
>>
>> "The supervisor needs no tools, so it is safe here" is true of MCP tools and
>> was false of the implementation. The supervisor needs a *Plan object*, and
>> agent/llm/structured.py obtained structured output by binding the schema as
>> a tool - so a node with no tools still hit bind_tools, and this class raised
>> the very error whose message recommends using it for the supervisor.
>>
>> Fixed in structured.py, not here: when bind_tools is unavailable it asks for
>> JSON in the prompt and validates the reply. The supervisor now genuinely
>> works on this provider, with the caveat that prompt-driven JSON is less
>> reliable on a small local model than a constrained tool call - if planning
>> starts failing, that is the first thing to suspect.
>>
>> The general lesson: a capability a component does not USE can still be a
>> capability its LIBRARY requires. "Needs no tools" had to mean "no code path
>> reaches bind_tools", and only running it proved which one was true.
"""

from __future__ import annotations

import logging
import os
import threading
from collections.abc import Iterator
from typing import Any

from langchain_core.callbacks import CallbackManagerForLLMRun
from langchain_core.language_models import BaseChatModel
from langchain_core.messages import AIMessage, BaseMessage
from langchain_core.outputs import ChatGeneration, ChatResult

from agent.llm.base import BaseLLMProvider, ProviderUnavailable

# Where weights land. Respecting HF_HOME keeps this consistent with every other
# HF tool on the machine instead of downloading a second 16 GB copy.
DEFAULT_CACHE_DIR = os.environ.get("HF_HOME") or os.environ.get("HF_HUB_CACHE")

# >> agent/ must not print (§2, enforced by scripts/check_layering.py), but a
# >> silent 10x slowdown deserves to be said out loud. logging is the right
# >> channel: the host decides whether to show it, and Python's lastResort
# >> handler surfaces WARNING+ on stderr even when nobody configured logging.
logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Loaded weights, shared across every wrapper that wants the same model.
#
# >> WHY THIS EXISTS: ONE 7B MODEL WAS OCCUPYING 28.4 GB OF A 24 GB CARD.
# >>
# >> ProviderRegistry caches the models it hands out by (ROLE, model name),
# >> because each role gets its own usage-tracking callback attached to the
# >> instance. That is correct and cheap for an API client - a ChatOpenAI is a
# >> few hundred bytes of configuration.
# >>
# >> It is ruinous for a model that runs IN THIS PROCESS. Assign both
# >> `supervisor` and `presenter` to huggingface - exactly what this module's
# >> docstring recommends - and the registry builds two ChatHuggingFaceLocal
# >> instances, each of which loads its own complete copy of the weights:
# >>
# >>     after supervisor load:  14.2 GB
# >>     after presenter load:   28.4 GB
# >>
# >> Past the card's capacity, accelerate does not fail. It offloads layers to
# >> the CPU and carries on, so the only symptom is an agent that works and is
# >> mysteriously slow.
# >>
# >> The fix separates the two things the cache was conflating: the WRAPPER is
# >> per-role (cheap, carries the callback), the WEIGHTS are per-model (huge,
# >> shared). Fixing it in the registry instead would have meant giving up
# >> per-role usage attribution, which §11.1 requires.
#
# Key: (model_id, quantization, device_map) - anything that changes the tensors
# in memory. Value: (tokenizer, model).
# ---------------------------------------------------------------------------
_WEIGHT_CACHE: dict[tuple[str, str, str], tuple[Any, Any]] = {}
_WEIGHT_CACHE_LOCK = threading.Lock()


def loaded_models() -> list[str]:
    """Which models currently hold VRAM. Useful for diagnostics."""
    return [key[0] for key in _WEIGHT_CACHE]


class HuggingFaceLocalProvider(BaseLLMProvider):
    """Loads a Hub model into VRAM and serves it as a LangChain chat model.

    Config knobs (config/llm_providers.json, under the `huggingface` entry):

        default_model  "meta-llama/Meta-Llama-3-8B-Instruct"
        quantization   "none" (bf16) | "8bit" | "4bit"
        device_map     "auto" (default) | "cuda:0" | "cpu"
        max_new_tokens 512
        api_key_env    "HF_TOKEN"   - only needed for gated repos
    """

    def check_availability(self) -> str | None:
        if not self.spec.enabled:
            return "disabled in config/llm_providers.json"

        # The heavy extras are optional (see pyproject [project.optional-
        # dependencies].huggingface) because torch is ~2.5 GB and nobody
        # running against OpenAI should have to download it.
        try:
            import torch  # noqa: F401
            import transformers  # noqa: F401
        except ImportError:
            return "extras not installed (run: uv sync --extra huggingface)"

        import torch

        if not torch.cuda.is_available() and self.spec.extra.get("device_map") != "cpu":
            return (
                "no CUDA device visible - set \"device_map\": \"cpu\" in the "
                "config to run on CPU anyway (it will be very slow)"
            )

        if self.spec.extra.get("quantization") in {"4bit", "8bit"}:
            try:
                import bitsandbytes  # noqa: F401
            except ImportError:
                return "quantization requested but bitsandbytes is not installed"

        return None

    def build_model(self, model: str | None = None, **kwargs: Any) -> BaseChatModel:
        reason = self.check_availability()
        if reason is not None:
            raise ProviderUnavailable(f"huggingface: {reason}")

        return ChatHuggingFaceLocal(
            model_id=self.resolve_model_name(model),
            hf_token=_hf_token(self.spec.api_key_env),
            quantization=self.spec.extra.get("quantization", "none"),
            device_map=self.spec.extra.get("device_map", "auto"),
            max_new_tokens=int(self.spec.extra.get("max_new_tokens", 512)),
            temperature=float(kwargs.pop("temperature", 0.0)),
        )

    def vram_report(self) -> str:
        """Human-readable GPU state, shown by the setup wizard so the user can
        pick a model size against a real number rather than the table above."""
        try:
            import torch
        except ImportError:
            return "torch not installed"
        if not torch.cuda.is_available():
            return "no CUDA device"

        lines = []
        for index in range(torch.cuda.device_count()):
            properties = torch.cuda.get_device_properties(index)
            total_gb = properties.total_memory / 1024**3
            used_gb = torch.cuda.memory_allocated(index) / 1024**3
            lines.append(
                f"cuda:{index} {properties.name} - "
                f"{used_gb:.1f}/{total_gb:.1f} GB used by this process"
            )
        return "; ".join(lines)


def _hf_token(env_var: str | None) -> str | None:
    from agent.config import resolve_secret

    # HF_TOKEN is the conventional name and transformers reads it itself, so
    # honour it even when the config did not name an api_key_env.
    return resolve_secret(env_var) or resolve_secret("HF_TOKEN")


class ChatHuggingFaceLocal(BaseChatModel):
    """A LangChain chat model backed by an in-process transformers pipeline.

    >> WHY A HAND-WRITTEN BaseChatModel INSTEAD OF langchain-huggingface's
    >> ChatHuggingFace. Two reasons, one practical and one pedagogical. The
    >> practical one: that package wraps HuggingFacePipeline, which flattens the
    >> conversation to a single string, and controlling the chat template
    >> ourselves is what makes system prompts land correctly across model
    >> families. The pedagogical one: §7.1 asks for a module that shows how a
    >> provider is actually built, and `_generate` below is the entire contract
    >> - everything else LangChain gives you for free.
    """

    model_id: str
    hf_token: str | None = None
    quantization: str = "none"
    device_map: str = "auto"
    max_new_tokens: int = 512
    temperature: float = 0.0

    # Populated on first use. Underscore-prefixed so pydantic (BaseChatModel is
    # a pydantic model) treats them as private rather than as config fields.
    _tokenizer: Any = None
    _model: Any = None

    @property
    def _llm_type(self) -> str:
        return "huggingface-local"
    def _load(self) -> None:
        """Download + load the weights. Lazy, once per (model, quantisation).

        >> LAZY ON PURPOSE. Building the provider must stay cheap because the
        >> setup wizard and /tools both construct providers just to ask whether
        >> they are usable. Loading 16 GB of weights to answer "are you
        >> configured?" would make the CLI take a minute to start.

        Weights come from (and go into) the shared _WEIGHT_CACHE, so two roles
        pointed at the same model hold one copy between them - see the long
        note on that cache for the 28.4 GB incident that made it necessary.
        """
        if self._model is not None:
            return

        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer

        cache_key = (self.model_id, self.quantization, self.device_map)

        # The lock covers the whole load, not just the dict lookup: two roles
        # built concurrently must not both start a 15 GB load after each sees
        # an empty cache.
        with _WEIGHT_CACHE_LOCK:
            cached = _WEIGHT_CACHE.get(cache_key)
            if cached is not None:
                self._tokenizer, self._model = cached
                logger.debug("reusing already-loaded weights for %s", self.model_id)
                return

            load_kwargs: dict[str, Any] = {
                "device_map": self.device_map,
                "token": self.hf_token,
            }

            if self.quantization in {"4bit", "8bit"}:
                from transformers import BitsAndBytesConfig

                if self.quantization == "4bit":
                    # nf4 + double quantisation is the standard recipe: nf4 is
                    # the 4-bit format designed for normally-distributed
                    # weights, and computing in bf16 keeps the matmuls accurate
                    # even though the weights are stored at 4 bits.
                    load_kwargs["quantization_config"] = BitsAndBytesConfig(
                        load_in_4bit=True,
                        bnb_4bit_quant_type="nf4",
                        bnb_4bit_use_double_quant=True,
                        bnb_4bit_compute_dtype=torch.bfloat16,
                    )
                else:
                    load_kwargs["quantization_config"] = BitsAndBytesConfig(
                        load_in_8bit=True
                    )
            else:
                # bf16 over fp16: same memory, far better numerical range. fp16
                # overflows to inf on some models' activations; bf16 does not.
                # Ampere (RTX 30xx) and newer support it natively.
                load_kwargs["dtype"] = (
                    torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
                )

            self._tokenizer = AutoTokenizer.from_pretrained(
                self.model_id, token=self.hf_token
            )
            self._model = AutoModelForCausalLM.from_pretrained(
                self.model_id, **load_kwargs
            )
            self._model.eval()
            self._warn_if_offloaded()

            _WEIGHT_CACHE[cache_key] = (self._tokenizer, self._model)


    def _warn_if_offloaded(self) -> None:
        """Say so when part of the model did not fit on the GPU.

        >> WHY THIS NEEDS ITS OWN CHECK RATHER THAN TRUSTING THE USER TO NOTICE.
        >> `device_map="auto"` never fails - if the weights do not fit, accelerate
        >> quietly puts some layers on the CPU (or on disk) and generation still
        >> works, at a small fraction of the speed. The only hint is one grey
        >> line from transformers, mid-download-progress:
        >>
        >>     Some parameters are on the meta device because they were
        >>     offloaded to the cpu.
        >>
        >> This happened on a 24 GB card running a 7B model in bf16 - about
        >> 15 GB of weights with 23 GB free - because accelerate keeps a safety
        >> margin for activations and does not know your context length. The
        >> result was a working agent that felt inexplicably sluggish.
        >>
        >> If you see this, the fixes in order of preference are:
        >>   1. "device_map": "cuda:0"  - forces everything onto the GPU, and
        >>      OOMs honestly at load time if it truly does not fit. Best when
        >>      you know the model fits: a clear failure beats a silent one.
        >>   2. "quantization": "4bit" - a 7B drops to ~5 GB, with room to spare.
        >>   3. A smaller model.
        """
        device_map = getattr(self._model, "hf_device_map", None) or {}
        offloaded = {
            device for device in device_map.values() if device in ("cpu", "disk")
        }
        if not offloaded:
            return

        count = sum(1 for d in device_map.values() if d in ("cpu", "disk"))
        logger.warning(
            "%s: %d module(s) were offloaded to %s because they did not fit in "
            "VRAM - generation will be MUCH slower. Set \"device_map\": "
            "\"cuda:0\" in config/llm_providers.json to force GPU-only (it will "
            "OOM instead of silently offloading), or \"quantization\": \"4bit\".",
            self.model_id,
            count,
            "/".join(sorted(offloaded)),
        )

    def _generate(
        self,
        messages: list[BaseMessage],
        stop: list[str] | None = None,
        run_manager: CallbackManagerForLLMRun | None = None,
        **kwargs: Any,
    ) -> ChatResult:
        """The whole provider contract: messages in, one AIMessage out."""
        import torch

        self._load()

        # apply_chat_template is what makes this work across model families -
        # each repo ships its own template, so we never hand-write "<|user|>".
        #
        # >> return_dict=True IS REQUIRED ON transformers 5.x, AND THE FAILURE
        # >> IS A GENUINELY BAFFLING ONE. In 4.x, `return_tensors="pt"` handed
        # >> back a bare tensor; in 5.x it hands back a BatchEncoding. Passing
        # >> that positionally to generate() ends in
        # >>
        # >>     File "tokenization_utils_base.py", line 289, in __getattr__
        # >>         raise AttributeError
        # >>     AttributeError
        # >>
        # >> - an AttributeError with NO MESSAGE, from inside the tokenizer,
        # >> raised because generate() probed `inputs_tensor.shape` on a
        # >> dict-like object. Almost every tutorial online still shows the 4.x
        # >> form.
        # >>
        # >> Asking for the dict explicitly is also the CORRECT call, not just
        # >> the working one: it carries the attention_mask, which the bare
        # >> tensor did not. Generating without one makes the model attend to
        # >> padding, which degrades output quietly rather than erroring.
        inputs = self._tokenizer.apply_chat_template(
            [_to_chat_dict(message) for message in messages],
            add_generation_prompt=True,
            return_tensors="pt",
            return_dict=True,
        ).to(self._model.device)

        prompt_length = int(inputs["input_ids"].shape[-1])

        generate_kwargs: dict[str, Any] = {
            "max_new_tokens": kwargs.get("max_new_tokens", self.max_new_tokens),
            # do_sample=False IS greedy decoding. Passing temperature=0 to
            # generate() is not - transformers warns and then divides by
            # zero-ish. This is the correct spelling of "be deterministic".
            "do_sample": self.temperature > 0,
            "pad_token_id": self._tokenizer.eos_token_id,
        }
        # Only send temperature when actually sampling; supplying it alongside
        # do_sample=False earns a warning on every single call.
        if self.temperature > 0:
            generate_kwargs["temperature"] = self.temperature

        with torch.no_grad():
            output_ids = self._model.generate(**inputs, **generate_kwargs)

        # Slice off the prompt: generate() returns prompt + completion, and
        # decoding the whole thing makes the model appear to parrot the user.
        completion_ids = output_ids[0][prompt_length:]
        text = self._tokenizer.decode(completion_ids, skip_special_tokens=True)

        # Report real token counts so §11.1's /usage is exact for this
        # provider - we counted the tensors ourselves, nothing is estimated.
        message = AIMessage(
            content=text,
            usage_metadata={
                "input_tokens": prompt_length,
                "output_tokens": int(completion_ids.shape[-1]),
                "total_tokens": int(output_ids.shape[-1]),
            },
        )
        return ChatResult(generations=[ChatGeneration(message=message)])

    def bind_tools(self, tools: Any, **kwargs: Any) -> Any:
        """Refuse clearly rather than silently ignoring the tools.

        >> Returning `self` here would be the tempting shortcut and the worst
        >> possible behaviour: the agent would run, never call a tool, and
        >> hallucinate the answers it should have looked up. Failing at wiring
        >> time with an actionable message is strictly better than a plausible
        >> wrong answer at 2am.
        """
        raise NotImplementedError(
            "The local Hugging Face provider does not implement tool calling "
            "(see the module docstring). Assign the 'research' and 'db' roles - "
            "the ones that call MCP tools - to ollama or a hosted provider in "
            "config/llm_providers.json. 'supervisor' and 'presenter' work here: "
            "structured output falls back to prompt-driven JSON "
            "(agent/llm/structured.py)."
        )

    def _stream(self, *args: Any, **kwargs: Any) -> Iterator[Any]:
        """Not implemented; LangChain falls back to _generate automatically."""
        raise NotImplementedError


def _to_chat_dict(message: BaseMessage) -> dict[str, str]:
    """LangChain message -> the {"role", "content"} dict chat templates want."""
    role = {"human": "user", "ai": "assistant", "system": "system"}.get(
        message.type, "user"
    )
    return {"role": role, "content": str(message.content)}
