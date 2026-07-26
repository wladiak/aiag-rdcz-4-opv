#!/usr/bin/env python3
"""Primitive tool-using CLI agent, backed by a Hugging Face model served locally with vLLM.

This is a minimal, from-scratch implementation of the "ReAct" agent pattern
(Reason + Act): the LLM is asked, in plain text, to either (a) call a tool by
emitting a small JSON object, or (b) answer the user directly. There is no
special "function calling" API involved — it's just prompt engineering plus a
Python loop that parses the model's output and dispatches to real functions.
Understanding this file end to end is a good way to understand what frameworks
like LangChain / OpenAI's "tools" parameter are actually doing under the hood.

Pipeline, top to bottom:
  1. Make sure the model weights are on disk (download from Hugging Face if not).
  2. Load the model into vLLM, a high-throughput local inference engine
     (alternative to running raw PyTorch `model.generate()` calls yourself).
  3. Run an interactive loop: read a line from the user, ask the model for a
     reply, execute any tool call(s) it asks for, and print the final answer.

Tuned for a single 24GB GPU (e.g. an RTX 3090) with a ~7B parameter model in
fp16 (~15GB of weights, leaving room for the KV cache — see load_llm()).
"""

import argparse
import json
import os
import re
from datetime import datetime


def _is_wsl() -> bool:
    try:
        with open("/proc/version") as f:
            return "microsoft" in f.read().lower()
    except FileNotFoundError:
        return False


if _is_wsl():
    # vLLM's V1 GPU engine requires pinned memory (UVA), which it disables by default
    # under WSL2. WSL2 also typically lacks the full CUDA toolkit (nvcc), which
    # FlashInfer's sampling kernel JIT-compiles against, so fall back to the plain
    # PyTorch sampler instead. Both are safe no-ops on a native Linux host.
    os.environ.setdefault("VLLM_WSL2_ENABLE_PIN_MEMORY", "1")
    os.environ.setdefault("VLLM_USE_FLASHINFER_SAMPLER", "0")

from huggingface_hub import snapshot_download
from vllm import LLM, SamplingParams

# Qwen2.5-7B-Instruct: ~15GB in fp16, no gated access required, fits an RTX 3090 with room
# left over for KV cache.
DEFAULT_MODEL = "Qwen/Qwen2.5-7B-Instruct"

# Safety cap on how many tool calls the agent may chain per user message, so a
# model stuck in a "call tool -> still confused -> call tool again" spiral can't
# loop forever.
MAX_TOOL_ITERATIONS = 5


# --------------------------------------------------------------------------
# Tools
#
# Each tool is just a normal Python function that takes a string (or keyword
# args) and returns a string. There's nothing magic here — the "tool calling"
# capability comes entirely from (a) describing these functions to the model
# in the system prompt below, and (b) us parsing the model's output and
# calling the matching function ourselves. Add a new tool by writing a
# function and registering it in `tools` + `available_functions`.
# --------------------------------------------------------------------------

def tool_calculator(expression: str) -> str:
    # Only allow arithmetic characters, and pass empty __builtins__ to eval, so
    # the model can't use this as a way to execute arbitrary Python.
    allowed = set("0123456789+-*/(). ")
    if not set(expression) <= allowed:
        return "error: expression contains disallowed characters"
    try:
        return str(eval(expression, {"__builtins__": {}}, {}))
    except Exception as exc:
        return f"error: {exc}"


def tool_current_time(_: str = "") -> str:
    return datetime.now().strftime("%Y-%m-%d %H:%M:%S")


def tool_word_count(text: str) -> str:
    return str(len(text.split()))


def tool_reverse_text(text: str) -> str:
    return text[::-1]


# Structured tool schemas, in the same "type": "function" shape used by APIs
# like OpenAI's/Anthropic's `tools` parameter. Since we're driving a raw chat
# model with no native function-calling support, this schema is rendered into
# plain text in SYSTEM_PROMPT below instead of being passed as a separate API
# field — but the shape is the same one those frameworks use under the hood.
tools = [
    {
        "type": "function",
        "function": {
            "name": "calculator",
            "description": "Use this function to evaluate an arithmetic expression.",
            "parameters": {
                "type": "object",
                "properties": {
                    "expression": {
                        "type": "string",
                        "description": "The arithmetic expression to evaluate, e.g. '12 * (3 + 4)'",
                    }
                },
                "required": ["expression"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "current_time",
            "description": "Use this function to get the current date and time.",
            "parameters": {
                "type": "object",
                "properties": {},
                "required": [],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "word_count",
            "description": "Use this function to count the words in a piece of text.",
            "parameters": {
                "type": "object",
                "properties": {
                    "text": {
                        "type": "string",
                        "description": "The text to count words in",
                    }
                },
                "required": ["text"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "reverse_text",
            "description": "Use this function to reverse a piece of text.",
            "parameters": {
                "type": "object",
                "properties": {
                    "text": {
                        "type": "string",
                        "description": "The text to reverse",
                    }
                },
                "required": ["text"],
            },
        },
    },
]

# Name -> function registry. The "name" field in each tool schema above (and
# in the model's JSON tool call, see SYSTEM_PROMPT) is looked up here to find
# the Python function to run.
available_functions = {
    "calculator": tool_calculator,
    "current_time": tool_current_time,
    "word_count": tool_word_count,
    "reverse_text": tool_reverse_text,
}

# Render the structured schema into plain text for the system prompt, since
# we're driving a raw chat model rather than calling a real function-calling API.
TOOL_DESCRIPTIONS = "\n".join(
    f"- {t['function']['name']}({', '.join(t['function']['parameters']['properties'])}): "
    f"{t['function']['description']}"
    for t in tools
)

# The contract the model is asked to follow: either emit ONE line of JSON to
# call a tool, or reply in plain text when it's ready to answer. This is the
# entire "protocol" the agent loop below depends on — everything else is just
# generating text and pattern-matching it.
SYSTEM_PROMPT = f"""You are a helpful assistant with access to the following tools:
{TOOL_DESCRIPTIONS}
When you need a tool, reply with ONLY a single JSON object on its own line, of the form:
{{"tool": "<tool_name>", "args": {{"<param_name>": "<value>", ...}}}}

Do not add any other text on that line. After a tool result is given back to you (as a
"Tool result" message), use it to continue reasoning or produce your final answer.

When you are ready to answer the user directly, reply with plain text (no JSON).
"""

# Looks for a `{...}` block containing a "tool" key anywhere in the model's
# reply. This is a deliberately loose/simple parser — good enough for a demo,
# but a production agent would use a model with native structured-output /
# function-calling support instead of regexing free-form text.
TOOL_CALL_RE = re.compile(r"\{.*\"tool\"\s*:.*\}", re.DOTALL)


def parse_tool_call(text: str):
    """Return the parsed {"tool": ..., "args": ...} dict, or None if `text`
    isn't a tool call (i.e. the model gave a normal, final-answer reply)."""
    match = TOOL_CALL_RE.search(text)
    if not match:
        return None
    try:
        data = json.loads(match.group(0))
    except json.JSONDecodeError:
        return None
    return data if "tool" in data else None


# --------------------------------------------------------------------------
# Model loading
# --------------------------------------------------------------------------

def ensure_model_downloaded(model_id: str) -> None:
    """Pull the model's weights/config/tokenizer files into the local Hugging
    Face cache (~/.cache/huggingface by default) if they aren't there already.
    vLLM would also do this automatically on first use, but downloading
    explicitly here lets us show clear progress/status to the user."""
    print(f"[agent] checking / downloading '{model_id}' from Hugging Face ...")
    snapshot_download(repo_id=model_id, resume_download=True)
    print("[agent] model ready.")


def load_llm(model_id: str, max_model_len: int, gpu_mem_util: float) -> LLM:
    """Load the model into vLLM. vLLM is an inference *engine*: it batches
    requests, manages GPU memory for the attention KV cache efficiently
    (PagedAttention), and generally runs much faster than calling
    model.generate() directly with plain transformers. Key knobs:

    - dtype="float16": halves memory vs. float32, standard for consumer GPUs.
    - max_model_len: max tokens (prompt + generated) per request. Larger
      values reserve more GPU memory for the KV cache up front.
    - gpu_memory_utilization: fraction of total GPU memory vLLM is allowed to
      claim for weights + KV cache (0.9 = leave ~10% headroom for the OS/driver).
    """
    print(f"[agent] loading '{model_id}' into vLLM ...")
    llm = LLM(
        model=model_id,
        dtype="float16",
        max_model_len=max_model_len,
        gpu_memory_utilization=gpu_mem_util,
    )
    print("[agent] model loaded.")
    return llm


# --------------------------------------------------------------------------
# Agent loop
# --------------------------------------------------------------------------

def generate(llm: LLM, tokenizer, messages, sampling_params: SamplingParams) -> str:
    """Turn the conversation-so-far (a list of {"role", "content"} dicts) into
    the exact prompt string the model was trained on (with its special tokens
    marking turns, roles, etc. — the "chat template"), then run one inference
    step and return the generated text."""
    prompt = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    output = llm.generate([prompt], sampling_params, use_tqdm=False)[0]
    return output.outputs[0].text.strip()


def run_agent_turn(llm: LLM, tokenizer, messages, sampling_params: SamplingParams) -> str:
    """The actual "agent" logic for one user message: this is a ReAct loop.

    Repeat up to MAX_TOOL_ITERATIONS times:
      1. Ask the model to generate a reply given the conversation so far.
      2. If the reply is a tool call, run the tool and feed its result back
         into the conversation as if it were a new message, then go to 1 —
         this gives the model a chance to use the result to keep reasoning.
      3. If the reply is plain text, treat it as the final answer and stop.

    `messages` is mutated in place so the caller's conversation history keeps
    growing across turns (the model can "remember" earlier exchanges).
    """
    for _ in range(MAX_TOOL_ITERATIONS):
        reply = generate(llm, tokenizer, messages, sampling_params)
        messages.append({"role": "assistant", "content": reply})

        call = parse_tool_call(reply)
        if call is None:
            return reply  # plain-text reply => the model is done, this is the answer

        tool_name = call.get("tool")
        tool_args = call.get("args", "")
        tool_fn = available_functions.get(tool_name)

        if tool_fn is None:
            result = f"error: unknown tool '{tool_name}'"
        elif isinstance(tool_args, dict):
            result = tool_fn(**tool_args)
        else:
            result = tool_fn(tool_args)

        print(f"[tool] {tool_name}({tool_args!r}) -> {result!r}")

        # Feed the tool's output back to the model as a new "user" turn, so
        # its next generate() call can see the result and react to it.
        messages.append({"role": "user", "content": f"Tool result: {result}"})

    return "Sorry, I couldn't complete that within the tool-call budget."


def main():
    parser = argparse.ArgumentParser(description="Primitive vLLM-backed tool-using agent")
    parser.add_argument("--model", default=DEFAULT_MODEL, help="Hugging Face repo id to serve")
    parser.add_argument("--max-model-len", type=int, default=8192)
    parser.add_argument("--gpu-memory-utilization", type=float, default=0.90)
    parser.add_argument("--max-new-tokens", type=int, default=512)
    args = parser.parse_args()

    ensure_model_downloaded(args.model)
    llm = load_llm(args.model, args.max_model_len, args.gpu_memory_utilization)
    tokenizer = llm.get_tokenizer()

    # temperature=0.2 keeps the model fairly deterministic/focused, which
    # matters here because it must reliably output valid JSON for tool calls
    # rather than getting creative with the format.
    sampling_params = SamplingParams(temperature=0.2, max_tokens=args.max_new_tokens)

    # The running conversation. Every user message, assistant reply, and tool
    # result gets appended here, so it's what gives the agent "memory" across
    # turns within a single CLI session.
    messages = [{"role": "system", "content": SYSTEM_PROMPT}]

    print("\nAvailable tools:")
    for t in tools:
        print(f"  - {t['function']['name']}: {t['function']['description']}")

    print("\nAgent ready. Type 'exit' or 'quit' to stop.\n")
    while True:
        try:
            user_input = input("you> ").strip()
        except (EOFError, KeyboardInterrupt):
            print()
            break

        if user_input.lower() in {"exit", "quit"}:
            break
        if not user_input:
            continue

        messages.append({"role": "user", "content": user_input})
        reply = run_agent_turn(llm, tokenizer, messages, sampling_params)
        print(f"agent> {reply}\n")


if __name__ == "__main__":
    main()
