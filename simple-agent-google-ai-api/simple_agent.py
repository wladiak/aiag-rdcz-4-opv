#!/usr/bin/env python3
"""Primitive tool-using CLI agent, backed by Google's Gemini API.

This is a minimal, from-scratch implementation of the "ReAct" agent pattern
(Reason + Act): the LLM is asked, in plain text, to either (a) call a tool by
emitting a small JSON object, or (b) answer the user directly. There is no
special "function calling" API involved — it's just prompt engineering plus a
Python loop that parses the model's output and dispatches to real functions.
Understanding this file end to end is a good way to understand what frameworks
like LangChain / OpenAI's "tools" parameter are actually doing under the hood.

Pipeline, top to bottom:
  1. Load the Gemini API key from a local .env file (never hard-coded, never
     committed to git — see .gitignore).
  2. Create a client for Google's hosted Gemini API (no local GPU or model
     weights needed; inference happens on Google's servers).
  3. Run an interactive loop: read a line from the user, ask the model for a
     reply, execute any tool call(s) it asks for, and print the final answer.

This is the same agent as simple-agent-vllm-huggingface, with the local vLLM
inference engine swapped for a call to Google's hosted API.
"""

import argparse
import json
import os
import re
import sys
from datetime import datetime

from dotenv import load_dotenv
from google import genai
from google.genai import types



# Gemini 2.5 Flash: fast, cheap, and more than capable of following the tiny
# JSON tool-call protocol below.
DEFAULT_MODEL = "gemini-flash-lite-latest"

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
# like OpenAI's/Anthropic's `tools` parameter. Since we're driving the model
# with no native function-calling support, this schema is rendered into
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
# we're driving the model rather than calling a real function-calling API.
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
# Client setup
# --------------------------------------------------------------------------

def load_api_key() -> str:
    """Load GOOGLE_API_KEY from a local .env file (via python-dotenv) or the
    environment. The key never lives in source code: .env is git-ignored, so
    each developer/machine keeps its own copy. Get a key at
    https://aistudio.google.com/apikey and put it in a .env file next to this
    script as `GOOGLE_API_KEY=...` (see .env.example)."""
    load_dotenv()
    api_key = os.environ.get("GOOGLE_API_KEY") or os.environ.get("GEMINI_API_KEY")
    if not api_key:
        sys.exit(
            "error: no API key found. Create a .env file (see .env.example) "
            "with GOOGLE_API_KEY=<your key>, or export GOOGLE_API_KEY in your shell.\n"
            "Get a key at https://aistudio.google.com/apikey"
        )
    return api_key


# --------------------------------------------------------------------------
# Agent loop
# --------------------------------------------------------------------------

def to_gemini_contents(messages) -> list[types.Content]:
    """Convert our {"role": "user"/"assistant", "content": str} history into
    the Content objects the Gemini API expects. Gemini calls the assistant's
    turns "model" rather than "assistant", and has no "system" role in the
    contents list (the system prompt is passed separately, see generate())."""
    return [
        types.Content(
            role="model" if m["role"] == "assistant" else "user",
            parts=[types.Part(text=m["content"])],
        )
        for m in messages
    ]


def generate(
    client: genai.Client,
    model: str,
    messages,
    temperature: float,
    max_output_tokens: int,
) -> str:
    """Send the conversation-so-far to the Gemini API and return the reply
    text. This is the API-backed equivalent of running llm.generate() against
    locally loaded weights in the vLLM version of this agent."""
    response = client.models.generate_content(
        model=model,
        contents=to_gemini_contents(messages),
        config=types.GenerateContentConfig(
            system_instruction=SYSTEM_PROMPT,
            temperature=temperature,
            max_output_tokens=max_output_tokens,
        ),
    )
    return (response.text or "").strip()


def run_agent_turn(
    client: genai.Client,
    model: str,
    messages,
    temperature: float,
    max_output_tokens: int,
) -> str:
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
        reply = generate(client, model, messages, temperature, max_output_tokens)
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
    parser = argparse.ArgumentParser(description="Primitive Gemini-backed tool-using agent")
    parser.add_argument("--model", default=DEFAULT_MODEL, help="Gemini model id to call")
    parser.add_argument("--temperature", type=float, default=0.2)
    parser.add_argument("--max-output-tokens", type=int, default=512)
    args = parser.parse_args()

    api_key = load_api_key()
    client = genai.Client(api_key=api_key)

    # The running conversation. Every user message, assistant reply, and tool
    # result gets appended here, so it's what gives the agent "memory" across
    # turns within a single CLI session. (Unlike the vLLM version, the system
    # prompt is not stored here — Gemini takes it as a separate config field.)
    messages = []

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
        reply = run_agent_turn(client, args.model, messages, args.temperature, args.max_output_tokens)
        print(f"agent> {reply}\n")


if __name__ == "__main__":
    main()
