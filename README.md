# aiag-rdcz-4-opv

Minimal, from-scratch implementations of a tool-using CLI agent (the "ReAct"
pattern: Reason + Act). Both agents share the same design — the LLM is asked,
in plain text, to either emit a small JSON object to call a tool, or answer
the user directly. There's no native function-calling API involved; a Python
loop parses the model's output and dispatches to real functions. Reading
either `simple_agent.py` end to end is a good way to understand what
frameworks like LangChain / OpenAI's or Anthropic's `tools` parameter are
actually doing under the hood.

The two projects differ only in where the model runs:

| Project | Model backend | Requires |
|---|---|---|
| [`simple-agent-vllm-huggingface`](simple-agent-vllm-huggingface) | A Hugging Face model served locally with vLLM | A GPU (tuned for a 24GB card, e.g. RTX 3090) |
| [`simple-agent-google-ai-api`](simple-agent-google-ai-api) | Google's hosted Gemini API | A Gemini API key ([get one here](https://aistudio.google.com/apikey)) — no GPU needed |

Both expose the same four tools: `calculator`, `current_time`, `word_count`,
and `reverse_text`.

## Setup

Both projects use [`uv`](https://docs.astral.sh/uv/) and Python 3.12+.

### simple-agent-vllm-huggingface

```bash
cd simple-agent-vllm-huggingface
uv sync
uv run python simple_agent.py
```

On first run it downloads the default model (`Qwen/Qwen2.5-7B-Instruct`,
~15GB) from Hugging Face and loads it into vLLM. See `--help` for options
(`--model`, `--max-model-len`, `--gpu-memory-utilization`, `--max-new-tokens`).

### simple-agent-google-ai-api

```bash
cd simple-agent-google-ai-api
uv sync
cp .env.example .env   # then edit .env and paste your Gemini API key
uv run python simple_agent.py
```

The API key is read from a git-ignored `.env` file via `python-dotenv` — it's
never hardcoded or committed. See `--help` for options (`--model`,
`--temperature`, `--max-output-tokens`), or that project's own
[README](simple-agent-google-ai-api/README.md) for details.

## Usage

Both agents present the same interactive prompt:

```
you> what's 12 * (3 + 4)?
agent> 84
```

Type `exit` or `quit` to stop.
