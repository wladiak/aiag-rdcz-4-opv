"""Loads the system prompts that live beside this file as .md (CLAUDE.md §14).

§14: "Keep specialist agents' system prompts in separate .txt/.md files ...
so they're easy to read/edit independently of code."

>> THE REASON THAT RULE EARNS ITS KEEP.
>> Prompts are edited far more often than the code around them, and by a
>> different activity - you tune a prompt by reading it as prose, next to its
>> other paragraphs, not as a triple-quoted string indented inside a function
>> where every line wraps at a different column. Keeping them as .md files also
>> means `git diff` on a prompt change shows the sentence that changed instead
>> of a reflowed string literal.
>>
>> The cost is that a `{placeholder}` typo becomes a runtime error rather than
>> a syntax error, so `render()` below fails loudly and names the missing key
>> instead of letting str.format's KeyError escape unexplained.
"""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path

PROMPTS_DIR = Path(__file__).parent / "prompts"


@lru_cache(maxsize=None)
def load_prompt(name: str) -> str:
    """Read a prompt file by stem, e.g. load_prompt("supervisor_plan").

    Cached because these are read on every turn and never change while the
    process runs. If you are editing prompts, restart the CLI - or call
    load_prompt.cache_clear().
    """
    path = PROMPTS_DIR / f"{name}.md"
    if not path.exists():
        available = ", ".join(sorted(p.stem for p in PROMPTS_DIR.glob("*.md")))
        raise FileNotFoundError(
            f"No prompt named {name!r} in {PROMPTS_DIR}. Available: {available}"
        )
    return path.read_text(encoding="utf-8")


def render(name: str, **values: str) -> str:
    """Load a prompt and fill in its {placeholders}."""
    template = load_prompt(name)
    try:
        return template.format(**values)
    except KeyError as exc:
        raise KeyError(
            f"Prompt {name!r} contains the placeholder {exc} but render() was "
            f"not given a value for it. Passed: {', '.join(sorted(values))}"
        ) from exc
