"""Wolfram Alpha computational knowledge (CLAUDE.md §6).

Scoped to the DB Agent, alongside the database, because both answer the same
KIND of question: precise, structured, factual lookup - unit conversions,
physical constants, dates, symbolic maths, "population of Czechia in 2020".
Web search, by contrast, answers "what are people saying about X", which is
the Research Agent's job.

Needs a free AppID from https://developer.wolframalpha.com. Without
WOLFRAM_APP_ID in .env this tool is not registered at all, and /tools explains
why (see the `requires` note in mcp_server/registry.py).

>> WHICH WOLFRAM ENDPOINT, AND WHY IT MATTERS.
>> Wolfram exposes several, and the obvious one is the wrong one here:
>>
>>   /v2/query        the full XML API. Returns every "pod" - plots, alternate
>>                    forms, source citations. Thousands of tokens of XML to
>>                    answer "how many km in a mile".
>>   /v1/result       ONE plain-text line. What we use.
>>   /v1/spoken       a sentence phrased for a voice assistant.
>>
>> /v1/result is right precisely because it is lossy: the caller is a language
>> model that is going to restate the answer in its own words anyway, so the
>> plots and alternate forms are pure cost. Its documented failure is a 501
>> when the query has no single short answer - which we translate into a
>> suggestion to rephrase rather than an HTTP error nobody can act on.
"""

from __future__ import annotations

import os

import httpx

from mcp_server.registry import mcp_tool

RESULT_URL = "https://api.wolframalpha.com/v1/result"
APP_ID_ENV = "WOLFRAM_APP_ID"
TIMEOUT = 20.0


def _requires_app_id() -> str | None:
    if not os.environ.get(APP_ID_ENV, "").strip():
        return (
            f"{APP_ID_ENV} is not set - get a free AppID at "
            f"https://developer.wolframalpha.com and add it to .env"
        )
    return None


@mcp_tool(
    requires=_requires_app_id,
    description=(
        "Ask Wolfram Alpha a factual or computational question and get one "
        "short authoritative answer. Best for: unit and currency conversions, "
        "physical and chemical constants, symbolic maths (integrals, "
        "derivatives, equation solving), date arithmetic, astronomical data, "
        "and quantitative facts about countries, elements or materials. "
        "Phrase it as a short natural-language question, e.g. 'distance from "
        "Earth to Mars' or 'integrate x^2 sin(x)'. Not for opinions, news or "
        "anything needing a paragraph - use web search for those, and the "
        "calculator tool for plain arithmetic you already have the numbers for."
    ),
)
def wolfram_alpha(query: str) -> str:
    """Ask Wolfram Alpha a short factual question."""
    if not query.strip():
        return "Error: empty query."

    app_id = os.environ.get(APP_ID_ENV, "").strip()
    if not app_id:
        # Reachable if the AppID is removed from the environment after the
        # server started. Cheap to check; confusing to omit.
        return f"Error: {APP_ID_ENV} is not set."

    try:
        response = httpx.get(
            RESULT_URL,
            params={"appid": app_id, "i": query, "units": "metric"},
            timeout=TIMEOUT,
        )
    except httpx.HTTPError as exc:
        return f"Error: Wolfram Alpha request failed ({type(exc).__name__}: {exc})."

    if response.status_code == 501:
        # Documented as "input cannot be interpreted", but in practice it also
        # means "there is no ONE-LINE answer to this" - which is a different
        # problem with a different fix, so say both.
        return (
            f"Wolfram Alpha could not produce a short answer for {query!r}. "
            f"Try rephrasing it as a single specific quantity, or use web "
            f"search if the question needs a paragraph."
        )
    if response.status_code == 403:
        return (
            f"Error: Wolfram Alpha rejected the AppID (403). Check "
            f"{APP_ID_ENV} in .env."
        )
    if response.status_code != 200:
        return f"Error: Wolfram Alpha returned HTTP {response.status_code}."

    return response.text.strip() or "Wolfram Alpha returned an empty answer."
