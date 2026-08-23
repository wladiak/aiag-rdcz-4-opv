"""Wikipedia search and page lookup (CLAUDE.md §6).

Needs no credentials, which makes it the tool to reach for when demonstrating
the Research Agent on a machine with no API keys configured at all.

>> WHY TWO TOOLS AND NOT ONE "ask wikipedia" TOOL.
>> Search returns titles; a page returns tens of thousands of words. Fusing
>> them means either truncating the article so aggressively that the answer is
>> often cut off, or dumping a full page into the context on every query. Split
>> apart, the model does the cheap thing first (find the right title), then
>> pays for the expensive thing once, for the right page - and can pick a
>> section instead of the whole article.
"""

from __future__ import annotations

from typing import Any

import httpx

from mcp_server.registry import mcp_tool

USER_AGENT = "cli-memory-agent/0.1 (learning project; https://github.com/)"
API_URL = "https://en.wikipedia.org/w/api.php"

# Characters of article text returned. ~4 chars/token, so 6000 is roughly 1500
# tokens - enough to answer from, small enough that three lookups in one turn
# do not crowd out the conversation.
MAX_EXTRACT_CHARS = 6000
SEARCH_TIMEOUT = 15.0


def _api(**params: Any) -> dict[str, Any]:
    response = httpx.get(
        API_URL,
        params={"format": "json", "formatversion": 2, **params},
        headers={"User-Agent": USER_AGENT},
        timeout=SEARCH_TIMEOUT,
        follow_redirects=True,
    )
    response.raise_for_status()
    return response.json()


@mcp_tool(
    description=(
        "Search Wikipedia and return matching article titles with a one-line "
        "snippet each. Use this first to find the exact title, then call "
        "wikipedia_page with that title to read the article. Good for people, "
        "places, organisations, historical events and established concepts; "
        "for anything from the last few weeks use web search instead, since "
        "Wikipedia lags on breaking news."
    )
)
def wikipedia_search(query: str, limit: int = 5) -> str:
    """Search Wikipedia article titles."""
    if not query.strip():
        return "Error: empty search query."

    limit = max(1, min(int(limit), 10))

    try:
        payload = _api(action="query", list="search", srsearch=query, srlimit=limit)
    except httpx.HTTPError as exc:
        return f"Error: Wikipedia search failed ({type(exc).__name__}: {exc})."

    results = payload.get("query", {}).get("search", [])
    if not results:
        return f"No Wikipedia articles found for {query!r}."

    lines = []
    for entry in results:
        # The API marks matched terms with HTML spans; strip them rather than
        # feeding markup to the model.
        snippet = (
            entry.get("snippet", "")
            .replace('<span class="searchmatch">', "")
            .replace("</span>", "")
            .replace("&quot;", '"')
            .replace("&amp;", "&")
        )
        lines.append(f"- {entry['title']}: {snippet}")

    return "\n".join(lines)


@mcp_tool(
    description=(
        "Fetch the text of one Wikipedia article by its exact title (get the "
        "title from wikipedia_search first). Returns the article's plain text, "
        f"truncated to about {MAX_EXTRACT_CHARS} characters, plus the page URL "
        "so you can cite it. Pass summary_only=true for just the opening "
        "paragraphs, which is usually enough for a factual question."
    )
)
def wikipedia_page(title: str, summary_only: bool = False) -> str:
    """Fetch a Wikipedia article by title."""
    if not title.strip():
        return "Error: empty title."

    try:
        payload = _api(
            action="query",
            prop="extracts|info",
            inprop="url",
            explaintext=1,
            exintro=1 if summary_only else 0,
            redirects=1,  # follow "USA" -> "United States"
            titles=title,
        )
    except httpx.HTTPError as exc:
        return f"Error: Wikipedia lookup failed ({type(exc).__name__}: {exc})."

    pages = payload.get("query", {}).get("pages", [])
    if not pages:
        return f"No Wikipedia page found for {title!r}."

    page = pages[0]
    if page.get("missing"):
        return (
            f"No Wikipedia page titled {title!r}. Use wikipedia_search to find "
            f"the exact title - it is case- and punctuation-sensitive."
        )

    extract = (page.get("extract") or "").strip()
    if not extract:
        return f"The page {page.get('title', title)!r} exists but has no text extract."

    if len(extract) > MAX_EXTRACT_CHARS:
        extract = extract[:MAX_EXTRACT_CHARS] + "\n\n[...truncated]"

    url = page.get("fullurl", "")
    return f"{page.get('title', title)}\n{url}\n\n{extract}"
