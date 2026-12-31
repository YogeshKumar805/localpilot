"""Web search tool using DuckDuckGo (no API key required).

Uses the `ddgs` package as the primary backend. If it fails (network issue,
library-internal error, rate limiting, ...) we fall back to scraping
DuckDuckGo's plain HTML endpoint directly with requests + BeautifulSoup, so a
single flaky dependency can't take the whole tool down.
"""
from __future__ import annotations

import logging

import requests
from bs4 import BeautifulSoup

import config
from agent.schemas import Source, ToolResult

logger = logging.getLogger("localpilot.tools.web_search")

_HEADERS = {"User-Agent": "Mozilla/5.0 (compatible; LocalPilotAgent/1.0)"}


def _search_via_ddgs(query: str, max_results: int) -> list[dict]:
    from ddgs import DDGS

    with DDGS() as ddgs:
        raw = list(ddgs.text(query, max_results=max_results, backend="duckduckgo"))
    results = []
    for r in raw:
        results.append(
            {
                "title": r.get("title", "").strip(),
                "url": r.get("href") or r.get("link") or "",
                "snippet": (r.get("body") or r.get("snippet") or "").strip(),
            }
        )
    return results


def _search_via_html_fallback(query: str, max_results: int) -> list[dict]:
    resp = requests.post(
        "https://html.duckduckgo.com/html/",
        data={"q": query},
        headers=_HEADERS,
        timeout=config.REQUEST_TIMEOUT,
    )
    resp.raise_for_status()
    soup = BeautifulSoup(resp.text, "lxml")

    results = []
    for result in soup.select(".result")[:max_results]:
        link = result.select_one(".result__a")
        snippet = result.select_one(".result__snippet")
        if not link:
            continue
        results.append(
            {
                "title": link.get_text(strip=True),
                "url": link.get("href", ""),
                "snippet": snippet.get_text(strip=True) if snippet else "",
            }
        )
    return results


def web_search(arguments: dict) -> ToolResult:
    query = str(arguments.get("query", "")).strip()
    if not query:
        return ToolResult(ok=False, observation="No search query provided.", error="missing 'query' argument")

    max_results = min(int(arguments.get("max_results", config.SEARCH_RESULTS_LIMIT) or config.SEARCH_RESULTS_LIMIT), 10)

    results: list[dict] = []
    last_error = None
    for backend_name, backend in (("ddgs", _search_via_ddgs), ("html_fallback", _search_via_html_fallback)):
        try:
            results = backend(query, max_results)
            if results:
                logger.info("web_search via %s returned %d results for %r", backend_name, len(results), query)
                break
        except Exception as exc:  # noqa: BLE001 - any backend failure should try the next one
            last_error = exc
            logger.warning("web_search backend %s failed: %s", backend_name, exc)
            continue

    if not results:
        msg = "Web search returned no results" + (f" ({last_error})" if last_error else "")
        return ToolResult(ok=False, observation=msg, error=str(last_error) if last_error else "no results")

    sources = [Source(title=r["title"] or r["url"], url=r["url"]) for r in results if r.get("url")]

    lines = [f"Found {len(results)} results for '{query}':"]
    for i, r in enumerate(results, 1):
        snippet = (r["snippet"][:220] + "...") if len(r["snippet"]) > 220 else r["snippet"]
        lines.append(f"{i}. {r['title']}\n   {r['url']}\n   {snippet}")
    observation = "\n".join(lines)

    return ToolResult(ok=True, observation=observation, sources=sources, display=observation)
