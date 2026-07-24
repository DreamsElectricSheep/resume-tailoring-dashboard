"""
Keyless web search for the "current state of the team" research brief.

No API key required -- uses DuckDuckGo's HTML endpoint (no JS, no auth wall),
which is intentionally lightweight and best-effort. This is a personal,
low-volume tool (one search per resume draft), not a scraper built for scale,
so a handful of simple GETs with a normal User-Agent is a reasonable citizen
here -- no bypassing of any bot-detection, no concurrent hammering.

Honesty note: if DuckDuckGo returns nothing useful, this returns an empty
result and the caller (gemini_client.research_team_brief) is instructed to
say the research was thin rather than paper over it with generic filler.
"""

import time
import requests
from bs4 import BeautifulSoup

HEADERS = {
    "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 "
                  "(KHTML, like Gecko) Chrome/124.0 Safari/537.36",
}

SEARCH_URL = "https://html.duckduckgo.com/html/"


def _search(query: str, max_results: int = 5) -> list[dict]:
    try:
        r = requests.post(SEARCH_URL, data={"q": query}, headers=HEADERS, timeout=15)
        r.raise_for_status()
    except requests.RequestException:
        return []

    soup = BeautifulSoup(r.text, "html.parser")
    results = []
    for result in soup.select(".result")[:max_results]:
        title_el = result.select_one(".result__title")
        snippet_el = result.select_one(".result__snippet")
        link_el = result.select_one(".result__url")
        if not title_el:
            continue
        results.append({
            "title": title_el.get_text(strip=True),
            "snippet": snippet_el.get_text(strip=True) if snippet_el else "",
            "url": link_el.get_text(strip=True) if link_el else "",
        })
    return results


def gather_team_research_snippets(company: str, team: str | None) -> str:
    """Runs a couple of targeted queries and returns combined snippets as
    plain text for Gemini to synthesize. Best-effort -- may return little."""
    queries = [f"{company} {team} 2026" if team else f"{company} news 2026"]
    if team:
        queries.append(f"{company} {team} launch OR announcement OR blog")
    else:
        queries.append(f"{company} engineering blog 2026")

    all_results = []
    for q in queries:
        all_results.extend(_search(q))
        time.sleep(1)  # be a reasonable citizen, not a rapid-fire scraper

    if not all_results:
        return ""

    lines = []
    seen_urls = set()
    for r in all_results:
        if r["url"] in seen_urls:
            continue
        seen_urls.add(r["url"])
        lines.append(f"- {r['title']} ({r['url']}): {r['snippet']}")

    return "\n".join(lines)
