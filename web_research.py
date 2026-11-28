"""
Web research for the "current state of the team" brief, via Gemini's Google
Search grounding (same GEMINI_API_KEY as everything else, no second account).

Replaces the original keyless DuckDuckGo scrape: as of 2026-11-01 that endpoint
answers scripted requests with HTTP 202 and a CAPTCHA page, which parsed as
zero results and left the brief silently empty on every analysis. No bypass
was attempted -- this is a sanctioned API instead.

Honesty rules, enforced in code rather than only asked for in the prompt:
  - Whether a search happened is decided by groundingMetadata, never by the
    answer text. Probed 2026-11-01: the model sometimes skips searching and
    answers anyway, with specific-sounding claims or even "the search results
    say..." wording, and no metadata at all. That answer came from model
    memory, so it's thrown away.
  - Only text that groundingSupports ties to a retrieved source is kept, and
    each statement carries those sources as links. Everything else is dropped.
  - A failed or unverifiable search comes back with unavailable_reason set and
    logs a warning, and review.html says so. Never an unexplained empty brief.

Terms (ai.google.dev/gemini-api/terms, "Grounding with Google Search"): grounded
results are for display to the person who asked, together with their Search
Suggestions, and aren't to be analyzed or extracted for another purpose. So
review.html renders search_suggestions_html beside the statements, and none of
this is fed into score_fit() or draft_resume_content() -- they get
RESEARCH_NOT_INCLUDED instead. The candidate carries across whatever is useful
themselves, through the notes box under the brief.
"""

import logging
import re
from dataclasses import dataclass, field
from datetime import date

import requests

from gemini_client import ENDPOINT, GEMINI_API_KEY, MODEL_QUALITY, NO_EM_DASH_RULE, _strip_em_dashes

logger = logging.getLogger(__name__)

# The search itself is one attempt plus one retry: skipping the search is a
# per-call model decision, so a second try often grounds where the first didn't.
MAX_ATTEMPTS = 2

RESEARCH_NOT_INCLUDED = (
    "Team research is shown to the candidate on the review page and is not included here. "
    "Make no claims about the team's current state unless the candidate's own instructions "
    "supply them."
)


@dataclass
class TeamResearch:
    # Each statement: {"text": str, "sources": [{"title": str, "url": str}, ...]}
    statements: list[dict] = field(default_factory=list)
    search_suggestions_html: str = ""
    unavailable_reason: str = ""


def _grounded_search(prompt: str) -> dict:
    """The key goes in a header, not the URL, so it can't end up in the
    exception text that research_team() turns into a log line."""
    r = requests.post(
        ENDPOINT.format(model=MODEL_QUALITY),
        headers={"x-goog-api-key": GEMINI_API_KEY},
        json={"contents": [{"parts": [{"text": prompt}]}], "tools": [{"google_search": {}}]},
        timeout=90,
    )
    r.raise_for_status()
    return (r.json().get("candidates") or [{}])[0]


def _clean_segment(text: str) -> str:
    text = re.sub(r"^\s*[-*•]\s+", "", text).replace("*", "")
    return _strip_em_dashes(text).strip()


def _verified_statements(metadata: dict) -> list[dict]:
    """Pairs each supported piece of answer text with the sources it's tied
    to. Text outside groundingSupports never gets in, because this builds from
    the supports and doesn't look at the answer itself."""
    chunks = metadata.get("groundingChunks") or []

    indices_by_text = {}
    for support in metadata.get("groundingSupports") or []:
        text = _clean_segment(support.get("segment", {}).get("text", ""))
        if text:
            indices_by_text.setdefault(text, []).extend(support.get("groundingChunkIndices") or [])

    # A sentence's opening clause is often its own support as well as part of
    # the full sentence's -- fold it in rather than showing it twice.
    for text in list(indices_by_text):
        container = next((t for t in indices_by_text if t != text and text in t), None)
        if container:
            indices_by_text[container].extend(indices_by_text.pop(text))

    statements = []
    for text, indices in indices_by_text.items():
        url_by_title = {}
        for i in indices:
            web = chunks[i].get("web") if 0 <= i < len(chunks) else None
            if web and web.get("uri"):
                url_by_title.setdefault(web.get("title") or "source", web["uri"])
        if url_by_title:
            statements.append({
                "text": text,
                "sources": [{"title": t, "url": u} for t, u in url_by_title.items()],
            })
    return statements


def research_team(company: str, team: str | None) -> TeamResearch:
    """Never raises -- /analyze should still produce a fit score when research
    is down, just with the outage stated plainly on the review page."""
    subject = f"{team} at {company}" if team else company
    # This wording decides whether the model searches at all, so re-measure the
    # grounding rate before changing it. Probed 2026-11-01 on three well-known
    # companies: asking it to leave out citations dropped grounding from 9/9 to
    # 5/9, and that alongside the other format rules to 0/12. Citations come
    # from the metadata regardless, so there's no need to ask for or against them.
    prompt = f"""Today is {date.today().isoformat()}. Search the web for recent, specific information about {subject}: product launches, org changes, public statements, incidents, or engineering blog posts from the last 12 months. Report only what the search results say. If the results are thin, unrelated, or about a different organization with a similar name, say that plainly in one line instead of padding with generic company boilerplate. Prioritize items specific to {subject} over generic "About the company" facts, and include dates where the results give them. Answer in 4-6 bullet points, each one sentence that stands on its own. No headings, no intro or closing line.

{NO_EM_DASH_RULE}
"""

    reason = ""
    for _ in range(MAX_ATTEMPTS):
        try:
            candidate = _grounded_search(prompt)
        except requests.RequestException as e:
            status = getattr(e.response, "status_code", None)
            reason = f"The search request failed ({f'HTTP {status}' if status else type(e).__name__})."
            continue

        metadata = candidate.get("groundingMetadata") or {}
        if not metadata.get("groundingChunks"):
            reason = (
                "Gemini answered without running a Google Search, so its answer came from "
                "model memory and was discarded."
            )
            continue

        statements = _verified_statements(metadata)
        if not statements:
            reason = "A search ran, but nothing in the answer could be tied to a source."
            continue

        return TeamResearch(
            statements=statements,
            search_suggestions_html=metadata.get("searchEntryPoint", {}).get("renderedContent", ""),
        )

    logger.warning("Team research unavailable for %s: %s", subject, reason)
    return TeamResearch(unavailable_reason=reason)
