"""
Fetches a job posting's text from a URL. Plenty of ATS sites (LinkedIn behind
a login wall, some Greenhouse boards behind bot-detection) won't yield usable
text to a plain request -- this is expected and handled by the caller falling
back to a manual-paste textarea, not by adding scraping workarounds here.
"""

import html
import re
import requests
from bs4 import BeautifulSoup

HEADERS = {
    "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 "
                  "(KHTML, like Gecko) Chrome/124.0 Safari/537.36",
}

# Below this many characters of extracted body text, treat the fetch as a
# failure (bot-wall / JS-only page) rather than silently handing Gemini a
# near-empty posting.
MIN_USABLE_CHARS = 400


class FetchResult:
    def __init__(self, ok: bool, text: str = "", reason: str = ""):
        self.ok = ok
        self.text = text
        self.reason = reason


def _greenhouse_embed_text(url: str, page_html: str) -> str | None:
    """Company careers pages with a ?gh_jid= link usually load the posting
    via a Greenhouse JS widget, so a plain fetch only sees the page shell.
    Greenhouse's public Job Board API (unauthenticated, meant for embedding)
    serves the same posting as JSON -- resolve the board token from the
    widget's script tag and fetch that instead."""
    job_id = re.search(r"[?&]gh_jid=(\d+)", url)
    board = re.search(r"greenhouse\.io/embed/job_(?:board/js|app)\?for=([\w-]+)", page_html)
    if not (job_id and board):
        return None
    try:
        r = requests.get(
            f"https://boards-api.greenhouse.io/v1/boards/{board.group(1)}/jobs/{job_id.group(1)}",
            headers=HEADERS, timeout=20,
        )
        r.raise_for_status()
        job = r.json()
    except (requests.RequestException, ValueError):
        return None
    body = BeautifulSoup(html.unescape(job.get("content") or ""), "html.parser").get_text("\n")
    header = "\n".join(filter(None, [
        job.get("company_name"), job.get("title"), (job.get("location") or {}).get("name"),
    ]))
    return f"{header}\n\n{body}".strip()


def fetch_job_posting(url: str) -> FetchResult:
    try:
        r = requests.get(url, headers=HEADERS, timeout=20)
    except requests.RequestException as e:
        return FetchResult(False, reason=f"Request failed: {e}")

    if r.status_code != 200:
        return FetchResult(False, reason=f"HTTP {r.status_code} -- site likely blocks automated requests")

    greenhouse_text = _greenhouse_embed_text(url, r.text)
    if greenhouse_text and len(greenhouse_text) >= MIN_USABLE_CHARS:
        return FetchResult(True, text=greenhouse_text)

    soup = BeautifulSoup(r.text, "html.parser")
    for tag in soup(["script", "style", "nav", "header", "footer"]):
        tag.decompose()

    text = soup.get_text("\n")
    text = re.sub(r"\n{2,}", "\n", text)
    text = re.sub(r"[ \t]{2,}", " ", text)
    text = text.strip()

    if len(text) < MIN_USABLE_CHARS:
        return FetchResult(False, reason=(
            f"Only extracted {len(text)} characters of text -- this page is likely "
            f"JS-rendered or behind a bot-check. Paste the job description manually instead."
        ))

    return FetchResult(True, text=text)
