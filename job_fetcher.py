"""
Fetches a job posting's text from a URL. Plenty of ATS sites (LinkedIn behind
a login wall, some Greenhouse boards behind bot-detection) won't yield usable
text to a plain request -- this is expected and handled by the caller falling
back to a manual-paste textarea, not by adding scraping workarounds here.
"""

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


def fetch_job_posting(url: str) -> FetchResult:
    try:
        r = requests.get(url, headers=HEADERS, timeout=20)
    except requests.RequestException as e:
        return FetchResult(False, reason=f"Request failed: {e}")

    if r.status_code != 200:
        return FetchResult(False, reason=f"HTTP {r.status_code} -- site likely blocks automated requests")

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
