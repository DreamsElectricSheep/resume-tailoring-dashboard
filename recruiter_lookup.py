"""
Who to send a direct note to after applying, for the "Reach the recruiter"
card on edit.html.

Names of real people never come from the LLM. Probed 2026-11-01: asked
"who recruits for Bridgewater?", Gemini answered from memory (no search
grounding was actually applied on this key) and gave three different sets
of names across three identical calls, plus a confident, wrong email
domain with an invented "evidence" quote. So this module only offers two
sources that are real records:

  1. LinkedIn people-search links. The candidate opens them while logged
     in and picks the person themselves -- nothing here scrapes LinkedIn.
  2. Hunter.io (optional, needs HUNTER_API_KEY in .env; free tier is 50
     credits/month): the company's actual email domain + address pattern,
     any recruiting/HR people it has on record, and a per-name email
     lookup. Results are cached per company in recruiter_cache.json so
     regenerating the same application's PDF doesn't burn credits.

DuckDuckGo (web_research.py's search) isn't used: as of 2026-11-01 it
answers scripted queries with a CAPTCHA.
"""

import json
import os
import time
from pathlib import Path
from urllib.parse import quote

import requests

HUNTER_API_KEY = os.environ.get("HUNTER_API_KEY", "")
HUNTER_BASE = "https://api.hunter.io/v2"
CACHE_PATH = Path(__file__).resolve().parent / "recruiter_cache.json"
CACHE_TTL_SECONDS = 30 * 86400


def linkedin_search_links(company: str, function_keyword: str = "",
                          hiring_manager_title: str = "") -> list[dict]:
    """People-search URLs, opened by the candidate in their own logged-in
    browser. Keyword search can't pin "current company" without LinkedIn's
    internal company ID, so the card tells them to apply that filter."""
    def link(label, keywords):
        return {"label": label,
                "url": "https://www.linkedin.com/search/results/people/?keywords=" + quote(keywords)}

    links = [link(f"{company} recruiters", f"{company} recruiter"),
             link(f"{company} talent acquisition", f"{company} talent acquisition")]
    if function_keyword:
        links.append(link(f"Recruiters who cover {function_keyword}",
                          f"{company} {function_keyword} recruiter"))
    if hiring_manager_title:
        links.append(link(f"Likely hiring manager ({hiring_manager_title})",
                          f"{company} {hiring_manager_title}"))
    return links


def _load_cache() -> dict:
    try:
        return json.loads(CACHE_PATH.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}


def _save_cache(cache: dict):
    CACHE_PATH.write_text(json.dumps(cache, indent=2), encoding="utf-8")


def _hunter_error(r: requests.Response) -> str:
    if r.status_code == 401:
        return "Hunter rejected the API key -- check HUNTER_API_KEY in .env."
    if r.status_code == 429:
        return "Hunter's monthly credits are used up (they reset monthly)."
    if r.status_code == 403:
        return "Hunter rate limit hit -- try again in a minute."
    try:
        detail = r.json()["errors"][0]["details"]
    except (ValueError, KeyError, IndexError, TypeError):
        detail = r.text[:200]
    return f"Hunter returned HTTP {r.status_code}: {detail}"


def _hunter_unreachable(e: requests.RequestException) -> str:
    """Names the failure type only: the exception's own text can include the
    request URL, and the API key is in that URL's query string."""
    return f"Couldn't reach Hunter ({type(e).__name__})."


def hunter_company_contacts(company: str) -> dict:
    """Domain Search by company name: the email domain Hunter matched (shown
    so a wrong match is obvious), the address pattern, and up to 10 people
    in HR/recruiting. {"enabled": False} when no key is configured."""
    if not HUNTER_API_KEY:
        return {"enabled": False}
    cache_key = "company:" + company.strip().lower()
    cache = _load_cache()
    hit = cache.get(cache_key)
    if hit and time.time() - hit["fetched_at"] < CACHE_TTL_SECONDS:
        return {**hit["result"], "enabled": True, "cached": True}

    try:
        r = requests.get(f"{HUNTER_BASE}/domain-search", timeout=20, params={
            "company": company, "department": "hr", "type": "personal",
            "limit": 10,  # the free plan's per-search maximum
            "api_key": HUNTER_API_KEY,
        })
    except requests.RequestException as e:
        return {"enabled": True, "error": _hunter_unreachable(e)}
    if r.status_code != 200:
        return {"enabled": True, "error": _hunter_error(r)}

    data = r.json().get("data") or {}
    result = {
        "domain": data.get("domain"),
        "organization": data.get("organization"),
        "pattern": data.get("pattern"),
        "contacts": [{
            "first_name": e.get("first_name") or "",
            "last_name": e.get("last_name") or "",
            "position": e.get("position") or "",
            "email": e.get("value") or "",
            "confidence": e.get("confidence"),
            "linkedin": e.get("linkedin") or "",
        } for e in data.get("emails") or [] if e.get("value")],
    }
    cache[cache_key] = {"fetched_at": time.time(), "result": result}
    _save_cache(cache)
    return {**result, "enabled": True, "cached": False}


def hunter_find_email(domain: str, company: str, first_name: str, last_name: str) -> dict:
    """Email Finder for one specific person the candidate found on LinkedIn.
    Hunter only charges a credit when it finds an address."""
    if not HUNTER_API_KEY:
        return {"error": "Add HUNTER_API_KEY to .env to look up exact addresses."}
    cache_key = f"person:{(domain or company).lower()}:{first_name.lower()}:{last_name.lower()}"
    cache = _load_cache()
    if cache_key in cache:
        return cache[cache_key]["result"]

    params = {"first_name": first_name, "last_name": last_name, "api_key": HUNTER_API_KEY}
    if domain:
        params["domain"] = domain
    else:
        params["company"] = company
    try:
        r = requests.get(f"{HUNTER_BASE}/email-finder", params=params, timeout=30)
    except requests.RequestException as e:
        return {"error": _hunter_unreachable(e)}
    if r.status_code != 200:
        return {"error": _hunter_error(r)}

    data = r.json().get("data") or {}
    result = {
        "email": data.get("email"),
        "score": data.get("score"),
        "verification": (data.get("verification") or {}).get("status"),
        "position": data.get("position") or "",
    }
    if result["email"]:
        cache[cache_key] = {"fetched_at": time.time(), "result": result}
        _save_cache(cache)
    return result
