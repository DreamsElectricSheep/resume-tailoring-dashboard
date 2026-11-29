"""
Recruiter screen for a drafted resume -- runs on every Generate, after the
drafting call and before the edit page, and edits the draft on its own.
draft_resume_content() writes the resume one employer at a time and nothing
looked at the result as a whole, so a draft could reach the edit page with
two bullets telling the same story, nine bullets under one job, and a third
page (a real draft on 2026-11-28 had all three).

Three layers, deliberately split:
  - Code measures what can be measured exactly: pages from the real PDF
    layout, bullets per job against a cap set by how recent the job is,
    near-verbatim repeats, broken text like "across the, domestic", and
    the posting's key terms (the same missing_terms() check behind the edit
    page's posting-language card).
  - screen_resume_draft() in gemini_client.py, prompted as a master
    recruiter and ATS expert, makes the judgment calls: consolidating
    bullets that say the same thing, matching every responsibility and
    requirement the draft has evidence for in the posting's own words,
    choosing what to cut. Each bullet it returns names the draft bullets it
    came from.
  - Every rewritten bullet is then checked against its own sources: in
    code for numbers, and by verify_screened_bullets() for meaning (a
    swapped partner or domain, a number moved, a phrase that lost a word).
    A failing bullet gets one corrective re-screen, then goes back to its
    drafted wording.
The caps and the two-page limit are enforced here in code last, so neither
depends on the model following an instruction.
"""

import copy
import re
from datetime import date

from gemini_client import screen_resume_draft, verify_screened_bullets, missing_terms, _numbers_in
from pdf_builder import page_count, bullet_lines

MAX_PAGES = 2
MIN_BULLETS = 2
MAX_LISTED = 5  # repeats/broken spots listed by name; the rest are counted
# Usual recruiter guidance: the most detail where the reader looks first,
# older jobs kept short.
CAP_CURRENT, CAP_RECENT, CAP_OLDER = 6, 4, 3
RECENT_YEARS = 10
LONG_BULLET_LINES = 3


def bullet_caps(employment_meta: list[dict]) -> dict:
    """role_key -> most bullets that job gets: 6 for the current job, 4 for
    one that ended in the last 10 years, 3 for anything older."""
    this_year = date.today().year
    caps = {}
    for m in employment_meta:
        dates = m.get("dates", "")
        if "present" in dates.lower():
            caps[m["role_key"]] = CAP_CURRENT
            continue
        years = re.findall(r"(?:19|20)\d{2}", dates)
        ended = int(years[-1]) if years else this_year
        caps[m["role_key"]] = CAP_RECENT if this_year - ended <= RECENT_YEARS else CAP_OLDER
    return caps


def _words(bullet: str) -> list[str]:
    desc = bullet.split(": ", 1)[1] if ": " in bullet[:70] else bullet
    return re.findall(r"[a-z0-9]+", desc.lower())


def duplicate_pairs(experience: list[dict]) -> list[dict]:
    """Bullets sharing a run of 6 words -- near-verbatim repeats like two
    bullets that open with the same activity and the same metric. Repeats
    in different words are the screener's call; this is the part code can
    say for certain."""
    flat = [(job["employer"], b) for job in experience for b in job["bullets"]]
    runs = [{tuple(w[i:i + 6]) for i in range(len(w) - 5)} for w in (_words(b) for _, b in flat)]
    pairs = []
    for i in range(len(flat)):
        for j in range(i + 1, len(flat)):
            if runs[i] & runs[j]:
                pairs.append({"employer": flat[i][0], "a": flat[i][1], "b": flat[j][1]})
    return pairs


_BROKEN = [
    (re.compile(r"\b(?:the|a|an|of|and|or|to|in|across|with|for)\s*,", re.I), "a word is missing before a comma"),
    (re.compile(r",\s*[,.;:]"), "doubled punctuation"),
    (re.compile(r"\(\s*\)"), "empty parentheses"),
    (re.compile(r"\b(\w+)\s+\1\b", re.I), "a word repeated twice in a row"),
]


def broken_text(text: str) -> list[str]:
    return [problem for pattern, problem in _BROKEN if pattern.search(text or "")]


def _listed(lines: list[str], what: str) -> list[str]:
    if len(lines) <= MAX_LISTED:
        return lines
    return lines[:MAX_LISTED] + [f"...and {len(lines) - MAX_LISTED} more {what}."]


def _problem_lines(found: dict, repeat_intro: str) -> list[str]:
    repeats = [f'{repeat_intro}: "{d["a"]}" and "{d["b"]}"' for d in found["duplicates"]]
    broken = [f'Broken text ({b["problem"]}): "{b["text"]}"' for b in found["broken"]]
    return _listed(repeats, "pairs of bullets that repeat each other") + _listed(broken, "spots with broken text")


def resume_text(state: dict) -> str:
    parts = [state["summary"]]
    for job in state["experience"]:
        parts.extend(job["bullets"])
    return "\n".join(parts + state["skills"] + state["education"] + state["interests"])


def check(state: dict, caps: dict, posting_terms: list[dict]) -> dict:
    """Everything code can measure about a resume state, for the screener's
    prompt and for the edit page's before/after."""
    broken = [{"text": t, "problem": p}
              for t in [state["summary"]] + [b for job in state["experience"] for b in job["bullets"]]
              for p in broken_text(t)]
    terms = list(dict.fromkeys(t for item in posting_terms for t in item.get("terms") or []))
    return {
        "pages": page_count(state),
        "bullets": sum(len(job["bullets"]) for job in state["experience"]),
        "over_cap": [{"employer": job["employer"], "count": len(job["bullets"]),
                      "cap": caps.get(job["role_key"], CAP_RECENT)}
                     for job in state["experience"] if len(job["bullets"]) > caps.get(job["role_key"], CAP_RECENT)],
        "duplicates": duplicate_pairs(state["experience"]),
        "broken": broken,
        "long": [{"employer": job["employer"], "text": b, "lines": n}
                 for job in state["experience"] for b in job["bullets"]
                 if (n := bullet_lines(b)) >= LONG_BULLET_LINES],
        "terms_total": len(terms),
        "terms_missing": missing_terms(resume_text(state), terms),
    }


def _by_role_key(returned: dict, experience: list[dict]) -> dict:
    """The screener's jobs keyed by our role_key. It doesn't always hand a
    key back exactly: the first live run returned each job's whole heading
    ("EMPLOYER  |  Title  |  dates") as its key, and an exact match left
    every job unscreened."""
    def norm(s: str) -> str:
        return re.sub(r"[^a-z0-9]", "", (s or "").lower())
    ours = {norm(job["role_key"]): job["role_key"] for job in experience}
    matched = {}
    for key, items in returned.items():
        head = norm(re.sub(r"^\s*role(\s+key)?\s*:?\s*", "", key, flags=re.I).split("|")[0])
        role_key = ours.get(head)
        if role_key is None:
            hits = [rk for n, rk in ours.items() if n.startswith(head) or head.startswith(n)]
            role_key = hits[0] if len(hits) == 1 else None
        if role_key and role_key not in matched:
            matched[role_key] = items
    return matched


def _take(draft: dict, result: dict) -> tuple[dict, list[dict], list[str]]:
    """A copy of the draft with the screener's bullets in, job by job, plus
    every new bullet with its sources for the fact check, and warnings. A
    job the screener left out or cut below MIN_BULLETS keeps its drafted
    bullets."""
    state = copy.deepcopy(draft)
    by_role = _by_role_key(result.get("experience_bullets") or {}, state["experience"])
    taken, warnings = [], []
    for job in state["experience"]:
        items = by_role.get(job["role_key"]) or []
        if len(items) < min(MIN_BULLETS, len(job["bullets"])):
            warnings.append(f"The screen {'left out' if not items else 'cut too much from'} {job['employer']}, "
                            f"so its drafted bullets were kept.")
            continue
        drafted = job["bullets"]
        for pos, it in enumerate(items):
            used = [n for n in it["from"] if 1 <= n <= len(drafted)]
            # No usable provenance: check it against the whole job instead.
            taken.append({"role_key": job["role_key"], "employer": job["employer"], "pos": pos,
                          "bullet": it["bullet"], "from": used,
                          "sources": [drafted[n - 1] for n in used] or drafted})
        job["bullets"] = [it["bullet"] for it in items]
    summary = result.get("tailored_summary", "").strip()
    if summary and not (_numbers_in(summary) - _numbers_in(resume_text(draft))):
        state["summary"] = summary
    return state, taken, warnings


def _unfaithful(taken: list[dict]) -> tuple[dict, list[str]]:
    """{index into taken: problem} for bullets that say more than their
    sources: numbers checked here, meaning by verify_screened_bullets().
    A bullet left exactly as drafted isn't sent to the check."""
    bad = {}
    for i, t in enumerate(taken):
        added = _numbers_in(t["bullet"]) - _numbers_in(" ".join(t["sources"]))
        if added:
            bad[i] = "it has numbers its source bullets don't: " + ", ".join(sorted(added))
    to_check = [i for i, t in enumerate(taken) if i not in bad and t["sources"] != [t["bullet"]]]
    warnings = []
    if to_check:
        try:
            found = verify_screened_bullets([taken[i] for i in to_check])
            for k, problem in found.items():
                if 0 <= k < len(to_check):
                    bad[to_check[k]] = problem
        except Exception as e:
            warnings.append(f"The fact check on the screened bullets couldn't run ({e}); "
                            f"only their numbers were checked.")
    return bad, warnings


def _drop(state: dict, keep: dict, reason: str, report: dict):
    for job in state["experience"]:
        for b in job["bullets"][keep[job["role_key"]]:]:
            report["dropped"].append({"employer": job["employer"], "text": b, "reason": reason})
        job["bullets"] = job["bullets"][:keep[job["role_key"]]]


def screen_resume(state: dict, job_fields: dict, posting_terms: list[dict],
                  employment_meta: list[dict]) -> tuple[dict, dict]:
    """Returns (screened state, report for the edit page). Never raises: if
    the screening call fails, the draft still gets the caps and the
    two-page fit, and the report says the judgment pass didn't run."""
    caps = bullet_caps(employment_meta)
    before = check(state, caps, posting_terms)
    report = {"before": before, "draft": copy.deepcopy(state["experience"]), "changes": [],
              "cut": [], "dropped": [], "sent_back": [], "reverted": [], "unsupported": [], "warnings": [],
              "screened": False}
    screened = copy.deepcopy(state)

    try:
        result = screen_resume_draft(job_fields, state, caps, before, posting_terms)
        screened, taken, warnings = _take(state, result)
        bad, check_warnings = _unfaithful(taken)
        if bad:
            report["sent_back"] = [{"employer": taken[i]["employer"], "text": taken[i]["bullet"], "problem": p}
                                   for i, p in bad.items()]
            correction = "\n".join(
                ["- A previous screen of this draft changed what these bullets say. Keep each one "
                 "faithful to its source bullets this time:"]
                + [f'  * "{taken[i]["bullet"]}" ({problem})' for i, problem in bad.items()])
            result = screen_resume_draft(job_fields, state, caps, before, posting_terms, correction=correction)
            screened, taken, warnings = _take(state, result)
            bad, check_warnings = _unfaithful(taken)
            # Still unfaithful after the retry: back to the drafted wording.
            for i, problem in bad.items():
                t = taken[i]
                job = next(j for j in screened["experience"] if j["role_key"] == t["role_key"])
                job["bullets"][t["pos"]] = t["sources"][0]
                report["reverted"].append({"employer": t["employer"], "text": t["bullet"], "problem": problem})
        report["warnings"] += warnings + check_warnings
        report["changes"] = result.get("changes", [])
        report["unsupported"] = result.get("unsupported", [])
        # Drafted bullets no screened bullet came from -- only knowable for a
        # job where every screened bullet named its sources.
        for job in state["experience"]:
            mine = [t for t in taken if t["role_key"] == job["role_key"]]
            if mine and all(t["from"] for t in mine):
                used = {n for t in mine for n in t["from"]}
                report["cut"] += [{"employer": job["employer"], "text": b}
                                  for n, b in enumerate(job["bullets"], 1) if n not in used]
        report["screened"] = True
    except Exception as e:
        report["warnings"].append(f"The recruiter screen couldn't run ({e}), so only the bullet limits "
                                  f"and the two-page fit were applied.")

    # Caps, then pages: the screener ordered each job most relevant first, so
    # cutting from the end drops the least relevant bullet.
    _drop(screened, {job["role_key"]: caps.get(job["role_key"], CAP_RECENT) for job in screened["experience"]},
          "over the bullet limit for that job", report)
    while page_count(screened) > MAX_PAGES:
        # Oldest job first: older roles are the ones recruiters expect to be short.
        job = next((j for j in reversed(screened["experience"]) if len(j["bullets"]) > MIN_BULLETS), None)
        if job is None:
            break
        _drop(screened, {j["role_key"]: len(j["bullets"]) - (j is job) for j in screened["experience"]},
              "to fit two pages", report)

    after = check(screened, caps, posting_terms)
    report["after"] = after
    if after["pages"] > MAX_PAGES:
        report["warnings"].append(f"Still {after['pages']} pages with every job at {MIN_BULLETS} bullets. "
                                  f"Shorten the summary, skills, or projects by hand.")
    report["warnings"] += _problem_lines(after, "These two bullets still repeat each other")
    lost = [t for t in after["terms_missing"] if t not in before["terms_missing"]]
    if lost:
        report["warnings"].append("Posting terms that were on the draft but aren't after screening: "
                                  + ", ".join(lost) + ". Work them back in where they're true.")
    report["terms_covered_before"] = before["terms_total"] - len(before["terms_missing"])
    report["terms_covered_after"] = after["terms_total"] - len(after["terms_missing"])
    return screened, report


def final_check(state: dict, employment_meta: list[dict]) -> list[str]:
    """For Generate PDF: the code checks only, on the resume exactly as the
    candidate left it -- reported, never changed, since by then every line
    is the candidate's own choice."""
    caps = bullet_caps(employment_meta)
    found = check(state, caps, [])
    out = []
    if found["pages"] > MAX_PAGES:
        out.append(f"This PDF is {found['pages']} pages. Recruiters expect 2 at most.")
    for o in found["over_cap"]:
        out.append(f"{o['employer']} has {o['count']} bullets; {o['cap']} is the usual most for that job.")
    return out + _problem_lines(found, "Two bullets repeat each other")
