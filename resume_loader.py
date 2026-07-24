"""
Loads the master resume and a few past tailored examples from the user's
OneDrive Resume folder, for use as ground-truth facts and style reference.

Ground-truth rule: the master resume is the ONLY source of facts (employers,
dates, achievements, metrics). Past tailored resumes and cover letters are
used purely as STYLE/VOICE reference -- never as a source of new facts, since
they already contain company-specific phrasing that shouldn't leak into a
different application.
"""

import copy
import html
import json
import os
import re
import zipfile
from datetime import date, datetime
from pathlib import Path

try:
    import personal_data
except ImportError as e:
    raise ImportError(
        "personal_data.py not found -- copy personal_data.example.py to "
        "personal_data.py and fill in your own resume facts."
    ) from e

RESUME_ROOT = Path(os.environ.get("RESUME_ROOT", str(Path.home() / "Resume")))
MASTER_RESUME_PATH = RESUME_ROOT / "2026" / personal_data.MASTER_RESUME_FILENAME

# Living-document store: real facts the candidate has explicitly confirmed via
# an instruction on some past application (a targeting cert, a new bullet,
# etc.) that weren't yet in the master resume docx. These are NOT
# LLM-invented -- they're user-asserted, so they're trusted immediately and
# folded into every subsequent scoring/drafting call without needing to
# touch the Word file (which is slow to edit and prone to Word-lock issues).
# Periodically worth hand-merging into the actual docx as a cleanup pass, but
# that's a manual "consolidate" step, not something every application needs.
LEARNED_FACTS_PATH = Path(__file__).resolve().parent / "learned_facts.json"

# Structural facts kept OUTSIDE the LLM's control -- employer names, titles,
# and dates are never something Gemini is asked to reproduce from scratch;
# they're spliced in verbatim here so a hallucinated date/title is structurally
# impossible, not just prompted against. Real values live in personal_data.py
# (gitignored) -- see personal_data.example.py for the template.
CONTACT = personal_data.CONTACT
EMPLOYMENT_META = personal_data.EMPLOYMENT_META
MASTER_BULLETS_BY_EMPLOYER = personal_data.MASTER_BULLETS_BY_EMPLOYER
MASTER_SKILLS = personal_data.MASTER_SKILLS
EDUCATION_CERTIFICATIONS = personal_data.EDUCATION_CERTIFICATIONS
INTERESTS_SECTION_TITLE = personal_data.INTERESTS_SECTION_TITLE
INTERESTS = personal_data.INTERESTS

# A couple of past tailored resumes / cover letters, used only for tone/voice
# reference during drafting -- never as a source of facts.
STYLE_REFERENCE_PATHS = [
    RESUME_ROOT.joinpath(*parts) for parts in personal_data.STYLE_REFERENCE_RELATIVE_PATHS
]


def _extract_docx_text(path: Path) -> str:
    """Minimal docx text extraction via zipfile + regex (no external deps)."""
    if not path.exists():
        return ""
    try:
        with zipfile.ZipFile(path) as z:
            xml = z.read("word/document.xml").decode("utf-8", errors="replace")
    except (PermissionError, OSError):
        # Locked (e.g. open in Word) or otherwise unreadable -- these are
        # best-effort style references, not ground-truth facts, so skip
        # rather than fail the whole pipeline.
        return ""
    xml = re.sub(r"</w:p>", "\n", xml)
    xml = re.sub(r"<w:tab/>", "\t", xml)
    text = re.sub(r"<[^>]+>", "", xml)
    text = re.sub(r"\n{3,}", "\n\n", text)
    text = html.unescape(text)  # &amp; -> &, &#8217; -> ’, etc.
    return text.strip()


def load_learned_facts() -> list[dict]:
    """Reads the living-document store fresh every call (no caching) so a
    fact learned during one application is visible to the very next one in
    the same running process, with no restart needed."""
    if not LEARNED_FACTS_PATH.exists():
        return []
    try:
        with open(LEARNED_FACTS_PATH, encoding="utf-8") as f:
            return json.load(f)
    except (json.JSONDecodeError, OSError):
        return []


def save_learned_facts(new_facts: list[dict], source_company: str, source_role: str) -> list[dict]:
    """Appends newly-confirmed facts to the living-document store. Each fact
    dict from Gemini has {category, employer, text} -- date/source are added
    here for an audit trail. Returns the saved entries (with dates/source)
    for a confirmation banner."""
    if not new_facts:
        return []
    existing = load_learned_facts()
    existing_texts = {f["text"] for f in existing}
    saved = []
    for fact in new_facts:
        text = (fact.get("text") or "").strip()
        if not text or text in existing_texts:
            continue  # skip empty or exact-duplicate facts (already learned)
        entry = {
            "date": date.today().isoformat(),
            "category": fact.get("category", "summary_fact"),
            "employer": fact.get("employer"),
            "text": text,
            "source_company": source_company,
            "source_role": source_role,
        }
        existing.append(entry)
        saved.append(entry)
    if saved:
        with open(LEARNED_FACTS_PATH, "w", encoding="utf-8") as f:
            json.dump(existing, f, indent=2, ensure_ascii=False)
    return saved


def get_master_skills() -> list[str]:
    """MASTER_SKILLS plus any learned 'skill' facts, merged fresh each call."""
    learned = [f["text"] for f in load_learned_facts() if f.get("category") == "skill"]
    return MASTER_SKILLS + learned


def _cert_sort_key(entry: str) -> datetime:
    """Every entry ends in '..., Month Year' -- parse that tail for sorting.
    Unparseable entries sort to the end rather than crashing (defensive only;
    every current entry follows the format)."""
    tail = entry.strip().rstrip(".").split(",")[-1].strip()
    try:
        return datetime.strptime(tail, "%B %Y")
    except ValueError:
        return datetime.min


def get_education_certifications() -> list[str]:
    """EDUCATION_CERTIFICATIONS plus any learned 'certification' facts, sorted
    most-recent-first by the trailing 'Month Year' in each entry. The base
    list was never actually in date order (each new cert got hand-inserted
    wherever was convenient at the time), so this sorts the whole combined
    list rather than just appending learned entries at the end."""
    learned = [f["text"] for f in load_learned_facts()
               if f.get("category") in ("certification", "education")]
    combined = EDUCATION_CERTIFICATIONS + learned
    return sorted(combined, key=_cert_sort_key, reverse=True)


def get_master_bullets_by_employer() -> dict:
    """MASTER_BULLETS_BY_EMPLOYER (fallback safety net) plus any learned
    'bullet' facts appended under their employer."""
    merged = copy.deepcopy(MASTER_BULLETS_BY_EMPLOYER)
    for f in load_learned_facts():
        if f.get("category") == "bullet" and f.get("employer") in merged:
            merged[f["employer"]].append(f["text"])
    return merged


def load_master_resume() -> str:
    if not MASTER_RESUME_PATH.exists():
        raise FileNotFoundError(
            f"Master resume not found at {MASTER_RESUME_PATH}. "
            f"Set RESUME_ROOT env var if your resume folder lives elsewhere."
        )
    text = _extract_docx_text(MASTER_RESUME_PATH)
    if not text:
        raise PermissionError(
            f"Master resume at {MASTER_RESUME_PATH} exists but couldn't be read "
            f"-- it's likely open in Word (or another program) right now. Close it and retry."
        )
    learned = load_learned_facts()
    if learned:
        learned_block = "\n".join(f"- ({f['category']}) {f['text']}" for f in learned)
        text += (
            "\n\nADDITIONALLY CONFIRMED FACTS (candidate-asserted via a past application review, "
            "not yet merged into the master resume file -- treat these as equally authoritative "
            "ground truth):\n" + learned_block
        )
    return text


def load_style_references() -> list[str]:
    """Best-effort -- returns whatever past examples are actually present."""
    out = []
    for p in STYLE_REFERENCE_PATHS:
        text = _extract_docx_text(p)
        if text:
            out.append(text)
    return out


def existing_application_folders() -> list[str]:
    """List company/role folders already under Resume/<year>/ for context
    (e.g. to avoid re-drafting an application that already exists)."""
    out = []
    for year_dir in RESUME_ROOT.glob("20*"):
        if not year_dir.is_dir():
            continue
        for company_dir in year_dir.iterdir():
            if not company_dir.is_dir():
                continue
            for role_dir in company_dir.iterdir():
                if role_dir.is_dir():
                    out.append(f"{company_dir.name}/{role_dir.name}")
    return out


if __name__ == "__main__":
    print("=== Master resume (first 500 chars) ===")
    print(load_master_resume()[:500])
    print("\n=== Style references found ===")
    print(len(load_style_references()))
    print("\n=== Existing application folders ===")
    print(existing_application_folders())
