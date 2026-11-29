"""
Job Application Dashboard -- a personal tool for tailoring resumes to specific job postings.

Three-stage pipeline, split deliberately to avoid spending generation tokens
on postings that turn out not to be worth pursuing, and to let every section
of the resume be reviewed/edited before anything is written to disk:

  1. /analyze      -- fetch/parse job posting, extract fields, research the
                       team, score fit + honest gaps. NO resume content is
                       drafted here.
  2. /generate      -- only reached if the user reviews the gaps and clicks
                       "Generate Document" -- drafts the tailored summary/
                       bullets/skills and shows the ENTIRE resume (contact
                       info, every employer's title/dates/bullets, skills,
                       education, interests) as editable fields. Nothing is
                       saved to disk yet.
  3. /generate-pdf  -- builds the PDF from whatever is currently in the form
                       (edited or not) and saves it into
                       Resume/<year>/<Company>/<Role>/<Name> Resume <year>.pdf.
                       Re-clickable after further edits -- overwrites the
                       same file each time.

Autonomy boundary: this drafts and scores. It never submits an application
anywhere -- every output is a file on disk for a human to review, edit, and
send themselves.
"""

import json
import os
import re
import traceback
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime
from pathlib import Path

from dotenv import load_dotenv
load_dotenv(Path(__file__).resolve().parent / ".env")

from flask import Flask, render_template, request, send_file

from resume_loader import (
    load_master_resume, load_style_references, RESUME_ROOT, EMPLOYMENT_META,
    CONTACT, INTERESTS, INTERESTS_SECTION_TITLE,
    get_master_skills, get_education_certifications, get_master_bullets_by_employer,
    save_learned_facts,
)
from job_fetcher import fetch_job_posting
from web_research import research_team, RESEARCH_NOT_INCLUDED
from gemini_client import (
    extract_job_posting, score_fit, draft_resume_content, apply_resume_edit,
    draft_recruiter_outreach, map_requirement_coverage, compose_checklist_bullets,
    suggest_bullet_options, PLACEHOLDER_RE,
)
from pdf_builder import build_resume_pdf
from resume_screener import screen_resume, final_check
from recruiter_lookup import linkedin_search_links, hunter_company_contacts, hunter_find_email

app = Flask(__name__)

CURRENT_YEAR = str(datetime.now().year)
# role_key (not "employer") is used wherever a unique per-role identifier is
# needed -- two EMPLOYMENT_META entries share the "THE HOME DEPOT" employer
# name (an earlier stint before a ~2-year gap and a promotion), so the plain
# employer name can't double as a dict/JSON key without the two colliding.
ROLE_KEYS = [m["role_key"] for m in EMPLOYMENT_META]


def _safe_folder_name(name: str) -> str:
    name = (name or "Unknown").strip()
    name = re.sub(r'[<>:"/\\|?*]', "", name)
    return name[:80] or "Unknown"


def _out_dir_for(company: str, role_title: str) -> Path:
    return RESUME_ROOT / CURRENT_YEAR / _safe_folder_name(company) / _safe_folder_name(role_title)


def _display_name(raw_name: str) -> str:
    """'JANE DOE, PMP' -> 'Jane Doe'"""
    return " ".join(w.capitalize() for w in raw_name.split(",")[0].split())


def _resume_filename() -> str:
    """'JANE DOE, PMP' -> 'Jane Doe Resume 2026.pdf'"""
    return f"{_display_name(CONTACT['name'])} Resume {CURRENT_YEAR}.pdf"


def _ensure_languages_included(skills: list, master_skills: list) -> list:
    """Code-level backstop for the prompt's Languages hard-rule -- Gemini is
    told the Languages grouping is never optional, but style constraints
    aren't always followed perfectly (same rationale as NO_EM_DASH_RULE's
    _strip_em_dashes backstop in gemini_client.py), so append it here if it's
    missing rather than relying on the prompt alone."""
    if any(s.strip().lower().startswith("languages:") for s in skills):
        return skills
    languages_line = next((s for s in master_skills if s.strip().lower().startswith("languages:")), None)
    return skills + [languages_line] if languages_line else skills


def _read_draft_state() -> dict:
    """Reads the full current draft out of request.form -- shared by
    /generate-pdf (which renders it to PDF) and /recheck_fit (which
    assembles it into text for re-scoring). Single source of truth for
    "what does the current draft actually say right now", so the two can
    never drift out of sync with each other or with the textarea field
    names on edit.html."""
    state = {
        "contact": {
            "name": request.form.get("contact_name", CONTACT["name"]),
            "location": request.form.get("contact_location", CONTACT["location"]),
            "phone": request.form.get("contact_phone", CONTACT["phone"]),
            "email": request.form.get("contact_email", CONTACT["email"]),
            "linkedin": request.form.get("contact_linkedin", CONTACT["linkedin"]),
            "github": request.form.get("contact_github", CONTACT["github"]),
        },
        "summary": request.form.get("summary", "").strip(),
        "experience": [],
        "skills": [l.strip() for l in request.form.get("skills", "").split("\n") if l.strip()],
        "education": [l.strip() for l in request.form.get("education", "").split("\n") if l.strip()],
        "interests_title": request.form.get("interests_title", INTERESTS_SECTION_TITLE),
        "interests": [l.strip() for l in request.form.get("interests", "").split("\n") if l.strip()],
    }
    for i, meta in enumerate(EMPLOYMENT_META):
        state["experience"].append({
            "employer": request.form.get(f"employer_{i}", ""),
            "role_key": meta["role_key"],
            "title": request.form.get(f"title_{i}", ""),
            "dates": request.form.get(f"dates_{i}", ""),
            "bullets": [l.strip() for l in request.form.get(f"bullets_{i}", "").split("\n") if l.strip()],
        })
    return state


def _draft_state_to_text(state: dict) -> str:
    """Flattens a draft state dict (see _read_draft_state) into plain text
    shaped like an actual resume, for re-scoring with score_fit() the same
    way the master resume docx text is scored at /analyze time -- same
    scoring function and methodology, just pointed at a specific tailored
    draft's current text instead of the full master resume, so Re-check
    Fit's number is directly comparable to itself across edits."""
    parts = [state["contact"]["name"], state["summary"]]
    for job in state["experience"]:
        parts.append(f"{job['employer']} -- {job['title']} ({job['dates']})")
        parts.extend(job["bullets"])
    parts.append("SKILLS")
    parts.extend(state["skills"])
    parts.append("EDUCATION & CERTIFICATIONS")
    parts.extend(state["education"])
    parts.append(state["interests_title"])
    parts.extend(state["interests"])
    return "\n".join(p for p in parts if p)


def _norm(s: str) -> str:
    return re.sub(r"[^a-z0-9]", "", (s or "").lower())


# "Short Label: description" -- a checklist bullet already in house format is
# used exactly as the candidate left it; anything else goes through the
# Problem -> Action -> Result formatter.
LABELED_BULLET_RE = re.compile(r"^[A-Z][^:\n]{1,60}:\s+\S")

META_BY_ROLE = {m["role_key"]: m for m in EMPLOYMENT_META}


def _checklist_with_drafts(master_resume: str, job_fields: dict, master_skills: list) -> tuple:
    """Coverage map for the review checklist, plus drafted bullet options for
    every item the resume doesn't cover yet, so they're on the page the
    moment the candidate ticks "Yes". Never raises: the checklist is optional
    (the fit score still shows without it), and if only the drafting fails,
    the page fetches drafts on demand instead."""
    try:
        coverage = map_requirement_coverage(master_resume, job_fields, ROLE_KEYS)
    except Exception as e:
        return [], str(e)
    for c in coverage:
        c["options"] = []
    todo = [c for c in coverage if c.get("checkable") and not c.get("covered")]
    if todo:
        try:
            drafts = suggest_bullet_options(master_resume, job_fields, [
                {"text": c["text"], "role_key": c.get("likely_role") or ROLE_KEYS[0],
                 "employer": META_BY_ROLE[c.get("likely_role") or ROLE_KEYS[0]]["employer"],
                 "title": META_BY_ROLE[c.get("likely_role") or ROLE_KEYS[0]]["title"],
                 "key_terms": c.get("key_terms") or []}
                for c in todo
            ], master_skills)
            for c, options in zip(todo, drafts):
                c["options"] = options
        except Exception:
            pass
    return coverage, ""


def _typed_entries(form) -> list[dict]:
    """Everything the candidate typed on the review page, for /generate's error
    page. A failed Generate saves none of it (checklist answers and new facts
    are only saved once the draft comes back), and the browser's Back button
    can't be counted on to bring it back, since the review page is itself a
    POST result."""
    try:
        coverage = json.loads(form.get("carry_state", "{}")).get("coverage") or []
    except (ValueError, AttributeError):
        coverage = []
    entries = []
    for field, label in (("notes_gaps", "Note on the fit score and gaps"),
                         ("notes_brief", "Note on the team research"),
                         ("notes_fields", "Note on the job posting fields"),
                         ("user_instructions", "General instructions")):
        text = form.get(field, "").strip()
        if text:
            entries.append({"label": label, "text": text})
    for i, item in enumerate(coverage):
        if not form.get(f"cov_{i}_yes"):
            continue
        parts = [(name, form.get(f"cov_{i}_{field}", "").strip())
                 for field, name in (("draft", "Picked draft"), ("notes", "Your notes"),
                                     ("problem", "The problem"), ("action", "What I did"),
                                     ("result", "The result"))]
        text = "\n".join(f"{name}: {value}" for name, value in parts if value)
        if text:
            requirement = item.get("text", "") if isinstance(item, dict) else ""
            entries.append({"label": f"Checklist: {requirement}" if requirement else f"Checklist item {i + 1}",
                            "text": text})
    return entries


def _group_gaps_by_section(gaps: list) -> dict:
    """fit_score.gaps is now a list of {"text", "section"} objects (see
    score_fit's prompt) instead of bare strings -- group them by section so
    edit.html can show each gap next to the part of the resume it's about."""
    grouped = {}
    for g in gaps:
        key = (g.get("section") or "general").strip() if isinstance(g, dict) else "general"
        text = g.get("text", "") if isinstance(g, dict) else str(g)
        if text:
            grouped.setdefault(key, []).append(text)
    return grouped


@app.route("/", methods=["GET"])
def index():
    return render_template("index.html")


@app.route("/analyze", methods=["POST"])
def analyze():
    job_url = request.form.get("job_url", "").strip()
    pasted_text = request.form.get("job_text", "").strip()

    posting_text = ""

    if pasted_text:
        posting_text = pasted_text
    elif job_url:
        result = fetch_job_posting(job_url)
        if result.ok:
            posting_text = result.text
        else:
            return render_template(
                "index.html",
                fetch_failed=True,
                fetch_reason=result.reason,
                job_url=job_url,
            )
    else:
        return render_template("index.html", error="Paste a job URL or the job description text.")

    try:
        # 1. Structured extraction -- facts only
        job_fields = extract_job_posting(posting_text)

        # A fit score with nothing to check against is not a low-confidence
        # score, it's a fabricated one -- refuse rather than score. Happens when
        # a URL returns real-looking page chrome (e.g. a careers page's Terms of
        # Use) while the posting itself loads via JavaScript.
        if not (job_fields.get("minimum_requirements") or job_fields.get("preferred_qualifications")
                or job_fields.get("responsibilities")):
            return render_template(
                "index.html",
                fetch_failed=True,
                fetch_reason=(
                    "no job requirements were found in that text, so there's nothing to score "
                    "against -- the page probably loads the posting with JavaScript"
                ),
                job_url=job_url,
            )

        company = job_fields.get("company") or "Unknown Company"
        team = job_fields.get("team")
        role_title = job_fields.get("role_title") or "Unknown Role"

        brief = RESEARCH_NOT_INCLUDED
        master_resume = load_master_resume()
        master_skills = get_master_skills()

        # Steps 2-4 are independent network calls, so they run at the same
        # time instead of one after another:
        # 2. Team/company research (Gemini + Google Search grounding), shown on
        #    the review page only -- see web_research.py's docstring for why the
        #    scoring and drafting prompts get RESEARCH_NOT_INCLUDED instead.
        # 3. Fit score + honest gaps ONLY -- no resume drafting yet. The
        #    expensive drafting call only fires on "Generate Document".
        # 4. Responsibilities checklist with drafted bullet options.
        with ThreadPoolExecutor(max_workers=3) as pool:
            research_future = pool.submit(research_team, company, team)
            fit_future = pool.submit(score_fit, master_resume, job_fields, master_skills, ROLE_KEYS, brief)
            checklist_future = pool.submit(_checklist_with_drafts, master_resume, job_fields, master_skills)
            research = research_future.result()
            fit = fit_future.result()["fit_score"]
            coverage, coverage_error = checklist_future.result()

        carry_state = json.dumps({
            "job_fields": job_fields,
            "research_brief": brief,
            "posting_text": posting_text,
            "fit": fit,  # full score (not just gaps) -- edit.html uses overall_pct as the
                         # pre-edit baseline for Re-check Fit's delta
            "coverage": coverage,
        })

        role_labels = {m["role_key"]: f"{m['employer']} - {m['title']} ({m['dates']})"
                       for m in EMPLOYMENT_META}
        checklist = [dict(c, index=i) for i, c in enumerate(coverage) if c.get("checkable")]

        return render_template(
            "review.html",
            company=company,
            team=team,
            role_title=role_title,
            job_fields=job_fields,
            research=research,
            fit=fit,
            carry_state=carry_state,
            checklist=checklist,
            covered_count=sum(1 for c in checklist if c["covered"]),
            coverage_error=coverage_error,
            roles=EMPLOYMENT_META,
            role_labels=role_labels,
        )

    except Exception as e:
        return render_template(
            "index.html",
            error=f"Something broke mid-pipeline: {e}",
            error_detail=traceback.format_exc(),
        )


@app.route("/generate", methods=["POST"])
def generate():
    """Drafts summary/bullets/skills, then hands back the ENTIRE resume as
    editable fields. Nothing is written to disk at this stage."""
    try:
        carried = json.loads(request.form.get("carry_state", "{}"))
        job_fields = carried["job_fields"]
        brief = carried["research_brief"]
        initial_fit = carried.get("fit") or {}
        # score_fit()'s reply is carried here unchecked from /analyze, so a
        # wrong-shaped one only surfaces now -- see _draft_shape() in gemini_client.py.
        if isinstance(initial_fit, list) and len(initial_fit) == 1:
            initial_fit = initial_fit[0]
        if not isinstance(initial_fit, dict):
            initial_fit = {}
        gaps = initial_fit.get("gaps") or []
        company = job_fields.get("company") or "Unknown Company"
        role_title = job_fields.get("role_title") or "Unknown Role"

        # Notes can now be left inline under each section (gaps, research brief,
        # extracted fields) as well as the general catch-all at the bottom --
        # combine them into one instructions block with clear labels so the
        # model knows which part of the review each note is reacting to.
        instruction_parts = []
        notes_gaps = request.form.get("notes_gaps", "").strip()
        notes_brief = request.form.get("notes_brief", "").strip()
        notes_fields = request.form.get("notes_fields", "").strip()
        general_instructions = request.form.get("user_instructions", "").strip()
        if notes_gaps:
            instruction_parts.append(f"Regarding the fit score / honest gaps: {notes_gaps}")
        if notes_brief:
            instruction_parts.append(f"Regarding the team research brief: {notes_brief}")
        if notes_fields:
            instruction_parts.append(f"Regarding the extracted job posting fields: {notes_fields}")
        if general_instructions:
            instruction_parts.append(general_instructions)
        user_instructions = "\n".join(instruction_parts)

        # Responsibilities checklist: every item the candidate ticked on the
        # review page ("Yes, I've done this", or "Edit or clarify" on a covered
        # one) carries the draft they picked as closest (or none) plus loose
        # notes in their own words. compose_checklist_bullets() turns those into
        # finished bullets, the notes overriding the draft. Two shortcuts skip
        # it: a picked suggestion with no notes and nothing left to fill in is
        # used as is, and their unchanged current wording with no notes is the
        # existing bullet itself -- used, but never re-saved as a new fact.
        coverage = carried.get("coverage", [])
        pool_by_role = get_master_bullets_by_employer()
        ready, answers, replace_requests, already_known = [], [], {}, set()
        for i, item in enumerate(coverage):
            if not request.form.get(f"cov_{i}_yes"):
                continue
            role_key = request.form.get(f"cov_{i}_role", "")
            if role_key not in META_BY_ROLE:
                continue
            meta = META_BY_ROLE[role_key]
            requirement = item.get("text", "")
            draft = " ".join(request.form.get(f"cov_{i}_draft", "").split())
            notes = request.form.get(f"cov_{i}_notes", "").strip()
            if not (draft or notes):
                # A review page rendered before the drafts existed posts
                # problem / what I did / result fields instead.
                parts = [(label, request.form.get(f"cov_{i}_{field}", "").strip())
                         for label, field in (("The problem", "problem"), ("What I did", "action"),
                                              ("The result", "result"))]
                notes = " ".join(f"{label}: {text}." for label, text in parts if text)
                if not notes:
                    continue

            quote = item.get("evidence_quote") or ""
            draft_is_real = (bool(quote) and role_key == item.get("evidence_role")
                             and _norm(draft) == _norm(quote))
            labeled_original = None
            if draft_is_real and not notes:
                already_known.add(i)
                labeled_original = next((b for b in pool_by_role.get(role_key, [])
                                         if ": " in b and _norm(b.split(": ", 1)[1]) == _norm(quote)), None)
            if labeled_original:
                ready.append({"index": i, "role_key": role_key, "requirement": requirement,
                              "bullet": labeled_original})
            elif (draft and not notes and not draft_is_real
                  and not PLACEHOLDER_RE.search(draft) and LABELED_BULLET_RE.match(draft)):
                ready.append({"index": i, "role_key": role_key, "requirement": requirement, "bullet": draft})
            else:
                answers.append({"index": i, "requirement": requirement, "role_key": role_key,
                                "employer": meta["employer"], "title": meta["title"],
                                "draft": draft, "draft_is_real": draft_is_real, "notes": notes,
                                "key_terms": item.get("key_terms") or []})
            if request.form.get(f"cov_{i}_replace") and quote:
                replace_requests[i] = item

        composed, compose_failed = compose_checklist_bullets(answers, job_fields) if answers else ([], [])
        confirmed = ready + composed
        confirmed_by_role = {}
        for c in confirmed:
            confirmed_by_role.setdefault(c["role_key"], []).append(c["bullet"])

        # "Replace the old wording everywhere" on a clarified item: retire the
        # original (its docx line and any matching bullet in the pool) BEFORE
        # loading the master resume, so this draft doesn't see it either. Only
        # when the new wording actually differs -- retiring identical text
        # would also suppress the replacement.
        retired_saved = []
        if replace_requests:
            final_by_index = {c.get("index"): c["bullet"] for c in confirmed}
            retire = []
            for i, item in replace_requests.items():
                quote, orig_role = item["evidence_quote"], item.get("evidence_role")
                new = final_by_index.get(i, "")
                new_desc = new.split(": ", 1)[1] if ": " in new else new
                if not new or _norm(new_desc) == _norm(quote) or _norm(new) == _norm(quote):
                    continue
                matches = [b for b in pool_by_role.get(orig_role, [])
                           if _norm(b) == _norm(quote)
                           or (": " in b and _norm(b.split(": ", 1)[1]) == _norm(quote))]
                for text in [quote] + matches:
                    retire.append({"category": "retired_bullet", "employer": orig_role, "text": text})
            retired_saved = save_learned_facts(retire, company, role_title)

        master_resume = load_master_resume()  # already includes any previously-learned facts
        style_examples = load_style_references()
        master_skills = get_master_skills()
        master_bullets_fallback = get_master_bullets_by_employer()
        tailored = draft_resume_content(master_resume, style_examples, job_fields, brief, ROLE_KEYS,
                                        master_skills, user_instructions,
                                        coverage_map=coverage, confirmed_bullets=confirmed_by_role)

        # New facts the candidate asserted via instructions this round -- trusted
        # (the human supplied them, the model didn't invent them), so persist
        # them to the living-document store for every future application.
        new_facts = tailored.get("new_facts_to_save") or []
        learned_facts_saved = save_learned_facts(new_facts, company, role_title)

        # Checklist answers are candidate-supplied facts too: save them so the
        # next posting's checklist already counts them as covered.
        learned_facts_saved += save_learned_facts(
            [{"category": "bullet", "employer": c["role_key"], "text": c["bullet"]}
             for c in confirmed if c.get("index") not in already_known],
            company, role_title,
        ) + retired_saved

        # Code backstop for the prompt's "include confirmed bullets verbatim"
        # rule: a confirmed bullet the model dropped or reworded past
        # recognition goes back in at the top of its role.
        drafted_bullets = tailored.setdefault("experience_bullets", {})
        for role_key, wanted in confirmed_by_role.items():
            current = drafted_bullets.get(role_key) or []
            present = {_norm(b)[:60] for b in current}
            drafted_bullets[role_key] = [b for b in wanted if _norm(b)[:60] not in present] + current

        # Tell the candidate, on the edit page, about any checklist answer that
        # couldn't become a bullet without a number they never gave.
        if compose_failed:
            tailored["instruction_notes"] = " ".join(filter(None, [
                tailored.get("instruction_notes", ""),
                "Checklist answers I couldn't turn into a bullet without guessing a number, so add them "
                "here by hand or mention the number in your notes next time: " + "; ".join(compose_failed) + ".",
            ]))

        # Safety net for the completeness rule: pad any employer below the
        # 4-bullet floor using its real fallback bullets. Critically, the
        # floor for THIS padding step is capped at how many distinct real
        # facts the fallback list even has for that employer -- if Gemini
        # already wrote as many bullets as the fallback contains (just in its
        # own words), padding further would add a fact that's already covered
        # under different phrasing, not a genuinely new one (this is exactly
        # what happened with Goldman Sachs: fallback has 3 real facts, Gemini
        # wrote 3 bullets covering those same 3 facts, so a naive "always pad
        # to 4" step appended fallback fact #1 again as a near-verbatim
        # duplicate of Gemini's own bullet 1). Prefix-matching dedup isn't
        # reliable enough to catch a reworded duplicate, so instead: don't
        # pad past the fallback's own bullet count at all.
        MIN_BULLETS_PER_EMPLOYER = 4
        bullets = tailored.setdefault("experience_bullets", {})
        for role_key in ROLE_KEYS:
            current = bullets.get(role_key) or []
            fallback_bullets = master_bullets_fallback.get(role_key, [])
            target = min(MIN_BULLETS_PER_EMPLOYER, len(fallback_bullets)) if fallback_bullets else MIN_BULLETS_PER_EMPLOYER
            if len(current) < target:
                existing_starts = {b[:40] for b in current}
                for fallback_bullet in fallback_bullets:
                    if len(current) >= target:
                        break
                    if fallback_bullet[:40] not in existing_starts:
                        current.append(fallback_bullet)
                        existing_starts.add(fallback_bullet[:40])
            bullets[role_key] = current
        skills = tailored.get("skills_section") or master_skills[:3]
        skills = _ensure_languages_included(skills, master_skills)

        # The posting's key terms per responsibility/qualification, for the
        # edit page's live "posting language" checklist.
        posting_terms = [{"item": c["text"], "source": c.get("source", ""), "terms": c["key_terms"]}
                         for c in coverage if c.get("checkable") and c.get("key_terms")]

        experience = [
            {
                "employer": meta["employer"],
                "role_key": meta["role_key"],
                "title": meta["title"],
                "dates": meta["dates"],
                "bullets": bullets.get(meta["role_key"], []),
            }
            for meta in EMPLOYMENT_META
        ]

        # Education isn't part of Gemini's drafted output -- it's rendered
        # directly -- so a newly-learned certification fact needs folding in
        # here explicitly for THIS draft too, not just future ones.
        education = get_education_certifications()
        for f in learned_facts_saved:
            if f["category"] in ("certification", "education") and f["text"] not in education:
                education.append(f["text"])

        # The whole draft, screened as a recruiter would before anyone sees
        # it: repeats merged, bullets per job capped, two pages, the
        # posting's terms kept. See resume_screener.py.
        screened, screen_report = screen_resume(
            {"contact": CONTACT, "summary": tailored.get("tailored_summary", ""), "experience": experience,
             "skills": skills, "education": education, "interests_title": INTERESTS_SECTION_TITLE,
             "interests": INTERESTS},
            job_fields, posting_terms, EMPLOYMENT_META,
        )

        return render_template(
            "edit.html",
            company=company,
            team=job_fields.get("team"),
            role_title=role_title,
            contact=CONTACT,
            summary=screened["summary"],
            experience=screened["experience"],
            screen_report=screen_report,
            skills=skills,
            education=education,
            interests_title=INTERESTS_SECTION_TITLE,
            interests=INTERESTS,
            instruction_notes=tailored.get("instruction_notes", ""),
            learned_facts_saved=learned_facts_saved,
            gaps_by_section=_group_gaps_by_section(gaps),
            gaps_json=json.dumps(gaps),
            job_fields_json=json.dumps(job_fields),
            research_brief=brief,
            initial_fit=initial_fit,
            initial_fit_json=json.dumps(initial_fit),
            posting_terms_json=json.dumps(posting_terms),
        )

    except Exception as e:
        # Also to the service log: the error page was the only record, and it's
        # gone once the tab is closed.
        traceback.print_exc()
        return render_template(
            "index.html",
            error=f"Something broke while generating the document: {e}",
            error_detail=traceback.format_exc(),
            unsaved_entries=_typed_entries(request.form),
        )


@app.route("/generate-pdf", methods=["POST"])
def generate_pdf():
    """Builds the PDF from the CURRENT form contents (edited or not) and
    saves/overwrites it in Resume/<year>/<Company>/<Role>/. Re-clickable."""
    try:
        company = request.form.get("company", "Unknown Company")
        team = request.form.get("team", "") or None
        role_title = request.form.get("role_title", "Unknown Role")
        state = _read_draft_state()

        # Learn from direct manual edits, not just typed instructions: diff
        # what was ORIGINALLY drafted (carried in hidden orig_* fields) against
        # what's actually being submitted now. Anything the candidate typed
        # that wasn't in the original draft is trusted the same way an
        # explicit instruction is -- it's the human's own final text, not the
        # model inventing anything. Only ADDITIONS are captured; a removed
        # line isn't treated as "this fact is wrong, purge it forever" since
        # dropping something from one specific application is just as often
        # a relevance call for that posting, not a correction -- only new
        # lines get persisted, and only after final Generate PDF, not after
        # every keystroke. (A line removed via the Apply Edit prompt box
        # instead of by hand IS treated as "purge it" -- see edit_section()
        # above, which retires it immediately, since a typed removal
        # instruction is a much more deliberate signal than freehand
        # deletion in a textarea.)
        def _new_lines(orig_field: str, final_lines: list[str]) -> list[str]:
            orig_set = {l.strip() for l in request.form.get(orig_field, "").split("\n") if l.strip()}
            seen = set()
            out = []
            for line in final_lines:
                if line not in orig_set and line not in seen:
                    out.append(line)
                    seen.add(line)
            return out

        edit_facts = []
        for i, meta in enumerate(EMPLOYMENT_META):
            for text in _new_lines(f"orig_bullets_{i}", state["experience"][i]["bullets"]):
                edit_facts.append({"category": "bullet", "employer": meta["role_key"], "text": text})
        for text in _new_lines("orig_skills", state["skills"]):
            edit_facts.append({"category": "skill", "employer": None, "text": text})
        for text in _new_lines("orig_education", state["education"]):
            edit_facts.append({"category": "certification", "employer": None, "text": text})
        learned_facts_saved = save_learned_facts(edit_facts, company, role_title)

        gaps_json = request.form.get("gaps_json", "[]")
        gaps_by_section = _group_gaps_by_section(json.loads(gaps_json))

        out_dir = _out_dir_for(company, role_title)
        out_dir.mkdir(parents=True, exist_ok=True)
        resume_filename = _resume_filename()
        resume_path = out_dir / resume_filename
        build_resume_pdf(state, resume_path)
        pdf_warnings = final_check(state, EMPLOYMENT_META)

        return render_template(
            "edit.html",
            company=company,
            team=team,
            role_title=role_title,
            contact=state["contact"],
            summary=state["summary"],
            experience=state["experience"],
            skills=state["skills"],
            education=state["education"],
            interests_title=state["interests_title"],
            interests=state["interests"],
            resume_path=str(resume_path),
            resume_filename=resume_filename,
            out_dir=str(out_dir),
            just_saved=True,
            pdf_warnings=pdf_warnings,
            learned_facts_saved=learned_facts_saved,
            gaps_by_section=gaps_by_section,
            gaps_json=gaps_json,
            job_fields_json=request.form.get("job_fields_json", "{}"),
            research_brief=request.form.get("research_brief", ""),
            initial_fit_json=request.form.get("initial_fit_json", "{}"),
            initial_fit=json.loads(request.form.get("initial_fit_json", "{}")),
            posting_terms_json=request.form.get("posting_terms_json", "[]"),
        )

    except Exception as e:
        return render_template(
            "index.html",
            error=f"Something broke while generating the PDF: {e}",
            error_detail=traceback.format_exc(),
        )


@app.route("/recheck_fit", methods=["POST"])
def recheck_fit():
    """Backs the "Re-check Fit" button on edit.html: re-scores the CURRENT
    draft (as it stands in the editor right now, edits and all) against the
    same job posting score_fit() screened the master resume against at
    /analyze time. That original score is about whether the CANDIDATE
    broadly fits the role; this one is about whether THIS SPECIFIC TAILORED
    DRAFT does -- same scoring function and prompt, just pointed at
    _draft_state_to_text()'s flattened current-draft text instead of the
    full master resume, so a click after editing tells the candidate
    whether their edits actually moved the number, not just whether their
    career broadly fits. Read-only: doesn't touch learned_facts.json or
    anything on disk."""
    try:
        job_fields = json.loads(request.form.get("job_fields_json", "{}"))
        research_brief = request.form.get("research_brief", "")
        state = _read_draft_state()
        draft_text = _draft_state_to_text(state)
        master_skills = get_master_skills()
        result = score_fit(draft_text, job_fields, master_skills, ROLE_KEYS, research_brief)
        return {"fit": result["fit_score"]}
    except Exception as e:
        return {"error": str(e)}, 500


@app.route("/edit_section", methods=["POST"])
def edit_section():
    """Backs the per-section prompt box on edit.html: applies the
    candidate's natural-language instruction (remove a bullet, reword one,
    add something they describe, or any mix) to that section's current
    content, grounded against the master resume so an instruction can
    reference a real fact without retyping it.

    NEW content is handled the same deferred way as everywhere else in this
    app -- once the JS on the page replaces the matching bullets/skills/
    education/summary field with the returned content, the EXISTING
    diff-and-learn step already wired into /generate-pdf picks up any new
    lines and saves them, only once the candidate actually commits by
    clicking Generate PDF.

    REMOVED content is different and handled here, immediately, not
    deferred: an explicit "remove X" instruction is a far stronger signal of
    intent than an ambient textarea edit (which stays un-persisted, exactly
    as before -- see the _new_lines() comment in generate_pdf()), so every
    line apply_resume_edit() reports removed gets retired from the master
    pool (personal_data.py's static lists plus learned_facts.json combined)
    right away, independent of whether this particular draft ever gets
    saved. Retiring is purely additive -- a "retired_*" suppression entry in
    learned_facts.json, never a rewrite of personal_data.py or a deletion of
    an existing entry -- so it's always reversible by removing that one
    entry by hand."""
    try:
        section = request.form.get("section", "").strip()
        current_content = request.form.get("current_content", "")
        instruction = request.form.get("instruction", "").strip()
        job_fields = json.loads(request.form.get("job_fields_json", "{}"))
        if not instruction:
            return {"error": "Nothing to apply -- the box was empty."}, 400
        master_resume = load_master_resume()
        master_skills = get_master_skills()
        result = apply_resume_edit(section, current_content, instruction, job_fields,
                                    master_resume, master_skills)

        removed = result.get("removed_lines") or []
        retired_count = 0
        if removed:
            role_key = section if section in ROLE_KEYS else None
            retired_category = (
                "retired_bullet" if role_key else
                "retired_skill" if section == "skills" else
                "retired_certification" if section == "education" else
                None  # "summary" never reaches here -- see removed_lines: [] in gemini_client.py
            )
            if retired_category:
                retire_facts = [{"category": retired_category, "employer": role_key, "text": t}
                                 for t in removed]
                saved = save_learned_facts(
                    retire_facts,
                    request.form.get("company", ""),
                    request.form.get("role_title", ""),
                )
                retired_count = len(saved)

        return {"updated_content": result.get("updated_content", current_content),
                "note": result.get("note", ""),
                "retired_count": retired_count}
    except Exception as e:
        return {"error": str(e)}, 500


@app.route("/suggest_options", methods=["POST"])
def suggest_options():
    """Backs the review checklist's drafted bullets on demand: when the
    candidate ticks a covered item to clarify it, switches an item's role, or
    asks for more suggestions. source_bullet is their real current wording
    when clarifying (its numbers may be kept; any new number becomes a
    [placeholder]). Read-only: nothing is saved until Generate Document."""
    try:
        role_key = request.form.get("role_key", "")
        meta = META_BY_ROLE.get(role_key)
        requirement = request.form.get("requirement", "").strip()
        if not meta or not requirement:
            return {"error": "Missing the role or the posting item."}, 400
        job_fields = json.loads(request.form.get("job_fields_json", "{}"))
        avoid = [a for a in json.loads(request.form.get("avoid", "[]")) if isinstance(a, str)][:12]
        key_terms = [t for t in json.loads(request.form.get("key_terms", "[]")) if isinstance(t, str)][:12]
        options = suggest_bullet_options(
            load_master_resume(), job_fields,
            [{"text": requirement, "role_key": role_key, "employer": meta["employer"],
              "title": meta["title"], "key_terms": key_terms,
              "source_bullet": request.form.get("source_bullet", "").strip()}],
            get_master_skills(), avoid=avoid,
        )
        return {"options": options[0] if options else []}
    except Exception as e:
        return {"error": str(e)}, 500


@app.route("/recruiter_outreach", methods=["POST"])
def recruiter_outreach():
    """Backs the "Reach the recruiter" card edit.html shows after Generate
    PDF: who to contact (LinkedIn search links + Hunter's records, see
    recruiter_lookup.py for why names never come from the LLM) and a short
    note grounded in the draft that was just saved. Fetched by the page
    after it loads, so a slow or failed lookup never holds up the PDF.
    Each part fails on its own -- a Gemini error still returns the links
    and the Hunter result. Read-only apart from Hunter's response cache."""
    company = request.form.get("company", "")
    role_title = request.form.get("role_title", "")
    state = _read_draft_state()

    outreach, outreach_error = {}, ""
    try:
        outreach = draft_recruiter_outreach(
            company, role_title, json.loads(request.form.get("job_fields_json", "{}")),
            _draft_state_to_text(state), _display_name(state["contact"]["name"]),
        )
        # Signature lines come from the contact fields, not the model.
        signature = "\n".join(filter(None, [state["contact"]["phone"], state["contact"]["linkedin"]]))
        if signature and outreach.get("email_body"):
            outreach["email_body"] = outreach["email_body"].rstrip() + "\n" + signature
    except Exception as e:
        outreach_error = str(e)

    return {
        "outreach": outreach,
        "outreach_error": outreach_error,
        "links": linkedin_search_links(company, outreach.get("function_keyword", ""),
                                       outreach.get("hiring_manager_title", "")),
        "hunter": hunter_company_contacts(company),
    }


@app.route("/find_email", methods=["POST"])
def find_email():
    """Looks up one person's address with Hunter's Email Finder, for the name
    the candidate typed into the "Reach the recruiter" card."""
    first = request.form.get("first_name", "").strip()
    last = request.form.get("last_name", "").strip()
    if not (first and last):
        return {"error": "Type their first and last name first."}, 400
    return hunter_find_email(request.form.get("domain", "").strip(),
                             request.form.get("company", "").strip(), first, last)


@app.route("/download")
def download():
    path = request.args.get("path", "")
    p = Path(path)
    # Only allow downloading files that actually live under the resume root --
    # this is a local single-user tool, but no reason to accept an arbitrary path.
    if not p.exists() or RESUME_ROOT.resolve() not in p.resolve().parents:
        return "Not found or not permitted.", 404
    return send_file(str(p), as_attachment=True)


if __name__ == "__main__":
    port = int(os.environ.get("PORT", 5010))
    # debug=False for the persistent scheduled-task deployment: debug mode
    # spawns a parent/child process pair for auto-reload (confusing for
    # process management -- kill/restart cycles) and exposes the interactive
    # Werkzeug debugger, which allows arbitrary code execution from a
    # browser -- fine while actively developing, not appropriate for a
    # standing background service. Set FLASK_DEBUG=1 in .env to re-enable
    # auto-reload during active development.
    debug_mode = os.environ.get("FLASK_DEBUG", "0") == "1"
    app.run(host="0.0.0.0", port=port, debug=debug_mode)
