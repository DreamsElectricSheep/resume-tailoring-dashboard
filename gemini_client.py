"""
Thin Gemini REST wrapper. LLM usage in this tool is deliberately constrained
to two roles, never a third:
  1. Structured extraction (parse a job posting into fields)
  2. Drafting/synthesis GROUNDED in facts we hand it explicitly

It is never allowed to invent a fact that isn't present in the master resume
or the fetched job posting / research snippets -- the prompts below say so
explicitly, and the fit-score reasoning is asked to cite which resume bullet
supports each claim so a fabricated line is easy to catch on review.
"""

import json
import os
import re
import requests

GEMINI_API_KEY = os.environ.get("GEMINI_API_KEY", "")
MODEL_FAST = "gemini-3.5-flash-lite"  # migrated 2026-07-19 from gemini-3.1-flash-lite
MODEL_QUALITY = "gemini-3.6-flash"  # migrated 2026-07-19 from gemini-3.1-pro-preview
# per ai.google.dev/gemini-api/docs/latest-model

ENDPOINT = "https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent"

# Em dashes are a well-known LLM writing tell -- recruiters and ATS-adjacent
# screening tools flag them as a signal that a resume/cover-letter was
# AI-generated. Every prompt that produces prose the candidate might actually
# use (drafted resume content, the research brief, fit-score reasoning shown
# in the UI) gets this rule injected so the constraint can't drift out of
# sync between prompts.
NO_EM_DASH_RULE = (
    'STYLE RULE: never use an em dash (—) anywhere in your output, in any field. '
    "It's a well-known LLM writing tell and undermines the resume looking human-written. "
    "Use a comma, a colon, a semicolon, parentheses, or two sentences instead -- whatever "
    "reads most naturally for that specific spot, but never an em dash."
)


def _call(prompt: str, model: str, json_mode: bool = True, temperature: float = 0.3) -> str:
    if not GEMINI_API_KEY:
        raise RuntimeError("GEMINI_API_KEY not set. Copy .env.example to .env and fill it in.")
    url = ENDPOINT.format(model=model)
    # `temperature` param kept for callers but no longer sent -- deprecated
    # per the 2026-07-19 model migration guide, removed ahead of the upgrade.
    body = {
        "contents": [{"parts": [{"text": prompt}]}],
        "generationConfig": {},
    }
    if json_mode:
        body["generationConfig"]["responseMimeType"] = "application/json"
    r = requests.post(url, params={"key": GEMINI_API_KEY}, json=body, timeout=60)
    r.raise_for_status()
    data = r.json()
    try:
        return data["candidates"][0]["content"]["parts"][0]["text"]
    except (KeyError, IndexError) as e:
        raise RuntimeError(f"Unexpected Gemini response shape: {data}") from e


def _parse_json(text: str) -> dict:
    text = text.strip()
    text = re.sub(r"^```(json)?", "", text).strip()
    text = re.sub(r"```$", "", text).strip()
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        # LLM JSON output occasionally has a single trailing-comma slip --
        # cheap to repair before giving up and forcing a full regeneration.
        repaired = re.sub(r",(\s*[}\]])", r"\1", text)
        return json.loads(repaired)


def _strip_em_dashes(obj):
    """Code-level backstop for NO_EM_DASH_RULE -- the prompt asks the model
    not to use em dashes, but style constraints aren't always followed
    perfectly, so recursively normalize any that slip through rather than
    relying on the prompt alone. Works on strings, and recurses through
    lists/dicts so it can be applied directly to a parsed JSON response."""
    if isinstance(obj, str):
        return re.sub(r"\s*—\s*", ", ", obj)
    if isinstance(obj, list):
        return [_strip_em_dashes(v) for v in obj]
    if isinstance(obj, dict):
        return {k: _strip_em_dashes(v) for k, v in obj.items()}
    return obj


def _call_json(prompt: str, model: str, temperature: float = 0.3, max_attempts: int = 3) -> dict:
    """Calls the model and parses its JSON response, retrying on a parse
    failure rather than surfacing a raw traceback -- Gemini occasionally
    emits a single malformed character (often around an apostrophe in
    resume text, e.g. "FBI's") despite responseMimeType=application/json,
    and since generation is stochastic, a fresh attempt usually succeeds."""
    last_error = None
    last_text = ""
    for attempt in range(1, max_attempts + 1):
        last_text = _call(prompt, model, json_mode=True, temperature=temperature)
        try:
            return _parse_json(last_text)
        except json.JSONDecodeError as e:
            last_error = e
    snippet_start = max(0, last_error.pos - 200)
    snippet = last_text[snippet_start:last_error.pos + 200]
    raise RuntimeError(
        f"Gemini returned malformed JSON {max_attempts} times in a row "
        f"({last_error}). Text around the failure point:\n---\n{snippet}\n---"
    ) from last_error


def extract_job_posting(raw_text: str) -> dict:
    """Structured extraction only -- pulls fields out of text, invents nothing."""
    prompt = f"""Extract structured fields from this job posting. Return ONLY JSON, no prose.

If a field genuinely isn't present in the text, use null -- do not guess or invent.

Fields:
- company (string)
- team (string or null) -- the specific team/org within the company if mentioned
- role_title (string)
- seniority (string or null)
- location (string or null)
- key_required_skills (array of strings) -- concrete skills/tools/experience explicitly required
- mission_or_values_language (array of strings) -- verbatim short quotes from the posting that
  express the company's stated mission/values (useful for a cover-letter-style tailored summary)
- red_flags_or_dealbreakers (array of strings or empty array) -- anything in the posting that's a
  hard requirement the candidate may not meet (e.g. a specific clearance, a specific degree,
  years-of-experience floor) -- flag these plainly rather than glossing over them

JOB POSTING TEXT:
---
{raw_text[:12000]}
---
"""
    return _call_json(prompt, MODEL_FAST)


def research_team_brief(company: str, team: str, search_snippets: str) -> str:
    """Synthesizes web-search snippets into a short, honest research brief.
    Explicitly told not to invent details beyond what's in the snippets."""
    team_part = team or "the relevant team"
    prompt = f"""You are drafting a short research brief to help a job candidate understand the
CURRENT state of {team_part} at {company}, based only on the search snippets below.

{NO_EM_DASH_RULE}

Rules:
- Only state things actually supported by the snippets. If the snippets are thin or unrelated,
  say so plainly instead of padding with generic company boilerplate.
- Prioritize recent product launches, org changes, public statements, or incidents specific to
  this team over generic "About the company" facts.
- 4-6 bullet points, each one sentence, each citing what it's based on in brackets, e.g.
  "Launched X in June 2026 [company blog]."
- End with one line suggesting what a candidate could genuinely reference in a cover letter or
  interview based on this -- only if the material actually supports something specific.

SEARCH SNIPPETS:
---
{search_snippets[:8000]}
---
"""
    return _strip_em_dashes(_call(prompt, MODEL_QUALITY, json_mode=False, temperature=0.4))


def score_fit(master_resume: str, job_fields: dict, master_skills: list[str],
              employer_names: list[str], research_brief: str) -> dict:
    """Lightweight scoring-only call -- fit score + honest gaps, no resume
    drafting at all. This exists specifically so a posting can be screened
    before spending generation tokens on a full tailored draft: review the
    gaps, decide if it's worth pursuing, THEN draft (see draft_resume_content)."""
    skills_block = "\n".join(f"- {s}" for s in master_skills)
    prompt = f"""Score how well this candidate fits the target job posting below. Do NOT draft
any resume content, summary, or bullets -- only assess fit and gaps.

{NO_EM_DASH_RULE}

CANDIDATE'S MASTER RESUME (source of truth for facts):
---
{master_resume}
---

CANDIDATE'S FULL SKILL INVENTORY (for judging technical/tooling fit -- a real skill they have,
not necessarily one that would appear on a resume tailored for this specific posting):
---
{skills_block}
---

CANDIDATE'S EMPLOYERS: {', '.join(employer_names)}

TARGET JOB POSTING FIELDS:
---
{json.dumps(job_fields, indent=2)}
---

RESEARCH BRIEF ON THE TEAM/COMPANY:
---
{research_brief}
---

GAP-CHECKING METHOD -- do this systematically, not as a vibe-based holistic read: go through
key_required_skills and red_flags_or_dealbreakers ONE ITEM AT A TIME. For each individual item,
decide: does the master resume CLEARLY, EXPLICITLY support this, or not? A requirement being
"adjacent to" or "the kind of thing someone with this background probably has" does NOT count as
clearly met -- if the master resume doesn't state it, it's a gap, even if it seems like a minor or
obvious one, and even if the candidate is a strong overall fit otherwise. Do not silently drop an
item from this walk-through just because the overall fit is high. Every item that isn't clearly,
explicitly supported goes in "gaps" -- do not omit any of them for brevity.

Return ONLY JSON with this shape:
{{
  "fit_score": {{
    "overall_pct": <int 0-100>,
    "dimensions": [
      {{"name": "Mission/domain alignment", "score_pct": <int>, "reasoning": "1-2 sentences, cite what supports this"}},
      {{"name": "Investigative/OSINT skill match", "score_pct": <int>, "reasoning": "..."}},
      {{"name": "Technical/AI-tooling fit", "score_pct": <int>, "reasoning": "..."}},
      {{"name": "Seniority/requirements fit", "score_pct": <int>, "reasoning": "..."}}
    ],
    "gaps": ["one entry per key_required_skills/red_flags_or_dealbreakers item that isn't clearly, explicitly supported by the master resume -- empty array only if every single item is clearly met"]
  }}
}}
"""
    return _strip_em_dashes(_call_json(prompt, MODEL_QUALITY, temperature=0.0))


def draft_resume_content(master_resume: str, style_examples: list[str], job_fields: dict,
                          research_brief: str, employer_names: list[str],
                          master_skills: list[str], user_instructions: str = "") -> dict:
    """The drafting call -- only invoked after the user has reviewed fit_score/
    gaps from score_fit() and decided the posting is worth pursuing. Hard-
    constrained to never invent a new employer, metric, or skill ON ITS OWN
    INITIATIVE -- but a fact the CANDIDATE explicitly asserts via
    user_instructions is trusted immediately (that's the human supplying
    information, not the model inventing it) and gets both applied to this
    draft and returned in new_facts_to_save so resume_loader.py's living-
    document store (learned_facts.json) can persist it for every future
    application, without needing the actual master resume docx edited.

    employer_names actually contains role_keys (unique per employment period --
    two Home Depot stints years apart share the same employer display name, so
    a role_key like "THE HOME DEPOT (Compliance & Risk Associate)" disambiguates
    which one a bullet belongs to). Every one of them MUST get at least one
    bullet back -- this exists because an earlier version silently dropped an
    employer (Goldman Sachs) when the model judged it less relevant to a given
    posting. Every job stays on the resume; only emphasis changes.

    master_skills is the candidate's full skill inventory (compiled from every
    resume they've ever produced) -- it is a KNOWLEDGE BASE to select from, not
    a forced checklist. The model chooses which of these are actually relevant
    to this posting (an FBI/BAU-heavy skills list has no business appearing on
    an unrelated posting just because it exists in the inventory), the same way
    it already selects which achievements to foreground per employer. The one
    constraint mirrors the experience rule: every specific skill/tool named in
    the output must come from this list -- select and group for relevance,
    never invent something absent from it."""
    style_block = "\n\n---\n\n".join(style_examples[:2]) if style_examples else "(none available)"
    employer_list = "\n".join(f"- {e}" for e in employer_names)
    skills_block = "\n".join(f"- {s}" for s in master_skills)
    instructions_block = user_instructions.strip() or "(none provided -- use your own judgment on relevance/emphasis)"
    prompt = f"""You are tailoring a resume for a specific job application. You are given:
1. The candidate's MASTER RESUME (the only source of truth for facts -- employers, dates,
   achievements, metrics, skills)
2. One or two PAST TAILORED EXAMPLES (style/voice reference ONLY -- do not copy company-specific
   facts or phrasing from these into the new draft, they're for a different application)
3. The target JOB POSTING fields
4. A short RESEARCH BRIEF on the team/company
5. The candidate's own EXPLICIT INSTRUCTIONS for this specific draft

{NO_EM_DASH_RULE}

PRIORITY ORDER: the candidate's explicit instructions below override your own judgment about
relevance/emphasis/placement -- if they say to lead the summary with X, or put a specific bullet
under a specific employer, or drop a skill grouping, do exactly that.

TWO DIFFERENT KINDS OF "NEW" CONTENT -- treat them completely differently:
1. YOU inventing a fact on your own initiative (no instruction asked for it): NEVER DO THIS. If
   the posting wants a skill/achievement the candidate has no evidence for, leave it out. This
   includes elaborating or extrapolating from an instruction to cover MORE ground than it actually
   stated -- e.g. if told to add a bullet about processing legal-process returns, do not also
   generate a second, unrequested bullet about "using AI tools daily" just because the posting
   separately mentions AI fluency. Every entry in new_facts_to_save must trace to a SPECIFIC,
   literal statement in the instructions text below -- if you can't point to the exact phrase that
   asserted it, it doesn't go in new_facts_to_save, no matter how plausible or helpful it seems.
2. The CANDIDATE explicitly asserting a real fact about themselves via an instruction below (e.g.
   "add a bullet under Morgan Stanley about X", "I also have Y certification", "add Z to skills"):
   this is the human telling you information, not you inventing it -- TRUST IT. Apply it directly
   in this draft (in the right place -- experience_bullets/skills_section/tailored_summary), AND
   also return it in "new_facts_to_save" so it gets remembered for every future application
   instead of the candidate having to re-type it each time. Only fall back to "instruction_notes"
   for an instruction that's genuinely unclear or self-contradictory, not for one that simply
   introduces a new fact -- that case is now handled by new_facts_to_save, not by refusing.

CANDIDATE'S EXPLICIT INSTRUCTIONS FOR THIS DRAFT:
---
{instructions_block}
---

HARD RULE: every fact in your drafted resume (employer names, dates, skills, achievements,
metrics) must either already appear in the MASTER RESUME, or be explicitly asserted by the
candidate in their instructions above. You may reorder bullets, rewrite phrasing to emphasize
relevance, and select which achievements to foreground -- you may NOT invent a new metric, skill,
or achievement of your own that isn't in the master resume and wasn't explicitly stated in the
instructions, even if it would make the resume stronger.

HARD RULE ON COMPLETENESS: "experience_bullets" MUST include EVERY ONE of these employers as a
key, with AT LEAST FOUR bullets each, even if that job is only marginally relevant to this posting
-- a thin one- or two-bullet employer reads as an incomplete resume section, not as "appropriately
de-emphasized." Relevance controls EMPHASIS (which achievements get foregrounded, and whether a
highly-relevant job gets more than 4) and ORDER, never how complete a section looks. The ONE
exception: if an employer's real work history in the master resume genuinely doesn't contain 4
DISTINCT achievements (e.g. a short stint), use every real one available and STOP THERE rather than
hitting 4 by splitting one real achievement into two bullets, or restating the same underlying fact
in different words/label under a new theme -- that's still fabricating a distinct-sounding bullet
out of non-distinct substance, not meaningfully different from inventing one outright. A 3-bullet
section that's fully honest beats a 4-bullet section where two entries are the same fact twice:
{employer_list}

BULLET FORMAT: each bullet is a single string in the form "Short Label: description sentence(s)."
-- a short (2-5 word) bolded-style label naming the theme, a colon, then the rewritten
accomplishment. Example: "Threat Actor Identification: Led investigations into..." This matches
the candidate's established resume style -- always use it, don't return bare sentences.

BULLET NARRATIVE STRUCTURE: within the description, write a compact Problem -> Action -> Result
narrative rather than a flat action-only statement -- (1) the problem, gap, or situation that made
the work necessary, (2) the specific action the candidate took, (3) the tangible result or impact,
stated as a real number whenever the master resume (or an explicit candidate instruction) contains
one: a dollar figure, percentage, ranking, count, time saved, or similar. If an achievement in the
master resume already carries a number, that number MUST survive into the bullet's result clause --
never drop it during rewriting. If a real achievement genuinely has no attached figure, state the
qualitative result instead of fabricating a number -- the anti-fabrication rule above applies to
metrics exactly as it does to skills and employers. Don't force all three beats into every clause if
the underlying fact doesn't support it (e.g. a one-line achievement with no clear "problem" framing
in the source material shouldn't get an invented problem statement) -- but default to this structure
whenever the master resume's phrasing supports it. Keep each bullet to one, at most two, sentences.

SKILLS SELECTION: the candidate's full skill inventory is below. Select and group ONLY what's
relevant to THIS posting -- typically 2-4 labeled groupings, not all of them. An FBI-specific
methodology (e.g. BAU frameworks, TRAP-18) has no place on a posting that has nothing to do with
behavioral threat assessment, even though it's a real skill the candidate has. Every specific
skill/tool you name must come from this list -- you may recombine items into a new thematic
grouping and label (e.g. pull just the Python/SQL/Splunk items into "Data & Automation:" for a
technical role), but never invent a skill that isn't in the inventory:
{skills_block}

Return ONLY JSON with this shape:
{{
  "tailored_summary": "2-4 sentence professional summary tailored to this role",
  "experience_bullets": {{
    "<role_key exactly as given in the employer list above>": ["Label: bullet 1 rewritten/reordered for relevance", "..."]
  }},
  "skills_section": [
    "Label: comma-separated skills selected from the inventory above, relevant to this posting only"
  ],
  "new_facts_to_save": [
    {{
      "category": "bullet | skill | certification | summary_fact",
      "employer": "<exact role_key from the list above (e.g. 'THE HOME DEPOT (Compliance & Risk Associate)' if that's the specific stint the fact belongs to), ONLY if category is bullet, else null>",
      "text": "the new fact, phrased ready to reuse verbatim in a future resume -- match established style: 'Label: description.' for a bullet, 'Label: comma, separated, items' for a skill grouping, 'Name, Issuer, Month Year' for a certification, or a plain factual sentence for summary_fact"
    }}
  ],
  "instruction_notes": "empty string unless an instruction was genuinely unclear or self-contradictory and you couldn't act on it at all -- do NOT use this for new facts, those go in new_facts_to_save instead"
}}

MASTER RESUME:
---
{master_resume}
---

PAST TAILORED EXAMPLES (style/voice reference only):
---
{style_block}
---

TARGET JOB POSTING FIELDS:
---
{json.dumps(job_fields, indent=2)}
---

RESEARCH BRIEF:
---
{research_brief}
---
"""
    return _strip_em_dashes(_call_json(prompt, MODEL_QUALITY, temperature=0.4))
