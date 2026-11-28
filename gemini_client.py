"""
Thin Gemini REST wrapper. LLM usage in this tool is deliberately constrained
to two roles, never a third:
  1. Structured extraction (parse a job posting into fields)
  2. Drafting/synthesis GROUNDED in facts we hand it explicitly

It is never allowed to invent a fact that isn't present in the master resume
or the fetched job posting -- the prompts below say so explicitly, and the
fit-score reasoning is asked to cite which resume bullet supports each claim
so a fabricated line is easy to catch on review. Web research is separate:
see web_research.py, which verifies its results against search metadata.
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

# Shared with format_new_fact() below, which does the same kind of audience-
# aware rewording for a single candidate-supplied fact -- factored out so the
# rule can't drift out of sync between the two prompts that need it.
JARGON_TRANSLATION_RULE = (
    "JARGON TRANSLATION: if a term only makes sense to someone from a specific specialized world "
    "(e.g. a statute or order type, an internal system name, or an "
    'agency-specific acronym like "TRAP-18", "BAU", "NVE", "CSAM", "BOLO") and the target posting '
    "is OUTSIDE that world, generalize it to plain language a reader in the target industry would "
    'recognize (e.g. "a structured violence-risk assessment framework" instead of "TRAP-18"). '
    # The example used to be a legal-process-returns phrasing; an example inside
    # the instructions reads to the model as expected content, and that exact
    # phrase kept surfacing on postings that never mentioned legal process.
    "Do the opposite when the posting IS in that same world -- the specific term is a "
    "credibility signal there, keep it. This is a rewording judgment call, not a new fact -- the "
    "action described must still be the same real thing. When in doubt, spell it out in plain "
    "language rather than leaving a bare acronym."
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
    # The key goes in a header, not the URL: an HTTP error's text includes the
    # URL, and app.py shows that text and the traceback on the error page.
    r = requests.post(url, headers={"x-goog-api-key": GEMINI_API_KEY}, json=body, timeout=60)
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
    """Structured extraction only -- pulls fields out of text, invents nothing.

    minimum_requirements and preferred_qualifications are kept as SEPARATE
    fields (not one blended "key_required_skills" list) because postings
    themselves almost always draw this line explicitly, and score_fit()
    needs to weight them very differently: not clearing a stated minimum bar
    is a real problem no matter how strong the rest of the resume looks, a
    missed preferred item is a much smaller deduction. Blending them into one
    flat list (the original design) meant a strong showing on a handful of
    preferred-ish items could visually crowd out a hard miss on an actual
    minimum requirement, especially once forced through score_fit()'s fixed,
    generic dimension categories -- verified this concretely on a real
    posting (Stripe's Abuse Investigator) that listed "expert Python/SQL,
    log analysis, network security, digital forensics, a CS degree" as
    MINIMUM requirements: none of those map onto "Investigative/OSINT skill
    match" or "Technical/AI-tooling fit," so they got smoothed over into a
    generically-positive score instead of surfacing as the real gaps they
    are."""
    prompt = f"""Extract structured fields from this job posting. Return ONLY JSON, no prose.

If a field genuinely isn't present in the text, use null -- do not guess or invent.

Fields:
- company (string)
- team (string or null) -- the specific team/org within the company if mentioned
- role_title (string)
- seniority (string or null)
- location (string or null)
- minimum_requirements (array of strings) -- the posting's stated MUST-HAVE bar to even be
  considered: items literally labeled "required"/"minimum qualifications", or phrased as a floor
  (a specific degree, a specific years-of-experience number, a named skill stated as required).
  Extract close to verbatim, one distinct requirement per entry -- don't merge several requirements
  into one entry, and don't soften or generalize the wording (e.g. keep "log analysis, network
  security, and digital forensics" as those specific terms, not "technical security skills").
- preferred_qualifications (array of strings) -- items the posting itself frames as preferred, a
  plus, or nice-to-have, NOT part of the hard bar above. Same extraction rules: verbatim, one per
  entry, don't generalize specific tool/skill names.
- responsibilities (array of strings) -- what the person will actually DO in the job: every item
  under a heading like "Responsibilities", "What you'll do", "In this role you will", or "Key
  duties". Extract verbatim, one duty per entry, never merged or generalized. If the posting has no
  such list, extract the concrete duty statements from its description prose instead. These are
  separate from the qualifications above -- a responsibility is work performed in the role, a
  qualification is something the candidate must already have.
- mission_or_values_language (array of strings) -- verbatim short quotes from the posting that
  express the company's stated mission/values (useful for a cover-letter-style tailored summary)
- red_flags_or_dealbreakers (array of strings or empty array) -- binary/administrative blockers
  UNRELATED to skill or experience level that no amount of relevant experience can satisfy: a
  specific security clearance, a citizenship/work-authorization requirement, a hard location or
  relocation constraint. Do NOT put a degree requirement or years-of-experience floor here -- those
  belong in minimum_requirements, since "or equivalent experience" often applies to them and they
  need the same clearly-met/not-met scoring treatment as every other minimum requirement, not a
  separate binary bucket.

NEVER DROP AN ITEM FOR LACK OF CLEAR LABELING: many postings don't cleanly separate required from
preferred at all -- everything sits under one soft heading like "you might thrive in this role if
you have," "what you'll bring," or "we're looking for someone who." When a posting is written this
way, every concrete, checkable item listed there is still a real thing to extract -- it does NOT
become optional to capture just because the posting's own phrasing is soft. Default items with no
clear required/preferred signal to preferred_qualifications (the safer bucket, since score_fit()
weights it lighter rather than ignoring it) -- only promote an item to minimum_requirements when it
has an unambiguous hard floor (a specific number like "5+ years," a specific required degree or
credential, or explicit "required"/"must have" language). The failure mode to avoid is silently
extracting only the one or two items that happen to have an obvious numeric floor and dropping
everything else in that same list -- if a posting names five things you might thrive with, all five
belong somewhere in minimum_requirements or preferred_qualifications, not just the easiest one to
classify.

JOB POSTING TEXT:
---
{raw_text[:12000]}
---
"""
    return _call_json(prompt, MODEL_FAST)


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
minimum_requirements, preferred_qualifications, and red_flags_or_dealbreakers ONE ITEM AT A TIME.
For each individual item, decide: does the master resume CLEARLY, EXPLICITLY support this, or not?
A requirement being "adjacent to" or "the kind of thing someone with this background probably has"
does NOT count as clearly met -- if the master resume doesn't state it, it's a gap, even if it seems
like a minor or obvious one, and even if the candidate is a strong overall fit otherwise. Do not
silently drop an item from this walk-through just because the overall fit is high. Every item that
isn't clearly, explicitly supported goes in "gaps" -- do not omit any of them for brevity.

RESOLVING AMBIGUITY -- don't round in the candidate's favor: three specific traps to watch for.
(1) A requirement with a HIGH-BAR qualifier ("expert," "advanced," "extensive") is not satisfied by
evidence of merely ordinary or applied use -- if the master resume shows someone used a tool as part
of their job but doesn't show depth proportional to the claimed level, that's NOT CLEARLY MET, it's
a gap (optionally note the lower, actually-supported level in the reasoning). (2) An "or equivalent
experience" clause attached to a degree/credential requirement is not satisfied just because the
candidate is accomplished elsewhere -- it requires the master resume to show something that
plausibly, specifically substitutes for the named credential (e.g. real professional engineering
work, formal technical training in that exact area). A personal project is weaker evidence for this
than professional work experience -- note that distinction in your reasoning rather than treating
them as equal. (3) If a skill-inventory entry explicitly self-describes its own depth as
coursework-level or incidental rather than hands-on (the candidate being honest about this in their
own data, not you inferring it), take that self-assessment at face value: it's real, but it does NOT
clearly meet a requirement asking for "existing experience" or hands-on operational skill in that
area -- score and gap it accordingly rather than crediting it as equivalent to a skill demonstrated
through an actual work-history bullet. If it's a genuine close call either way, treat it as NOT
CLEARLY MET, same as any other ambiguous item -- this section's opening rule (adjacent does not
count as met) applies here too, not just to items with zero related evidence at all.

DIMENSIONS -- derive them, don't reuse a fixed template: name 3-5 dimensions yourself based on what
THIS SPECIFIC posting's minimum_requirements actually group into. Group closely-related
requirements under one short label; give a requirement its own dimension rather than folding it
into an unrelated one just to hit a target count. This matters because a fixed generic rubric
(e.g. always scoring "Technical fit" as one bucket) lets a real gap hide behind unrelated strength
-- a posting requiring "log analysis, network security, digital forensics" and separately
"Python/SQL" should get TWO dimensions, not one blended "Technical fit" where strong Python
experience visually offsets zero digital-forensics experience. Every minimum_requirement must be
addressed by at least one dimension's reasoning.

OVERALL SCORE DISCIPLINE -- minimum_requirements are the posting's stated bar to even be
considered, not inputs to average against everything else that looks good. For each one, classify
it clearly-met, partially-met, or not-met using the same strict standard as the gap-checking method
above (adjacent experience is not "met," even for a strong candidate). Then:
- If the candidate does not clearly meet more than half of the stated minimum_requirements,
  overall_pct MUST land below 50 -- missing most of the posting's own stated floor is not a strong
  fit, regardless of how impressive the requirements they DO meet look in isolation, and regardless
  of mission alignment or narrative fit.
- Only score above 70 if the candidate clearly meets nearly all minimum_requirements.
- preferred_qualifications gaps cost meaningfully less than minimum_requirements gaps of the same
  count -- missing several preferred items might cost 10-20 points total, not 40+.
Strength on preferred_qualifications, mission/domain alignment, or general seniority/narrative fit
must never be used to compensate for a genuine minimum_requirements shortfall in the overall_pct
math -- the posting's own stated floor is a floor, not one factor among several.

Return ONLY JSON with this shape:
{{
  "fit_score": {{
    "overall_pct": <int 0-100>,
    "dimensions": [
      {{"name": "<derived from this posting's minimum_requirements, see DIMENSIONS above>", "score_pct": <int>, "reasoning": "1-2 sentences, cite what supports this or what's missing"}}
    ],
    "gaps": [
      {{
        "text": "one entry per minimum_requirements/preferred_qualifications/red_flags_or_dealbreakers item that isn't clearly, explicitly met -- prefix each with 'Minimum requirement:', 'Preferred qualification:', or 'Dealbreaker:' matching which list it came from, so severity is visible at a glance. Empty array only if every single item across all three lists is clearly met.",
        "section": "which resume section this gap would most naturally be addressed in if the candidate had evidence for it -- one of: 'summary', 'skills', 'education', exactly one of these employer names verbatim ({', '.join(employer_names)}), or 'general' if it doesn't map cleanly to any single section"
      }}
    ]
  }}
}}
"""
    return _strip_em_dashes(_call_json(prompt, MODEL_QUALITY, temperature=0.0))


def draft_resume_content(master_resume: str, style_examples: list[str], job_fields: dict,
                          research_brief: str, employer_names: list[str],
                          master_skills: list[str], user_instructions: str = "",
                          coverage_map: list | None = None,
                          confirmed_bullets: dict | None = None) -> dict:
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

    # Which existing master-resume fact covers which posting item, from
    # map_requirement_coverage() at /analyze time. Steers bullet SELECTION
    # toward what the posting asks for -- without it, the model picked
    # generically impressive bullets (e.g. legal-process returns on an
    # open-source-research role) over ones that matched the job.
    covered = [c for c in (coverage_map or []) if c.get("covered") and c.get("evidence_role")]
    coverage_block = "\n".join(
        f"- [{c.get('source', 'item')}] {c['text']}\n    evidence under {c['evidence_role']}: {c.get('evidence', '')}"
        for c in covered
    ) or "(no coverage map available -- judge relevance from the posting fields directly)"

    confirmed = {k: v for k, v in (confirmed_bullets or {}).items() if v}
    confirmed_block = "\n".join(
        f"- {role}:\n" + "\n".join(f"    * {b}" for b in bullets)
        for role, bullets in confirmed.items()
    ) or "(none this round)"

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

BULLET SELECTION -- COVER THE POSTING: the TARGET JOB POSTING FIELDS below list the job's
responsibilities and qualifications. Choose bullets so that EVERY responsibility and qualification
the master resume gives real evidence for is addressed by at least one bullet somewhere on the
resume, preferring the candidate's current role (the FIRST employer in the list above) whenever the
evidence exists there. When an employer has more real achievements than you need, pick the ones
that map to a specific responsibility or qualification in this posting. An achievement that maps to
nothing in the posting must be left out in favor of one that does, however impressive it sounds in
general. The 4-bullet floor is about COUNT, never about including any particular achievement. The
current role may use up to 6 bullets when needed to cover the posting; every other employer stays
at 4 (or fewer, per the exception above). An earlier review pass already matched posting items to
evidence in the master resume -- use it as your selection guide:
{coverage_block}

CANDIDATE-CONFIRMED BULLETS: the candidate just confirmed the experiences below, in their own
words, specifically for this posting. Each bullet below MUST appear VERBATIM under the employer it
is listed under -- do not reword, merge, or drop it. Each counts toward that employer's bullets,
and you must not write a second bullet restating the same work:
{confirmed_block}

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

{JARGON_TRANSLATION_RULE} This applies to BOTH bullet rewriting and skills selection below --
naming a specific term "for relevance" includes the specific terms themselves, not just which
bullets or skills you pick or how you order them (e.g. "structured behavioral threat-assessment
frameworks" instead of "TRAP-18/BAU Frameworks" when the posting is outside that world).

SKILLS SELECTION: the candidate's full skill inventory is below. Select and group what's relevant
to THIS posting -- typically 2-4 labeled groupings, not all of them -- with ONE hard exception: the
"Languages:" grouping (e.g. "Languages: Fluent in Russian, conversational Spanish") is NEVER
optional and must appear, verbatim, in every draft regardless of relevance to the posting. Every
specific skill/tool you name must come from this list -- you may recombine items into a new
thematic grouping and label (e.g. pull just the Python/SQL/Splunk items into "Data & Automation:"
for a technical role), but never invent a skill that isn't in the inventory.

SPECIFIC CONTAMINATION RISK -- watch for this exact failure: the TARGET JOB POSTING FIELDS below
(particularly preferred_qualifications and minimum_requirements) will often name specific tools the
posting wants (e.g. "Databricks," "PySpark," "Pandas," "Sci-kit Learn") that are NOT in the
candidate's inventory. A tool being desirable to the posting is not evidence the candidate has it --
do not let a tool name appearing in the posting text cause you to also output it as something the
candidate possesses, even by association with a real, adjacent skill they do have (e.g. the
candidate having "Python" does not make "Pandas" or "PySpark" true just because the posting lists
them near "Python"). The posting tells you what to look for and emphasize; only the inventory below
tells you what's actually true. If you're about to write a tool name, verify it verbatim in the
inventory below first -- if it's not there, it doesn't go in the draft, no matter how well it would
fit the posting.

Apply the JARGON
TRANSLATION rule above here too: an FBI-specific acronym like "TRAP-18" or "BAU Frameworks" inside a
grouping like "Behavioral Threat Assessment (TRAP-18, BAU Frameworks, Pathway-to-Violence Analysis)"
has no place, unexpanded, on a posting outside law-enforcement/national-security/behavioral-threat-
assessment work -- either drop the acronyms and keep the plain-language label, or expand them into
plain phrases, even though the parenthetical appears that way in the inventory below.

An inventory entry that explicitly self-describes its depth as coursework-level or incidental
rather than hands-on (the candidate being upfront about this in their own data) should ONLY be
pulled into a draft when THIS posting specifically calls for that exact area -- it's not a
default-include the way a fully-demonstrated skill is. When you do include it, phrase it at the
depth actually supported (e.g. "coursework foundation in X" or "familiarity with X concepts")
rather than implying hands-on operational skill -- never present it with the same confidence as a
skill backed by an actual work-history bullet elsewhere in the master resume:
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


def _norm_text(text: str) -> str:
    """Lowercase alphanumerics only -- for "is this the same text" checks that
    shouldn't trip over punctuation, quotes, or whitespace differences."""
    return re.sub(r"[^a-z0-9]", "", (text or "").lower())


def map_requirement_coverage(master_resume: str, job_fields: dict,
                             employer_names: list[str]) -> list[dict]:
    """Backs the review page's responsibilities checklist: for every
    responsibility and qualification in the posting, says whether the master
    resume already shows the candidate DOING it (and where), so the
    candidate is only asked about what's genuinely missing.

    The posting text in each returned item comes from job_fields in code,
    never from the model, so the checklist always shows the posting's own
    wording. Errs toward "not covered": a false "not covered" just costs the
    candidate one checkbox, a false "covered" silently hides a real gap."""
    items = []
    for source, key in (("responsibility", "responsibilities"),
                        ("minimum", "minimum_requirements"),
                        ("preferred", "preferred_qualifications")):
        for text in job_fields.get(key) or []:
            if isinstance(text, str) and text.strip():
                items.append({"source": source, "text": text.strip()})
    if not items:
        return []

    numbered = "\n".join(f"{i}. [{it['source']}] {it['text']}" for i, it in enumerate(items))
    employer_list = "\n".join(f"- {e}" for e in employer_names)
    prompt = f"""You are checking a candidate's MASTER RESUME against each item in a job posting, so
the candidate can be asked about anything the resume doesn't already show. Return ONLY JSON.

{NO_EM_DASH_RULE}

For EACH numbered posting item below, decide:
- checkable: false ONLY when the item is purely a credential or logistics requirement that nobody
  "does" (a degree, a certification, a work authorization, a location, a language). Anything that
  describes work, a skill, or a kind of experience is checkable: true, including items phrased as
  "N years of experience doing X".
- covered: true ONLY when a SPECIFIC achievement or duty in the master resume shows the candidate
  actually doing what the item describes. Similar-sounding or adjacent work is NOT coverage (e.g.
  reviewing internal intelligence leads does not cover "use publicly available sources to research
  risk" unless the resume says the work used open sources). A skills-list entry or a certification
  alone is not coverage: the resume must show the work being done. When in doubt, covered: false.
  The candidate will simply be asked, which costs nothing, while a false "covered" hides a gap.
- evidence_role: when covered, the exact employer key from the list below that the evidence sits
  under. If several roles show it, pick the most recent (earliest in the list). null when not covered.
- evidence: when covered, a short paraphrase (under 25 words) of the specific master-resume fact
  that covers it. Empty string when not covered.
- evidence_quote: when covered, the single master-resume line that best shows it, copied
  CHARACTER FOR CHARACTER (for an ADDITIONALLY CONFIRMED FACTS entry, copy only the text after the
  "(bullet, EMPLOYER)" prefix). Do not shorten, fix, or reword it. Empty string when not covered.
- likely_role: when NOT covered, the employer key whose work in the master resume is most closely
  related to this item, i.e. where the candidate would most plausibly have done it. null if nothing
  in the resume is related. null when covered.
- question: a plain-language yes/no question asking whether the candidate has ever done this,
  in second person, specific to the item, no jargon. Example: "Have you used publicly available
  sources (news, social media, public records) to research physical security threats?"
- result_hint: a short example of the kind of measurable result that would show impact for THIS
  item (e.g. "assessments per month, faster turnaround, incidents avoided"). A hint for the
  candidate, never a claim about them.

EMPLOYER KEYS (most recent first):
{employer_list}

POSTING ITEMS:
{numbered}

Return JSON shaped exactly like:
{{"items": [{{"index": 0, "checkable": true, "covered": false, "evidence_role": null, "evidence": "", "evidence_quote": "", "likely_role": "...", "question": "...", "result_hint": "..."}}]}}
One entry per posting item, using the same index numbers as above.

MASTER RESUME:
---
{master_resume}
---
"""
    result = _call_json(prompt, MODEL_QUALITY, temperature=0.0)
    by_index = {}
    for r in result.get("items", []) if isinstance(result, dict) else []:
        if isinstance(r, dict) and isinstance(r.get("index"), int):
            by_index[r["index"]] = r

    # A quote only counts if it really is master-resume text: it's offered to
    # the candidate as "your current wording", numbers and all.
    resume_norm = _norm_text(master_resume)

    out = []
    for i, it in enumerate(items):
        r = by_index.get(i, {})
        role = r.get("evidence_role")
        covered = bool(r.get("covered")) and role in employer_names
        quote = (r.get("evidence_quote") or "").strip() if covered else ""
        if quote and _norm_text(quote) not in resume_norm:
            quote = ""
        likely = r.get("likely_role")
        out.append({
            "source": it["source"],
            "text": it["text"],
            "checkable": r.get("checkable", True) is not False,
            "covered": covered,
            "evidence_role": role if covered else None,
            "evidence": (r.get("evidence") or "").strip() if covered else "",
            "evidence_quote": quote,
            "likely_role": likely if (not covered and likely in employer_names) else None,
            "question": (r.get("question") or "").strip() or f"Have you done this? {it['text']}",
            # The template prefixes "e.g." itself.
            "result_hint": re.sub(r"^\s*(e\.g\.|for example)[:,]?\s*", "",
                                  (r.get("result_hint") or "").strip(), flags=re.I),
        })
    return _strip_em_dashes(out)


_ANSWER_NUMBER_RE = re.compile(r"\d[\d,.]*\d|\d")


def _numbers_in(text: str) -> set[str]:
    return {n.replace(",", "").rstrip(".") for n in _ANSWER_NUMBER_RE.findall(text or "")}


PLACEHOLDER_RE = re.compile(r"\[[^\]]*\]")


def _force_placeholders(text: str, allowed: set[str]) -> str:
    """Code backstop for the drafts' "never write a number" rule: every number
    outside an existing [placeholder] that isn't in `allowed` (numbers from
    the candidate's own real bullet) becomes "[#]". The review page refuses
    to include a bullet that still has a placeholder, so every number that
    reaches the resume was typed or kept by the candidate."""
    def _sub(segment: str) -> str:
        return _ANSWER_NUMBER_RE.sub(
            lambda m: m.group(0) if m.group(0).replace(",", "").rstrip(".") in allowed else "[#]",
            segment)
    out, last = [], 0
    for m in PLACEHOLDER_RE.finditer(text):
        out.append(_sub(text[last:m.start()]))
        out.append(m.group(0))
        last = m.end()
    out.append(_sub(text[last:]))
    return "".join(out)


def suggest_bullet_options(master_resume: str, job_fields: dict, items: list[dict],
                           master_skills: list[str], avoid: list[str] | None = None) -> list[list[str]]:
    """Drafts 3 example bullets per checklist item for the candidate to pick
    from and edit, instead of writing problem / action / result from scratch.
    Each item dict has text (the posting item), role_key, employer, title, and
    optionally source_bullet: the candidate's real current wording when they
    are clarifying an item the resume already covers.

    These are suggestions, not facts. Nothing reaches the resume until the
    candidate picks one, edits it, and fills every [placeholder] -- so the
    drafts carry no numbers at all, except numbers already in source_bullet
    (real figures the candidate's own bullet states), enforced in code."""
    if not items:
        return []
    skills_block = "\n".join(f"- {s}" for s in master_skills)
    avoid_block = ""
    if avoid:
        avoid_block = ("\nThe candidate has already seen these drafts. Write NEW angles, not rewordings:\n"
                       + "\n".join(f"- {a}" for a in avoid))
    blocks = []
    for i, it in enumerate(items):
        line = f"{i}. [{it['employer']} - {it['title']}] {it['text']}"
        if it.get("source_bullet"):
            line += f"\n   CANDIDATE'S CURRENT REAL BULLET FOR THIS: {it['source_bullet']}"
        blocks.append(line)

    prompt = f"""You are drafting example resume bullets for a candidate to choose from and then edit.
For each posting item below, draft 3 DIFFERENT example bullets describing how this candidate would
plausibly have done that work in the named role, so they can pick the closest one and correct it.
Return ONLY JSON.

{NO_EM_DASH_RULE}

{JARGON_TRANSLATION_RULE}

These are drafts the candidate will verify and correct, so:
- Ground each draft in what the master resume shows about that role: the same kind of work,
  mission, partners, and scale. Never invent a new job function, employer, award, or title.
- NUMBERS: never write a number, percentage, dollar amount, count, or timeframe of your own. Put a
  placeholder in square brackets wherever one belongs, e.g. "[#] threats", "by [X]%", "within [#]
  hours". Every draft must end with a measurable result built around such a placeholder.
- When an item includes the CANDIDATE'S CURRENT REAL BULLET, the candidate is clarifying an
  existing fact: rewrite THAT bullet to address the posting item more directly. Keep its real facts
  and numbers exactly; any new number you would add still goes in a [placeholder].
- TOOLS: name a specific tool or platform only if it appears in the skills inventory below;
  otherwise describe it generically (e.g. "public social media and news sources").
- The 3 drafts must be genuinely different angles on the item (e.g. an ongoing routine, a specific
  investigation, a product or briefing for leadership), not rewordings of one idea.
- FORMAT: "Short Label: description." A 2-5 word label, then one or two sentences under 45 words,
  Problem -> Action -> Result, past tense, no first person.{avoid_block}

ITEMS:
{chr(10).join(blocks)}

Return JSON shaped exactly like:
{{"items": [{{"index": 0, "options": ["Label: ...", "Label: ...", "Label: ..."]}}]}}
One entry per item, using the same index numbers.

SKILLS INVENTORY:
{skills_block}

MASTER RESUME:
---
{master_resume}
---

POSTING: {job_fields.get('role_title')} at {job_fields.get('company')}
"""
    result = _strip_em_dashes(_call_json(prompt, MODEL_QUALITY, temperature=0.7))
    by_index = {}
    for r in result.get("items", []) if isinstance(result, dict) else []:
        if isinstance(r, dict) and isinstance(r.get("index"), int):
            by_index[r["index"]] = r

    out = []
    avoid_norm = {_norm_text(a) for a in (avoid or [])}
    for i, it in enumerate(items):
        allowed = _numbers_in(it.get("source_bullet") or "")
        seen, options = set(), []
        for opt in by_index.get(i, {}).get("options") or []:
            if not isinstance(opt, str) or ":" not in opt:
                continue
            opt = _force_placeholders(opt.strip(), allowed)
            key = _norm_text(opt)
            if key and key not in seen and key not in avoid_norm:
                seen.add(key)
                options.append(opt)
        out.append(options[:3])
    return out


def compose_checklist_bullets(answers: list[dict], job_fields: dict) -> tuple[list[dict], list[str]]:
    """Turns review-checklist answers into finished bullets. The candidate
    picks the closest drafted bullet (or none) and talks loosely in a notes
    box -- "more like 30 a month, mostly X and Telegram, drop the partners
    part" -- instead of filling anything in exactly. Each answer dict carries
    requirement, role_key, employer, title, draft (the picked option, may
    hold [placeholders], or ""), draft_is_real (True when the draft is the
    candidate's own existing bullet), notes, and index.

    The notes are the truth and override the draft. Numbers may come only
    from the notes, or from a draft that is the candidate's real bullet --
    checked in code, not just asked for: an output with any other number, or
    a leftover [placeholder], gets one stricter retry and is then dropped and
    reported rather than shipped. Returns (bullets, failed requirement texts),
    bullets as [{role_key, requirement, bullet, index}]."""
    if not answers:
        return [], []

    def _block(i: int, a: dict) -> str:
        if a.get("draft"):
            kind = ("REAL: the candidate's own existing bullet, its facts are true"
                    if a.get("draft_is_real") else "a suggestion the candidate picked as closest")
            draft = f"Starting draft ({kind}): {a['draft']}"
        else:
            draft = "Starting draft: none, build from the notes alone"
        return (f"ITEM {i}\n"
                f"Employer: {a['employer']} ({a['title']})\n"
                f"Posting item it answers: {a['requirement']}\n"
                f"{draft}\n"
                f"Candidate's notes: {a.get('notes') or '(none)'}")

    def _prompt(extra: str = "") -> str:
        return f"""Write ONE finished resume bullet for each item below, from what the candidate told you.
Return ONLY JSON.

{NO_EM_DASH_RULE}

{JARGON_TRANSLATION_RULE}

The CANDIDATE'S NOTES are informal, as if they were talking to you: corrections, real numbers,
extra detail, things to drop. Their notes are the truth and override the starting draft.

RULES:
- Start from the draft when there is one and change it to match the notes. Keep a draft detail
  only if the notes don't contradict it, and drop anything the notes say to drop.
- Fill each [placeholder] only with a number or detail the candidate actually gave in the notes.
  If they gave none for it, rewrite that part without a number and state the result in words.
  Never leave a [placeholder] in the output, and never invent or estimate a number.
- Numbers may come ONLY from the notes, or from a draft marked REAL. Never from the posting item.
- With no draft, build the bullet from the notes alone.
- Write polished resume language, not the candidate's casual phrasing.
- FORMAT: "Short Label: description." A 2-5 word label, then one or two sentences under 45 words,
  Problem -> Action -> Result when the material supports it, past tense, no first person.{extra}

{chr(10).join(_block(i, a) for i, a in enumerate(answers))}

Return JSON shaped exactly like:
{{"bullets": [{{"index": 0, "bullet": "Label: ..."}}]}}
One entry per item, using the same index numbers.

POSTING CONTEXT (for the label and plain-language wording only, never a source of facts):
{job_fields.get('role_title')} at {job_fields.get('company')}
"""

    def _run(extra: str = "") -> dict:
        res = _strip_em_dashes(_call_json(_prompt(extra), MODEL_QUALITY, temperature=0.2))
        return {b.get("index"): (b.get("bullet") or "").strip()
                for b in (res.get("bullets", []) if isinstance(res, dict) else [])
                if isinstance(b, dict)}

    def _problems(i: int, bullet: str) -> list[str]:
        a = answers[i]
        allowed = _numbers_in(a.get("notes") or "")
        if a.get("draft_is_real"):
            allowed |= _numbers_in(a.get("draft") or "")
        problems = []
        if not bullet or ":" not in bullet:
            problems.append("missing bullet")
        if PLACEHOLDER_RE.search(bullet):
            problems.append("left a [placeholder]")
        bad = _numbers_in(bullet) - allowed
        if bad:
            problems.append("used numbers the candidate never gave: " + ", ".join(sorted(bad)))
        return problems

    drafted = _run()
    issues = {i: _problems(i, drafted.get(i, "")) for i in range(len(answers))}
    if any(issues.values()):
        listed = "; ".join(f"item {i}: {', '.join(p)}" for i, p in issues.items() if p)
        retry = _run(f"\nA previous attempt broke the rules ({listed}). Fix exactly that.")
        for i, p in issues.items():
            if p:
                drafted[i] = retry.get(i, "")

    out, failed = [], []
    for i, a in enumerate(answers):
        bullet = drafted.get(i, "")
        if _problems(i, bullet):
            failed.append(a["requirement"])
            continue
        out.append({"role_key": a["role_key"], "requirement": a["requirement"], "bullet": bullet,
                    "index": a.get("index")})
    return out, failed


# section -> what kind of content that section's current_content holds
_FACT_SECTION_HINTS = {
    "skills": 'SKILLS groupings, one per line, format "Label: comma, separated, items."',
    "education": 'EDUCATION/CERTIFICATION entries, one per line, format "Name, Issuer, Month Year."',
}
_DEFAULT_FACT_HINT = (
    'EXPERIENCE BULLETS, one per line, format "Short Label: description sentence(s)." following a '
    "compact Problem -> Action -> Result narrative, same as every other bullet on this resume"
)

# Shared by both branches of apply_resume_edit() below.
_EDIT_ANTI_FABRICATION_RULE = (
    "ANTI-FABRICATION RULE: removing, reordering, or rewording something that's already present is "
    "always fine -- that's editing, not fabrication. Adding brand-new content is fine in TWO cases "
    "only: (1) the candidate supplies the actual substance directly in their instruction, or (2) "
    "the content already exists, true, somewhere in the candidate's MASTER RESUME below, even if it "
    "isn't in the current draft or wasn't retyped in the instruction -- pulling in a real fact the "
    "candidate already has on record is retrieval, not invention. You may restructure either source "
    "into house style. Never invent a metric, tool, employer, or outcome that is in NEITHER the "
    "instruction NOR the master resume. If the instruction references something you can't actually "
    "find in the master resume and wasn't spelled out in the instruction either, don't guess -- say "
    "so in \"note\" instead."
)

# Line-based branch only (bullets/skills/education) -- references
# remove_line_numbers/add_lines directly, so it doesn't apply as-is to the
# prose summary branch (see the shorter overlap reminder inlined there).
_EDIT_OVERLAP_RULE = (
    "OVERLAP CHECK: before putting anything in add_lines, compare it against EVERY line in CURRENT "
    "LINES below, not just the ones you're removing. If what you're about to add would substantially "
    "restate the same underlying achievement or fact as a line that's already there, even worded "
    "differently or emphasizing a different angle of it, do not add it as a separate near-duplicate "
    "line. Instead, merge the new angle into that existing line: put that line's number in "
    "remove_line_numbers too, and put the reworded, merged version (the old substance plus the new "
    "emphasis, still built only from real facts) in add_lines in its place. Only use add_lines for "
    "something that isn't already substantially represented anywhere in CURRENT LINES."
)


def apply_resume_edit(section: str, current_content: str, instruction: str, job_fields: dict,
                       master_resume: str, master_skills: list[str]) -> dict:
    """Applies the candidate's own natural-language instruction to one resume
    section's CURRENT content (as it stands in the editor right now,
    including any prior manual edits) and returns the section's new content.
    Powers the prompt box on edit.html: "remove the bullet about X and add
    my changes: ..." as a single instruction, not a separate remove step and
    add step -- and instructions can reference real facts from the
    candidate's history without retyping them (see
    _EDIT_ANTI_FABRICATION_RULE), the same way draft_resume_content() treats
    the master resume as ground truth on par with explicit instructions.

    `section` is "summary", one of the keys in _FACT_SECTION_HINTS, or a
    literal employer role_key (falls through to the bullet format) -- same
    vocabulary score_fit() already uses to tag gaps by section.

    Two different mechanisms depending on content shape:

    LINE-BASED sections (bullets/skills/education) use a REMOVE-BY-NUMBER +
    ADD-NEW-LINES patch instead of asking the model to echo the whole
    section back verbatim -- Gemini is shown current_content as a numbered
    list and only returns which line NUMBERS to remove and what new lines to
    add; this function applies that patch in plain Python. This makes "don't
    touch anything the instruction didn't mention" structurally guaranteed
    rather than merely prompted for -- an untouched line never passes
    through the model on its way back out, so it cannot be reworded by
    accident.

    PROSE (summary) has no such structure to exploit, so it's a normal
    regenerate-the-paragraph call, prompted to change only what the
    instruction addresses and leave the rest as close to its current wording
    as possible.

    Both branches also run an OVERLAP CHECK (see _EDIT_OVERLAP_RULE): a new
    line/claim that would substantially restate something already present,
    even reworded or emphasizing a different angle, gets merged into that
    existing line instead of appended as a near-duplicate. This can't be a
    mechanical dedup check the way em-dash stripping is -- catching a
    reworded duplicate requires actually understanding both, so unlike the
    remove/add structural guarantee above, this one is prompted for, not
    structurally enforced.

    Whatever this returns is inserted directly into the matching field on
    edit.html -- for bullets/skills/education, that field is already diffed
    against its original value and auto-saved to learned_facts.json on
    Generate PDF, so this function itself never touches the living-document
    store. It DOES report every explicitly-removed line back via
    "removed_lines", though -- an instructed removal is a much stronger
    signal than an ambient textarea edit, so app.py's /edit_section route
    uses that list to retire the line from the master pool immediately (see
    resume_loader.get_master_skills() and friends), rather than waiting for
    Generate PDF the way additions do.
    """
    skills_block = "\n".join(f"- {s}" for s in master_skills)

    if section == "summary":
        prompt = f"""The candidate is editing their resume's professional summary paragraph and just
gave you an instruction for how to change it.

{NO_EM_DASH_RULE}

{JARGON_TRANSLATION_RULE}

Only change what the instruction actually asks about -- if it concerns one claim or sentence, leave
the rest of the paragraph as close to its current wording as possible rather than rewriting the
whole thing.

OVERLAP CHECK: before adding a new sentence or claim, check whether the current summary already
expresses the same underlying point, even in different words or emphasizing a different angle of
it. If so, refine that existing part in place instead of adding a redundant sentence alongside it.

{_EDIT_ANTI_FABRICATION_RULE}

TARGET JOB POSTING (for wording/audience fit ONLY, never as a source of content):
---
{json.dumps(job_fields, indent=2)}
---

CANDIDATE'S MASTER RESUME (ground truth for any new claim not spelled out in the instruction):
---
{master_resume}
---

CANDIDATE'S FULL SKILL INVENTORY:
---
{skills_block}
---

CURRENT SUMMARY:
---
{current_content}
---

CANDIDATE'S INSTRUCTION:
---
{instruction}
---

Return ONLY JSON: {{"updated_content": "the full new summary paragraph, ready to paste in verbatim",
"note": "empty string unless you couldn't fully act on the instruction -- explain briefly, don't guess"}}
"""
        result = _call_json(prompt, MODEL_QUALITY, temperature=0.15)
        return _strip_em_dashes({
            "updated_content": result.get("updated_content", current_content),
            "removed_lines": [],  # prose has no line-removal concept -- see the line-based branch below
            "note": result.get("note", ""),
        })

    hint = _FACT_SECTION_HINTS.get(section, _DEFAULT_FACT_HINT)
    lines = [l for l in current_content.split("\n") if l.strip()]
    numbered = "\n".join(f"{i}. {l}" for i, l in enumerate(lines, 1))
    prompt = f"""The candidate is editing one section of their resume (currently {hint}) and just gave
you an instruction for how to change it.

{NO_EM_DASH_RULE}

{JARGON_TRANSLATION_RULE}

{_EDIT_ANTI_FABRICATION_RULE}

{_EDIT_OVERLAP_RULE}

TARGET JOB POSTING (for wording/audience fit ONLY, never as a source of content):
---
{json.dumps(job_fields, indent=2)}
---

CANDIDATE'S MASTER RESUME (ground truth for any new line not spelled out in the instruction):
---
{master_resume}
---

CANDIDATE'S FULL SKILL INVENTORY:
---
{skills_block}
---

CURRENT LINES (numbered for reference only -- the numbers are not part of the content itself):
---
{numbered}
---

CANDIDATE'S INSTRUCTION:
---
{instruction}
---

Return ONLY JSON:
{{
  "remove_line_numbers": [list of integers from the numbering above, for lines the instruction wants
    removed -- empty array if nothing should be removed],
  "add_lines": ["new line(s) to add, in house style, ready to paste in verbatim -- empty array if
    the instruction is pure removal"],
  "note": "empty string unless you couldn't fully act on the instruction -- explain briefly, don't guess"
}}
"""
    result = _call_json(prompt, MODEL_QUALITY, temperature=0.15)
    remove_set = {n for n in (result.get("remove_line_numbers") or []) if isinstance(n, int)}
    removed_lines = [l for i, l in enumerate(lines, 1) if i in remove_set]
    kept = [l for i, l in enumerate(lines, 1) if i not in remove_set]
    add_lines = [l for l in (result.get("add_lines") or []) if l.strip()]
    return _strip_em_dashes({
        "updated_content": "\n".join(kept + add_lines),
        # Every explicitly-removed line, verbatim -- the caller (app.py's
        # /edit_section) uses this to retire the line from the master pool,
        # not just drop it from this one draft. Whether the removal was pure
        # deletion or the "remove old, add reworded replacement" half of an
        # OVERLAP CHECK merge, the exact text being removed is real, existing
        # content the candidate is turning off either way.
        "removed_lines": removed_lines,
        "note": result.get("note", ""),
    })


LINKEDIN_NOTE_LIMIT = 200  # free-account connection-note limit (Premium gets 300)
_NUMBER_RE = re.compile(r"\d[\d,.]*\d|\d")


def draft_recruiter_outreach(company: str, role_title: str, job_fields: dict,
                             resume_text: str, candidate_name: str) -> dict:
    """Drafts the short direct note sent to a recruiter right after applying
    (the "Reach the recruiter" card on edit.html): just applied, the one
    result that matters for this role, would love to be considered. No
    attachments, no essay.

    `resume_text` is the tailored draft just saved, not the master resume:
    the note should point at what's actually on the resume they'll pull up.
    Two code-level checks back the prompt's grounding rule, the same
    belt-and-braces idea as _strip_em_dashes: the model copies the resume
    line it drew from into evidence_line, and that line must exist in the
    resume; and every number in the email or note must appear in the resume
    (or in the company/role name, e.g. "Point72"). Failures come back as
    warnings shown above the draft rather than silently "fixed", since the
    candidate is the one hitting send.

    "{first_name}" is left as a literal placeholder in both drafts -- the
    candidate picks the actual person on LinkedIn, and the page fills it in.
    """
    prompt = f"""The candidate just applied for the role below through the normal application portal.
They now want to send ONE short, direct note to the recruiter (or hiring manager) so their
application actually gets read. Write it.

{NO_EM_DASH_RULE}

{JARGON_TRANSLATION_RULE}

THE NOTE'S SHAPE (this is the whole point, keep it this tight):
  1. They just applied for the {role_title} role.
  2. The ONE result from their resume that matters most for this role, stated concretely.
  3. They'd love to be considered.
Nothing else: no attachments, no essay, no flattery, no "I hope this finds you well", no restating
the resume, no asking for a call. Plain, confident, human.

GROUNDING (non-negotiable): the result in sentence 2 must come from exactly ONE line of the TAILORED
RESUME below -- pick the line that best answers the posting's most important minimum requirement.
You may tighten its wording, but never add a number, scope, outcome or claim that line doesn't
state. Copy that line verbatim into "evidence_line" so it can be checked.

Return ONLY JSON:
{{
  "function_keyword": "1-3 word name of this role's function, for a LinkedIn people search (e.g. compliance, trust and safety, fraud)",
  "hiring_manager_title": "the title this role reports to if the posting says so, otherwise the most likely title of the person who leads this team; a few words",
  "evidence_line": "the single resume line sentence 2 comes from, copied verbatim",
  "email_subject": "under 60 characters, names the role",
  "email_body": "'Hi {{first_name}},' (keep that literal placeholder), a blank line, the three sentences as one short paragraph, a blank line, then 'Best,' and the candidate's name on the next line: {candidate_name}",
  "linkedin_note": "the same three beats in at most {LINKEDIN_NOTE_LIMIT} characters, starting 'Hi {{first_name}},'"
}}

TARGET JOB POSTING ({company}):
---
{json.dumps(job_fields, indent=2)}
---

TAILORED RESUME (the version they just submitted):
---
{resume_text}
---
"""
    result = _strip_em_dashes(_call_json(prompt, MODEL_QUALITY, temperature=0.3))

    warnings = []
    evidence = (result.get("evidence_line") or "").strip()
    if not evidence or evidence not in resume_text:
        warnings.append("Couldn't match the result it chose to a line on your resume, so "
                        "double-check sentence 2 before sending.")
    known_numbers = set(_NUMBER_RE.findall(f"{resume_text} {company} {role_title}"))
    for field, label in (("email_body", "email"), ("linkedin_note", "LinkedIn note")):
        for n in sorted(set(_NUMBER_RE.findall(result.get(field, ""))) - known_numbers):
            warnings.append(f"The {label} says \"{n}\", which isn't on your resume. "
                            "Fix or remove it before sending.")
    note_len = len(result.get("linkedin_note", "").replace("{first_name}", ""))
    if note_len > LINKEDIN_NOTE_LIMIT - 10:  # leave room for the name that replaces the placeholder
        warnings.append(f"The LinkedIn note is {note_len} characters before the name goes in; "
                        f"free accounts cap notes at {LINKEDIN_NOTE_LIMIT}, so trim it.")
    result["warnings"] = warnings
    return result
