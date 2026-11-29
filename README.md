# Job Application Dashboard

A personal tool for tailoring resumes to specific job postings. Paste a job posting (URL or
pasted text) and get back a fit score with honest gaps first, then - only if
you decide it's worth pursuing - a fully editable, tailored resume rendered
to PDF and saved into the same `Resume/<year>/<Company>/<Role>/` folder
structure already in use.

## Why this exists

Tailoring a resume well means three things happening together: knowing what
the posting actually wants, knowing what's current at that company/team right
now, and being honest about where the fit is thin. Doing all three by hand for
every application is the part that doesn't scale. This tool automates the
research and first-draft work - a human still reviews, edits, and sends
everything.

## Three-stage pipeline (deliberately split to save tokens)

1. **Check Fit & Gaps** (`/analyze`) - fetches/parses the posting, extracts
   structured fields, researches the team, and scores fit + honest gaps.
   No resume content is drafted at this stage.
2. **Generate Document** (`/generate`) - only reached by a deliberate click
   after reviewing the gaps. Drafts the tailored summary/bullets/skills,
   runs the recruiter screen on the whole draft (see below), and hands back
   the **entire resume** - contact info, every employer's
   title/dates/bullets, skills, education, interests - as editable fields.
   Nothing is written to disk yet.
3. **Generate PDF** (`/generate-pdf`) - builds the PDF from whatever is
   currently in the form (edited or not) and saves/overwrites it as
   `<Name> Resume <year>.pdf`. Re-clickable after further edits. Warns, without
   changing anything, if the final version is over two pages, over a job's
   bullet limit, repeats a bullet, or has broken text.

## Recruiter screen

`resume_screener.py` edits every draft on its own before you see it. A
screening pass prompted as a master recruiter and ATS expert consolidates
bullets that tell the same story, matches every responsibility and
requirement the draft has evidence for in the posting's own words, and cuts
the least valuable bullets. Code holds the hard limits: two pages measured on
the real PDF layout, 6 bullets for the current job, 4 for one that ended in
the last 10 years, 3 for older ones. Every rewritten bullet is checked against
the draft bullets it came from (numbers in code, meaning by a second Gemini
call), and one that changed what you did gets a second try, then goes back to
its drafted wording. The edit page shows what changed, what was cut, and any
posting ask the resume can't support.

## Autonomy boundary

This drafts and scores. **It never submits an application anywhere.** Every
run produces a `.pdf` on disk for a human to review, edit, and send. There is no code path here
that emails, applies, or posts anything externally.

## Anti-fabrication design

The resume draft is explicitly constrained, in the prompt itself, to only
reorder and rephrase facts that already exist in your master resume docx -
it is told not to invent a metric, skill, or achievement, and to leave a gap
uncovered rather than fabricate evidence for it. Employer names, job titles,
and dates originate from a hardcoded `EMPLOYMENT_META` structure in
`personal_data.py` (not the model) and every one of them is guaranteed to
appear - an earlier version let the model silently drop an employer it
judged less relevant. Skills are pulled from a canonical `MASTER_SKILLS`
inventory (compiled from every resume variant you've ever produced) - the
model selects and groups what's relevant per posting, but can't invent a
skill absent from that inventory. Because the entire resume is editable
before the PDF is generated, any of this can still be hand-corrected by a
human either way.

## Living document - the master resume improves with every application

Two ways facts get added to `learned_facts.json` (merged into every future
scoring/drafting call without needing to re-open the Word file):

1. **Typed instructions** - the review page has a notes box after every
   section (fit/gaps, research brief, extracted fields, plus a general
   catch-all). Anything that introduces a real fact not yet on the master
   resume gets applied to the current draft AND saved for next time.
2. **Direct manual edits** - if you just retype/add a bullet, skill, or
   certification straight in the edit page and click Generate PDF, that
   addition is captured too (diffed against what was originally drafted).
   Removed content isn't auto-unlearned - dropping something from one
   specific application is just as often a relevance call as a correction,
   so only additions get persisted.

Periodically worth doing a one-time cleanup pass to consolidate
`learned_facts.json` into the actual master resume docx - see
`resume_loader.py`'s `load_master_resume()` for how the two are merged at
read time in the meantime.

## How it works

```
Job URL or pasted text
        │
        ▼
job_fetcher.py ── requests + BeautifulSoup, min-length check to detect
                   bot-walled/JS-only pages and fail over to manual paste
        │
        ▼
gemini_client.extract_job_posting() ── structured extraction only:
                   company, team, role, seniority, required skills,
                   mission language, possible dealbreakers
        │
        ▼
web_research.research_team() ── Gemini + Google Search grounding. Keeps only
                   statements the search metadata ties to a source, shown
                   with their links on the review page. Says "research
                   unavailable" when a search fails or never ran.
        │
        ▼
gemini_client.score_fit() ── fit score + honest gaps ONLY. Shown on the
                   /analyze results page with a "Generate Document" button -
                   nothing further happens until that's clicked.
        │
        ▼  (only on button click)
gemini_client.draft_resume_content() ── drafts tailored summary/bullets/
                   skills (fact-constrained to the master resume + style
                   examples for voice only).
        │
        ▼
resume_screener.screen_resume() ── recruiter/ATS screen of the whole draft:
                   repeats merged, bullets capped per job, two pages, each
                   rewrite fact-checked against its sources. Rendered as a
                   fully editable form - nothing saved to disk yet.
        │
        ▼  (only on "Generate PDF" click)
pdf_builder.py ── renders the (possibly hand-edited) resume to PDF via
                   reportlab, with real Calibri embedded from Windows Fonts
                   for an exact match to the existing resume template
        │
        ▼
Saved to Resume/<year>/<Company>/<Role>/<Name> Resume <year>.pdf
```

## Setup

```bash
pip install -r requirements.txt
cp .env.example .env                        # fill in GEMINI_API_KEY, RESUME_ROOT
cp personal_data.example.py personal_data.py # fill in your real resume facts
python app.py                                # -> http://127.0.0.1:5010
```

`RESUME_ROOT` defaults to `~/Resume` if unset - point it at wherever your
`Resume/<year>/<Company>/<Role>/` folder structure lives. PDF generation
embeds Calibri directly from `C:\Windows\Fonts\` - no LibreOffice or other
external binary is required (reportlab is pure Python).

## Known limitations

- **Web research is best-effort and display-only.** It uses Gemini's Google
  Search grounding on the same API key, which has its own monthly free quota.
  For a well-known company it usually finds something relevant, but it's not a
  substitute for reading the company's own engineering blog or recent press
  before an interview. The model can occasionally skip searching, and
  the review page then says research was unavailable rather than showing an
  answer from model memory. Google's terms limit grounded results to display
  alongside their Search Suggestions, so the brief isn't fed into fit scoring or
  drafting: use the notes box under it to carry across anything you want used.
- **Job fetching fails on bot-walled and JS-rendered pages** (LinkedIn in
  particular) - this is by design (no bot-detection bypass attempted here),
  and the fallback is the manual-paste textarea, not a scraping workaround.
- **The fit score is a model's structured judgment, not a hiring decision.**
  Treat the dimension breakdown and gaps as a fast first read, not a verdict.
- **PDF font embedding assumes Windows with Calibri installed** (true by
  default on Windows) - porting this to another OS would need a bundled
  Calibri (or substitute) TTF instead of reading `C:\Windows\Fonts\`.
