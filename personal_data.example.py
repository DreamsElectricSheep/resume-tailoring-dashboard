"""
Template for personal_data.py -- copy this file to personal_data.py and fill
in your own real facts. personal_data.py is gitignored so your resume content
never leaves your machine; this example file is the only version tracked in
git, with obviously-fake placeholder data.

Everything here follows the same structure the app actually reads at
runtime -- see resume_loader.py for how each field gets used.
"""

CONTACT = {
    "name": "JANE DOE, PMP",
    "location": "Austin, TX",
    "phone": "555.123.4567",
    "email": "jane.doe@example.com",
    "linkedin": "www.linkedin.com/in/jane-doe",
    "github": "github.com/janedoe",
}

# Filename of your master resume docx, relative to RESUME_ROOT/2026/
MASTER_RESUME_FILENAME = "Jane Doe Resume 2026.docx"

# A couple of past tailored resumes / cover letters, used only for tone/voice
# reference during drafting -- never as a source of facts. Each entry is a
# list of path parts relative to RESUME_ROOT. Leave this an empty list if you
# don't have any -- it's optional.
STYLE_REFERENCE_RELATIVE_PATHS = [
    # ["2026", "SomeCompany", "SomeRole", "Jane_Doe_Resume_2026.docx"],
]

# "role_key" disambiguates two employment periods that share the same
# "employer" display name (e.g. you worked at the same company twice, years
# apart, in different roles) -- role_key is the unique identifier used
# everywhere facts get looked up (MASTER_BULLETS_BY_EMPLOYER, the Gemini
# prompt/response JSON), while "employer" stays the plain display name shown
# on the actual resume. If you never have two stints at the same company,
# role_key can just equal employer for every entry.
EMPLOYMENT_META = [
    {"role_key": "ACME CORP", "employer": "Acme Corp", "title": "Senior Product Manager", "dates": "Jan 2022 – Present"},
    {"role_key": "GLOBEX CORPORATION", "employer": "Globex Corporation", "title": "Product Manager", "dates": "Jun 2019 – Dec 2021"},
    {"role_key": "INITECH", "employer": "Initech", "title": "Associate Product Manager", "dates": "Aug 2016 – May 2019"},
]

# Safety-net fallback bullets, verbatim from your master resume, keyed by
# role_key -- used ONLY if the model's response omits an employer despite the
# prompt's hard completeness rule (a real job should never just disappear;
# worst case it falls back to these real, unedited bullets instead of a
# tailored rewrite). Aim for AT LEAST 4 real, distinct bullets per role where
# you have them -- fewer is fine for a short stint, see the prompt's rule
# in gemini_client.py about never padding to hit a count.
MASTER_BULLETS_BY_EMPLOYER = {
    "ACME CORP": [
        "Product Strategy: Defined and shipped the roadmap for a flagship B2B SaaS product, growing ARR by 35% year over year.",
        "Cross-Functional Leadership: Led a team of 8 engineers and 2 designers through quarterly planning and delivery cycles.",
        "Customer Discovery: Ran 50+ customer interviews to validate a new pricing model, directly informing a repricing that increased net revenue retention.",
        "Data-Driven Prioritization: Built a scoring framework for feature prioritization using SQL-based usage analytics.",
    ],
    "GLOBEX CORPORATION": [
        "Feature Delivery: Owned end-to-end delivery for 12 major features across 2 years, each shipped on schedule.",
        "Stakeholder Management: Partnered with sales and support leadership to translate customer feedback into a prioritized backlog.",
        "A/B Testing Program: Launched the company's first structured experimentation framework, running 20+ tests in the first year.",
        "Onboarding Redesign: Redesigned the new-user onboarding flow, reducing time-to-first-value by 40%.",
    ],
    "INITECH": [
        "Requirements Gathering: Authored detailed product requirement documents for 6 shipped features.",
        "Analytics Instrumentation: Implemented event tracking for core user flows, enabling the team's first funnel analysis.",
        "Support Escalation Triage: Reduced average escalation resolution time by 25% through a new triage process.",
    ],
}

# Canonical master skill inventory -- compiled once by reviewing every resume
# variant you've ever produced and deduplicating every tool/skill/competency
# mentioned anywhere. Deliberately NOT model-generated: this renders verbatim,
# every time, with zero LLM discretion, and the model only selects/groups
# what's relevant per posting rather than deciding what's included.
MASTER_SKILLS = [
    "Product Management: Roadmapping, Prioritization Frameworks (RICE, Kano), OKRs, Agile/Scrum, User Research, A/B Testing, Competitive Analysis",
    "Technical & Data Analytics: SQL, Python, Excel, Looker, Amplitude, Mixpanel, Tableau",
    "Collaboration Tools: Jira, Confluence, Figma, Notion, Linear",
    "Domain Knowledge: B2B SaaS, Pricing Strategy, Onboarding & Activation, Developer Tools",
    "Languages: Fluent in Spanish, conversational French",
]

EDUCATION_CERTIFICATIONS = [
    "Certified Scrum Product Owner (CSPO), Scrum Alliance, March 2023",
    "Product Management Certificate, General Assembly, June 2021",
    "Master of Business Administration (MBA), University of Texas at Austin, May 2016",
    "Bachelor of Science (BS), Computer Science, University of Texas at Austin, May 2012",
]

# Section title and content -- personal projects/interests worth including.
INTERESTS_SECTION_TITLE = "Projects & Interests"

INTERESTS = [
    "Open-Source Contribution: Maintain a small open-source CLI tool with 200+ GitHub stars, used for automating changelog generation.",
    "Community Organizing: Co-organize a monthly local product management meetup with 100+ members.",
]
