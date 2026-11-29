"""
Builds the tailored resume as a PDF (reportlab -- pure Python, no external
binary dependency, unlike a docx->PDF conversion which would need LibreOffice
installed). Matches the same formatting verified against the real Meta
application resume: centered header block, centered bold ALL-CAPS section
headers with a black bottom rule, "EMPLOYER  |  dates" on one line with an
italic title beneath, and bold-label bullets ("Short Label: description.").

Real Calibri (regular/bold/italic/bold-italic) is embedded for an exact font
match -- reportlab's built-in fonts don't include Calibri. Resolved from
wherever the current OS actually keeps its Windows Fonts folder: native
Windows, or (for the Beelink specifically, a Windows host running WSL2) the
same folder mounted through at /mnt/c/Windows/Fonts -- WSL2 is still the same
Windows install underneath, the font is really there, just at a different
path. If neither location has it (e.g. a deployment with no Windows host at
all), falls back to reportlab's built-in Helvetica rather than crashing PDF
generation outright -- a real, ATS-compliant resume in the wrong font beats
no resume.
"""

import io
from pathlib import Path

from reportlab.lib.pagesizes import letter
from reportlab.lib.styles import ParagraphStyle
from reportlab.lib.enums import TA_CENTER, TA_LEFT
from reportlab.lib.colors import black
from reportlab.lib.units import inch
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.platypus import SimpleDocTemplate, Paragraph, Spacer, HRFlowable, KeepTogether

_FONT_DIR_CANDIDATES = [
    Path(r"C:\Windows\Fonts"),      # native Windows
    Path("/mnt/c/Windows/Fonts"),   # WSL2 -- same Windows install, mounted through
]
_FONT_REGISTERED = False
# Resolved once by _ensure_fonts() -- build_resume_pdf() reads these instead
# of hardcoding "Calibri"/"Calibri-Bold" literals, so the Helvetica fallback
# doesn't need every style definition to change too.
FONT_NORMAL = FONT_BOLD = FONT_ITALIC = FONT_BOLDITALIC = None


def _ensure_fonts():
    global _FONT_REGISTERED, FONT_NORMAL, FONT_BOLD, FONT_ITALIC, FONT_BOLDITALIC
    if _FONT_REGISTERED:
        return

    fonts_dir = next(
        (d for d in _FONT_DIR_CANDIDATES if (d / "calibri.ttf").is_file()), None
    )

    if fonts_dir is not None:
        pdfmetrics.registerFont(TTFont("Calibri", str(fonts_dir / "calibri.ttf")))
        pdfmetrics.registerFont(TTFont("Calibri-Bold", str(fonts_dir / "calibrib.ttf")))
        pdfmetrics.registerFont(TTFont("Calibri-Italic", str(fonts_dir / "calibrii.ttf")))
        pdfmetrics.registerFont(TTFont("Calibri-BoldItalic", str(fonts_dir / "calibriz.ttf")))
        pdfmetrics.registerFontFamily(
            "Calibri", normal="Calibri", bold="Calibri-Bold",
            italic="Calibri-Italic", boldItalic="Calibri-BoldItalic",
        )
        FONT_NORMAL, FONT_BOLD = "Calibri", "Calibri-Bold"
        FONT_ITALIC, FONT_BOLDITALIC = "Calibri-Italic", "Calibri-BoldItalic"
    else:
        # Standard-14 PDF fonts -- always available, no registerFont() needed.
        FONT_NORMAL, FONT_BOLD = "Helvetica", "Helvetica-Bold"
        FONT_ITALIC, FONT_BOLDITALIC = "Helvetica-Oblique", "Helvetica-BoldOblique"

    _FONT_REGISTERED = True


def _escape(text: str) -> str:
    """reportlab Paragraph markup treats <, >, & specially -- escape user-edited
    text before wrapping it in our own <b>/<i> tags."""
    return (text or "").replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")


def _labeled_bullet_html(text: str) -> str:
    """'Label: description' -> bold label, matching the docx builder's rule."""
    text = _escape(text)
    if ": " in text:
        label, rest = text.split(": ", 1)
        return f"<b>{label}:</b> {rest}"
    return text


_MARGINS = {"topMargin": 0.25 * inch, "bottomMargin": 0.25 * inch,
            "leftMargin": 0.4 * inch, "rightMargin": 0.4 * inch}
# SimpleDocTemplate's frame pads 6pt on each side inside the margins.
_FRAME_WIDTH = letter[0] - _MARGINS["leftMargin"] - _MARGINS["rightMargin"] - 12


def _styles() -> dict:
    return {
        "name": ParagraphStyle("name", fontName="Calibri-Bold", fontSize=15,
                                alignment=TA_CENTER, spaceAfter=2, textColor=black),
        "contact": ParagraphStyle("contact", fontName="Calibri", fontSize=10,
                                   alignment=TA_CENTER, spaceAfter=1, textColor=black),
        "section": ParagraphStyle("section", fontName="Calibri-Bold", fontSize=12.5,
                                   alignment=TA_CENTER, spaceBefore=6, spaceAfter=2,
                                   textColor=black),
        "summary": ParagraphStyle("summary", fontName="Calibri", fontSize=10.5,
                                   alignment=TA_LEFT, spaceBefore=2, spaceAfter=2,
                                   leading=13.15),
        "employer": ParagraphStyle("employer", fontName="Calibri", fontSize=10.5,
                                    alignment=TA_LEFT, spaceBefore=3, spaceAfter=0),
        "title": ParagraphStyle("title", fontName="Calibri-Italic", fontSize=10,
                                 alignment=TA_LEFT, spaceBefore=0, spaceAfter=1),
        "bullet": ParagraphStyle("bullet", fontName="Calibri", fontSize=10.5,
                                  alignment=TA_LEFT, spaceBefore=0.75, leading=12.65,
                                  leftIndent=14, firstLineIndent=-14),
        "edu": ParagraphStyle("edu", fontName="Calibri", fontSize=9.5,
                               alignment=TA_LEFT, spaceBefore=1.5, leading=12.15),
    }


def _story(state: dict) -> list:
    """The flowables for one resume -- shared by build_resume_pdf() and
    page_count(), so the page count resume_screener.py enforces is the real
    layout's, not an estimate."""
    styles = _styles()

    def section_header(text: str):
        return [
            Paragraph(_escape(text).upper(), styles["section"]),
            HRFlowable(width="100%", thickness=0.75, color=black, spaceBefore=1, spaceAfter=5),
        ]

    def bullet(text: str):
        # KeepTogether around a SINGLE paragraph (not a list of several, like
        # the header/title grouping below) is a standard reportlab idiom for
        # "this one flowable must render as a unit" -- without it, a bullet
        # that's a couple lines long can have reportlab split it mid-sentence
        # across a page break if it lands right at the boundary (verified:
        # Paragraph.split() will cut a 3-line bullet into "2 lines here, 1
        # line on the next page" when the remaining space allows exactly
        # that). Resume convention is clear that a bullet should never break
        # mid-sentence, even though a job's bullet LIST breaking across a
        # page (different bullets on different pages) is normal and fine.
        return KeepTogether(Paragraph(f"•  {_labeled_bullet_html(text)}", styles["bullet"]))

    story = []
    contact = state["contact"]

    story.append(Paragraph(_escape(contact["name"]), styles["name"]))
    story.append(Paragraph(
        _escape(f"{contact['location']} | {contact['phone']} | {contact['email']}"),
        styles["contact"],
    ))
    story.append(Paragraph(
        _escape(f"{contact['linkedin']} | {contact['github']}"),
        styles["contact"],
    ))

    story += section_header("Professional Summary")
    story.append(Paragraph(_escape(state["summary"]), styles["summary"]))

    story += section_header("Professional Experience")
    for job in state["experience"]:
        # Header + title + the FIRST bullet are glued together with
        # KeepTogether -- a header/title with literally zero bullets under
        # it on the page it lands on looks just as broken as a fully bare
        # header would. (Verified: gluing only header+title still let every
        # bullet get pushed to the next page as a separate group, leaving
        # "Employer | dates" / "Title" dangling alone at the bottom of a
        # page with nothing under it -- not actually fixed, just moved one
        # line later.) Every bullet AFTER the first is deliberately left OUT
        # of this group so it can still flow/split across a further page
        # break on its own -- only the header needs an anchor bullet, not
        # the entire list, or the original big-gap problem comes back.
        header_flowables = [Paragraph(
            f"<b>{_escape(job['employer'])}</b>  |  {_escape(job['dates'])}",
            styles["employer"],
        )]
        if job.get("title"):
            header_flowables.append(Paragraph(_escape(job["title"]), styles["title"]))
        remaining_bullets = [b for b in job["bullets"] if b.strip()]
        if remaining_bullets:
            first_bullet_text = remaining_bullets.pop(0)
            header_flowables.append(Paragraph(f"•  {_labeled_bullet_html(first_bullet_text)}", styles["bullet"]))
        story.append(KeepTogether(header_flowables))
        for b in remaining_bullets:
            story.append(bullet(b))

    story += section_header("Skills")
    for s in state["skills"]:
        if s.strip():
            story.append(bullet(s))

    story += section_header("Education & Certifications")
    for line in state["education"]:
        if line.strip():
            story.append(Paragraph(_escape(line), styles["edu"]))

    story += section_header(state["interests_title"])
    for line in state["interests"]:
        if line.strip():
            story.append(bullet(line))
    return story


def build_resume_pdf(state: dict, output_path: Path):
    """state is the full editable resume state -- see app.py's EDITABLE_KEYS
    for the exact shape. Every section renders from this dict; nothing is
    hardcoded here except the visual style."""
    _ensure_fonts()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    doc = SimpleDocTemplate(str(output_path), pagesize=letter,
                            title=f"{state['contact']['name']} Resume", **_MARGINS)
    doc.build(_story(state))
    return output_path


def page_count(state: dict) -> int:
    """Pages build_resume_pdf() would produce for this state, laid out in
    memory without writing a file."""
    _ensure_fonts()
    doc = SimpleDocTemplate(io.BytesIO(), pagesize=letter, **_MARGINS)
    doc.build(_story(state))
    return doc.page


def bullet_lines(text: str) -> int:
    """Rendered lines of one bullet at the PDF's real width and font."""
    _ensure_fonts()
    p = Paragraph(f"•  {_labeled_bullet_html(text)}", _styles()["bullet"])
    p.wrap(_FRAME_WIDTH, 10000)
    return len(p.blPara.lines)
