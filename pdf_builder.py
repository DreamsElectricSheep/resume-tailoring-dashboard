"""
Builds the tailored resume as a PDF (reportlab -- pure Python, no external
binary dependency, unlike a docx->PDF conversion which would need LibreOffice
installed). Matches the same formatting verified against the real Meta
application resume: centered header block, centered bold ALL-CAPS section
headers with a black bottom rule, "EMPLOYER  |  dates" on one line with an
italic title beneath, and bold-label bullets ("Short Label: description.").

Real Calibri (regular/bold/italic/bold-italic) is embedded from the Windows
Fonts folder for an exact font match -- reportlab's built-in fonts don't
include Calibri.
"""

from pathlib import Path

from reportlab.lib.pagesizes import letter
from reportlab.lib.styles import ParagraphStyle
from reportlab.lib.enums import TA_CENTER, TA_LEFT
from reportlab.lib.colors import black
from reportlab.lib.units import inch
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.platypus import SimpleDocTemplate, Paragraph, Spacer, HRFlowable, KeepTogether

_FONTS_DIR = Path(r"C:\Windows\Fonts")
_FONT_REGISTERED = False


def _ensure_fonts():
    global _FONT_REGISTERED
    if _FONT_REGISTERED:
        return
    pdfmetrics.registerFont(TTFont("Calibri", str(_FONTS_DIR / "calibri.ttf")))
    pdfmetrics.registerFont(TTFont("Calibri-Bold", str(_FONTS_DIR / "calibrib.ttf")))
    pdfmetrics.registerFont(TTFont("Calibri-Italic", str(_FONTS_DIR / "calibrii.ttf")))
    pdfmetrics.registerFont(TTFont("Calibri-BoldItalic", str(_FONTS_DIR / "calibriz.ttf")))
    pdfmetrics.registerFontFamily(
        "Calibri", normal="Calibri", bold="Calibri-Bold",
        italic="Calibri-Italic", boldItalic="Calibri-BoldItalic",
    )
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


def build_resume_pdf(state: dict, output_path: Path):
    """state is the full editable resume state -- see app.py's EDITABLE_KEYS
    for the exact shape. Every section renders from this dict; nothing is
    hardcoded here except the visual style."""
    _ensure_fonts()

    styles = {
        "name": ParagraphStyle("name", fontName="Calibri-Bold", fontSize=15,
                                alignment=TA_CENTER, spaceAfter=2, textColor=black),
        "contact": ParagraphStyle("contact", fontName="Calibri", fontSize=10,
                                   alignment=TA_CENTER, spaceAfter=1, textColor=black),
        "section": ParagraphStyle("section", fontName="Calibri-Bold", fontSize=12.5,
                                   alignment=TA_CENTER, spaceBefore=6, spaceAfter=2,
                                   textColor=black),
        "summary": ParagraphStyle("summary", fontName="Calibri", fontSize=10.5,
                                   alignment=TA_LEFT, spaceBefore=2, spaceAfter=2,
                                   leading=12.5),
        "employer": ParagraphStyle("employer", fontName="Calibri", fontSize=10.5,
                                    alignment=TA_LEFT, spaceBefore=3, spaceAfter=0),
        "title": ParagraphStyle("title", fontName="Calibri-Italic", fontSize=10,
                                 alignment=TA_LEFT, spaceBefore=0, spaceAfter=1),
        "bullet": ParagraphStyle("bullet", fontName="Calibri", fontSize=10.5,
                                  alignment=TA_LEFT, spaceBefore=0.75, leading=12,
                                  leftIndent=14, firstLineIndent=-14),
        "edu": ParagraphStyle("edu", fontName="Calibri", fontSize=9.5,
                               alignment=TA_LEFT, spaceBefore=1.5, leading=11.5),
    }

    def section_header(text: str):
        return [
            Paragraph(_escape(text).upper(), styles["section"]),
            HRFlowable(width="100%", thickness=0.75, color=black, spaceBefore=1, spaceAfter=5),
        ]

    def bullet(text: str):
        return Paragraph(f"•  {_labeled_bullet_html(text)}", styles["bullet"])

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
        # Each employer's header/title/bullets move to the next page as one
        # unit rather than splitting mid-entry (e.g. header + one bullet
        # stranded at the bottom of a page, rest on the next).
        job_flowables = [Paragraph(
            f"<b>{_escape(job['employer'])}</b>  |  {_escape(job['dates'])}",
            styles["employer"],
        )]
        if job.get("title"):
            job_flowables.append(Paragraph(_escape(job["title"]), styles["title"]))
        for b in job["bullets"]:
            if b.strip():
                job_flowables.append(bullet(b))
        story.append(KeepTogether(job_flowables))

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

    output_path.parent.mkdir(parents=True, exist_ok=True)
    doc = SimpleDocTemplate(
        str(output_path),
        pagesize=letter,
        topMargin=0.35 * inch, bottomMargin=0.35 * inch,
        leftMargin=0.55 * inch, rightMargin=0.55 * inch,
        title=f"{contact['name']} Resume",
    )
    doc.build(story)
    return output_path
