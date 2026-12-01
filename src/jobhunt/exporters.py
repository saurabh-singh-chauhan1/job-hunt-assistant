"""PDF export for the tailored resume and cover letter (generated locally with fpdf2).

Uses a Unicode TrueType font when one is available (Calibri/Arial on Windows, DejaVu on Linux,
or JOBHUNT_PDF_FONT=path/to/font.ttf); otherwise falls back to the built-in Helvetica and
replaces characters it can't show (₹, smart quotes, bullets...).
"""

from __future__ import annotations

import os
from pathlib import Path

from fpdf import FPDF

from .schemas import CandidateProfile, CoverLetter, TailoredResume

FONT_CANDIDATES = [
    (os.getenv("JOBHUNT_PDF_FONT", ""), os.getenv("JOBHUNT_PDF_FONT_BOLD", "")),
    ("C:/Windows/Fonts/calibri.ttf", "C:/Windows/Fonts/calibrib.ttf"),
    ("C:/Windows/Fonts/arial.ttf", "C:/Windows/Fonts/arialbd.ttf"),
    ("/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf", "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf"),
    ("/System/Library/Fonts/Supplemental/Arial.ttf", "/System/Library/Fonts/Supplemental/Arial Bold.ttf"),
]
LATIN1_FIXES = {"₹": "Rs. ", "“": '"', "”": '"', "‘": "'", "’": "'", "–": "-", "—": "-", "•": "-",
                "…": "...", "→": "->", "·": "|", "\u00a0": " "}

ACCENT = (79, 70, 229)
MUTED = (90, 90, 90)


class _Doc(FPDF):
    def __init__(self):
        super().__init__(format="A4")
        self.set_margins(18, 16, 18)
        self.set_auto_page_break(True, margin=16)
        self.unicode = False
        for regular, bold in FONT_CANDIDATES:
            if regular and Path(regular).exists():
                self.add_font("Body", "", regular)
                self.add_font("Body", "B", bold if bold and Path(bold).exists() else regular)
                self.unicode = True
                break
        self.family = "Body" if self.unicode else "Helvetica"
        self.add_page()

    def clean(self, text: str) -> str:
        if self.unicode:
            return text
        for bad, good in LATIN1_FIXES.items():
            text = text.replace(bad, good)
        return text.encode("latin-1", "replace").decode("latin-1")

    def text_block(self, text: str, size: float = 10.5, bold: bool = False, color=(20, 20, 20),
                   line_h: float = 5.2, align: str = "L") -> None:
        self.set_font(self.family, "B" if bold else "", size)
        self.set_text_color(*color)
        self.multi_cell(0, line_h, self.clean(text), align=align, new_x="LMARGIN", new_y="NEXT")

    def heading(self, text: str) -> None:
        self.ln(2.5)
        self.set_font(self.family, "B", 11.5)
        self.set_text_color(*ACCENT)
        self.cell(0, 6, self.clean(text.upper()), new_x="LMARGIN", new_y="NEXT")
        y = self.get_y()
        self.set_draw_color(*ACCENT)
        self.set_line_width(0.3)
        self.line(self.l_margin, y, self.w - self.r_margin, y)
        self.ln(1.5)

    def bullet(self, text: str) -> None:
        self.set_font(self.family, "", 10.5)
        self.set_text_color(20, 20, 20)
        x = self.l_margin
        self.set_x(x + 2)
        self.cell(4, 5.2, self.clean("•" if self.unicode else "-"))
        self.set_x(x + 6)
        self.multi_cell(0, 5.2, self.clean(text), align="L", new_x="LMARGIN", new_y="NEXT")


def resume_to_pdf(profile: CandidateProfile, r: TailoredResume) -> bytes:
    """Single-column, ATS-friendly resume (real text, standard headings, no tables or images)."""
    d = _Doc()
    d.text_block(profile.name, size=20, bold=True, line_h=9)
    contact = "  |  ".join(x for x in [profile.location, profile.email] if x)
    if contact:
        d.text_block(contact, size=10, color=MUTED)
    d.heading("Summary")
    d.text_block(r.summary)
    d.heading("Skills")
    d.text_block(", ".join(r.skills))
    d.heading("Experience")
    for e in r.experience:
        d.set_font(d.family, "B", 11)
        d.set_text_color(20, 20, 20)
        dates = f"{e.start} - {e.end}"
        d.cell(d.w - d.l_margin - d.r_margin - 45, 6, d.clean(f"{e.title}, {e.company}"))
        d.set_font(d.family, "", 10)
        d.set_text_color(*MUTED)
        d.cell(45, 6, d.clean(dates), align="R", new_x="LMARGIN", new_y="NEXT")
        for b in e.bullets:
            d.bullet(b)
        d.ln(1.5)
    if r.projects:
        d.heading("Projects")
        for p in r.projects:
            d.bullet(p)
    if profile.education:
        d.heading("Education")
        for ed in profile.education:
            d.bullet(f"{ed.degree}, {ed.institution} ({ed.year})")
    return bytes(d.output())


def cover_letter_to_pdf(profile: CandidateProfile, letter: CoverLetter, company: str = "") -> bytes:
    d = _Doc()
    d.text_block(profile.name, size=16, bold=True, line_h=8)
    contact = "  |  ".join(x for x in [profile.location, profile.email] if x)
    if contact:
        d.text_block(contact, size=10, color=MUTED)
    d.ln(6)
    if company and company != "Unknown":
        d.text_block(f"To the hiring team at {company}", size=10.5, color=MUTED)
        d.ln(2)
    d.text_block(letter.subject, size=11.5, bold=True)
    d.ln(3)
    for para in [p.strip() for p in letter.body.split("\n") if p.strip()]:
        d.text_block(para, line_h=5.6, align="J")
        d.ln(2.5)
    return bytes(d.output())
