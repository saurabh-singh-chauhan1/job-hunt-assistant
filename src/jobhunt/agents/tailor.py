"""Resume Tailor + Cover Letter Writer + Truth Critic.

Writer and critic loop: the critic checks every claim in the draft against the
original resume and the tailor revises until approved (or max_revisions is hit).
This is the main guard against the classic failure of AI resumes: invented facts.
"""

from __future__ import annotations

from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor

from ..llm import LLM
from ..schemas import (
    ApplicationPack,
    CandidateProfile,
    CoverLetter,
    Critique,
    JobPosting,
    JobRequirements,
    TailoredResume,
)

TAILOR_SYSTEM = """You tailor resumes for specific jobs.
Rules:
- Use only facts from the original resume and, if present, the candidate's notes and story bank (also verified
  facts). You may reword, reorder, merge and trim bullets, and surface relevant details from the stories, but
  never add employers, titles, dates, metrics, tools or achievements that are not there.
- Lead each bullet with a strong verb, keep the original numbers, and mirror the job's keywords where the
  candidate genuinely has that skill.
- Put the most relevant roles' bullets first; cut bullets that do not help for this job (keep at least 2 per role).
- Keep every role from the original with its exact title, company and dates."""

LETTER_SYSTEM = """You write concise, specific cover letters.
- 250-350 words, 3-4 paragraphs, plain text, no placeholders like [Company].
- Open with why this role at this company, then 2-3 concrete achievements from the resume that map to
  the job's needs, then a short close.
- Use only facts from the resume, notes and story bank. Stories make good concrete examples. No clichés such as "I am writing to express my interest"."""

CRITIC_SYSTEM = """You are a strict fact-checker for job applications.
Compare the tailored resume and cover letter against the ORIGINAL resume. The candidate's notes and story bank,
when included with it, are verified facts too.
Flag any claim that is unsupported (in none of those), exaggerated (inflated scope, numbers or seniority),
or irrelevant filler. Rewording and reordering are fine. Approve only if there are no unsupported or
exaggerated claims."""


def _job_block(job: JobPosting, reqs: JobRequirements) -> str:
    return (
        f'<job title="{job.title}" company="{job.company}">\n'
        f"<requirements>{reqs.model_dump_json()}</requirements>\n"
        f"<description>{job.description[:6000]}</description>\n</job>"
    )


def tailor_resume(
    llm: LLM, resume_text: str, profile: CandidateProfile, job: JobPosting, reqs: JobRequirements, feedback: str = ""
) -> TailoredResume:
    prompt = f"{_job_block(job, reqs)}\n\n<original_resume>\n{resume_text}\n</original_resume>\n"
    if feedback:
        prompt += f"\n<fact_check_feedback>\nFix every issue below in this revision:\n{feedback}\n</fact_check_feedback>\n"
    prompt += "\nWrite the tailored resume."
    return llm.structured(system=TAILOR_SYSTEM, prompt=prompt, schema=TailoredResume, effort="high")


def write_cover_letter(
    llm: LLM, resume_text: str, profile: CandidateProfile, job: JobPosting, reqs: JobRequirements, feedback: str = ""
) -> CoverLetter:
    prompt = (
        f"{_job_block(job, reqs)}\n\n<candidate name='{profile.name}'>\n<original_resume>\n{resume_text}\n"
        f"</original_resume>\n</candidate>\n"
    )
    if feedback:
        prompt += f"\n<fact_check_feedback>\n{feedback}\n</fact_check_feedback>\n"
    prompt += "\nWrite the cover letter."
    return llm.structured(system=LETTER_SYSTEM, prompt=prompt, schema=CoverLetter, effort="medium")


def critique(llm: LLM, resume_text: str, resume: TailoredResume, letter: CoverLetter) -> Critique:
    prompt = (
        f"<original_resume>\n{resume_text}\n</original_resume>\n\n"
        f"<tailored_resume>{resume.model_dump_json(indent=1)}</tailored_resume>\n\n"
        f"<cover_letter>\n{letter.body}\n</cover_letter>\n\nFact-check the tailored resume and cover letter."
    )
    return llm.structured(system=CRITIC_SYSTEM, prompt=prompt, schema=Critique, effort="high")


def build_application(
    llm: LLM,
    resume_text: str,
    profile: CandidateProfile,
    job: JobPosting,
    reqs: JobRequirements,
    max_revisions: int = 2,
    progress: Callable[[str], None] | None = None,
) -> ApplicationPack:
    """Write resume + letter (in parallel - on Gemini they use different models and quotas),
    fact-check them, and revise until approved or max_revisions is reached."""
    say = progress or (lambda msg: None)

    def draft(feedback: str = "") -> tuple[TailoredResume, CoverLetter]:
        with ThreadPoolExecutor(max_workers=2) as pool:
            r = pool.submit(tailor_resume, llm, resume_text, profile, job, reqs, feedback)
            c = pool.submit(write_cover_letter, llm, resume_text, profile, job, reqs, feedback)
            return r.result(), c.result()

    say("Tailoring resume and writing cover letter...")
    resume, letter = draft()
    say("Fact-checking against your original resume...")
    review = critique(llm, resume_text, resume, letter)
    revisions = 0
    while not review.approved and revisions < max_revisions:
        revisions += 1
        say(f"Fixing {len(review.issues)} fact-check issue(s) (revision {revisions}/{max_revisions})...")
        feedback = "\n".join(f"- [{i.problem}] \"{i.claim}\" -> {i.fix}" for i in review.issues)
        resume, letter = draft(feedback)
        say("Re-checking facts...")
        review = critique(llm, resume_text, resume, letter)
    say("Done.")
    return ApplicationPack(job=job, resume=resume, cover_letter=letter, critique=review, revisions=revisions)


def resume_to_docx(profile: CandidateProfile, r: TailoredResume) -> bytes:
    """A clean, ATS-friendly Word resume (single column, standard headings, no tables)."""
    import io

    import docx
    from docx.shared import Pt

    d = docx.Document()
    style = d.styles["Normal"]
    style.font.name, style.font.size = "Calibri", Pt(10.5)
    d.add_heading(profile.name, level=0)
    d.add_paragraph(" · ".join(x for x in [profile.location, profile.email] if x))
    d.add_heading("Summary", level=1)
    d.add_paragraph(r.summary)
    d.add_heading("Skills", level=1)
    d.add_paragraph(", ".join(r.skills))
    d.add_heading("Experience", level=1)
    for e in r.experience:
        p = d.add_paragraph()
        p.add_run(f"{e.title} - {e.company}").bold = True
        p.add_run(f"    {e.start} - {e.end}").italic = True
        for b in e.bullets:
            d.add_paragraph(b, style="List Bullet")
    if r.projects:
        d.add_heading("Projects", level=1)
        for proj in r.projects:
            d.add_paragraph(proj, style="List Bullet")
    if profile.education:
        d.add_heading("Education", level=1)
        for ed in profile.education:
            d.add_paragraph(f"{ed.degree}, {ed.institution} ({ed.year})")
    buf = io.BytesIO()
    d.save(buf)
    return buf.getvalue()


def resume_to_markdown(profile: CandidateProfile, r: TailoredResume) -> str:
    lines = [f"# {profile.name}", f"{profile.location} · {profile.email}", "", "## Summary", r.summary, ""]
    lines += ["## Skills", ", ".join(r.skills), "", "## Experience"]
    for e in r.experience:
        lines += [f"### {e.title} - {e.company}", f"*{e.start} - {e.end}*", *[f"- {b}" for b in e.bullets], ""]
    if r.projects:
        lines += ["## Projects", *[f"- {p}" for p in r.projects], ""]
    if profile.education:
        lines += ["## Education", *[f"- {e.degree}, {e.institution} ({e.year})" for e in profile.education]]
    return "\n".join(lines)
