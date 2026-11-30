"""Resume Parser agent: raw resume text -> structured CandidateProfile."""

from __future__ import annotations

from ..llm import LLM
from ..schemas import CandidateProfile

SYSTEM = """You are a meticulous resume parser for a job-search assistant.
Extract the candidate's profile from the resume text exactly as written.
Never invent employers, dates, skills, metrics or degrees. If a field is missing, use an empty string or empty list
(years_experience: estimate from the listed roles, 0 if none).
Keep achievement bullets close to verbatim - later agents rely on them as evidence.
For target_roles, suggest 3-5 realistic job titles based on the actual experience."""


def build_profile(llm: LLM, resume_text: str) -> CandidateProfile:
    return llm.structured(
        system=SYSTEM,
        prompt=f"<resume>\n{resume_text}\n</resume>",
        schema=CandidateProfile,
        effort="low",
    )
