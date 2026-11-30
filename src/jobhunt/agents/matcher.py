"""JD Analyst + Fit Scorer agents.

- JD Analyst turns a raw description into JobRequirements.
- Fit Scorer compares those requirements against the candidate's resume evidence
  (pulled by the retriever) and scores the fit.

During search both roles run in ONE call (FitAnalysis) to save API quota; the
JD Analyst also runs on its own when a step needs requirements for an unscored job.
"""

from __future__ import annotations

from ..llm import LLM
from ..rag import Retriever, tokenize
from ..schemas import CandidateProfile, FitAnalysis, FitReport, JobPosting, JobRequirements

JD_SYSTEM = """You analyse job descriptions for a job seeker.
Extract what the employer actually requires, separating hard requirements from nice-to-haves.
Use the employer's own wording for skills so they match ATS keyword filters.
Only list what the posting states or clearly implies."""

FIT_SYSTEM = """You are an honest career coach. First analyse the job description (what the employer actually
requires, separating must-haves from nice-to-haves, using the employer's wording for skills). Then score how well
the candidate fits it.
Base every statement on the candidate profile and resume evidence provided; do not assume skills that are not shown.
Scoring guide: 85-100 strong (meets nearly all must-haves), 70-84 good (minor gaps), 50-69 stretch
(several gaps but transferable experience), below 50 poor.
Transferable skills count partially (e.g. GCP for an AWS role). Be specific and practical in the advice."""


def analyze_job(llm: LLM, job: JobPosting) -> JobRequirements:
    return llm.structured(
        system=JD_SYSTEM,
        prompt=f"<job title='{job.title}' company='{job.company}'>\n{job.description[:15000]}\n</job>",
        schema=JobRequirements,
        effort="low",
    )


def score_fit(
    llm: LLM, profile: CandidateProfile, retriever: Retriever, job: JobPosting, reqs: JobRequirements | None = None
) -> tuple[JobRequirements, FitReport]:
    # Retrieve with the job text itself, so no separate JD-analysis call is needed first.
    query = " ".join(reqs.must_have_skills + reqs.nice_to_have_skills + reqs.keywords) if reqs else \
        " ".join(tokenize(f"{job.title} {' '.join(job.tags)} {job.description[:3000]}"))
    evidence = retriever.context(query, k=6)
    prompt = f"""<job title="{job.title}" company="{job.company}">
{job.description[:12000]}
</job>

<candidate_profile>{profile.model_dump_json(include={"headline", "years_experience", "skills", "target_roles", "education"})}</candidate_profile>

<resume_evidence>
{evidence}
</resume_evidence>

Analyse the job's requirements, then score this candidate's fit."""
    result = llm.structured(system=FIT_SYSTEM, prompt=prompt, schema=FitAnalysis, effort="medium")
    return result.requirements, result.fit
