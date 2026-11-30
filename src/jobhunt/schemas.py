"""Typed data passed between agents. The LLM-facing models double as structured-output schemas."""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field


# ---------- Candidate ----------
class Experience(BaseModel):
    title: str
    company: str
    start: str = Field(description="Start date as written, e.g. 'Jan 2022'")
    end: str = Field(description="End date as written, or 'Present'")
    bullets: list[str] = Field(description="Achievement bullets, copied close to verbatim")


class Education(BaseModel):
    degree: str
    institution: str
    year: str


class CandidateProfile(BaseModel):
    name: str
    headline: str = Field(description="One-line professional summary")
    location: str
    email: str
    years_experience: float
    skills: list[str] = Field(description="Hard skills, tools, languages, frameworks")
    experience: list[Experience]
    education: list[Education]
    projects: list[str] = Field(description="One line per project: name - what it does - tech")
    target_roles: list[str] = Field(description="Roles this person is a good fit for")


# ---------- Jobs ----------
class JobPosting(BaseModel):
    id: str
    source: str
    title: str
    company: str
    location: str = ""
    url: str = ""
    description: str = ""
    tags: list[str] = []


class JobRequirements(BaseModel):
    """Structured view of a job description, extracted by the JD Analyst."""

    seniority: Literal["intern", "junior", "mid", "senior", "lead", "unknown"]
    must_have_skills: list[str]
    nice_to_have_skills: list[str]
    responsibilities: list[str]
    min_years_experience: float = Field(description="0 if not stated")
    keywords: list[str] = Field(description="ATS keywords a resume should contain")


# ---------- Matching ----------
class FitReport(BaseModel):
    score: int = Field(description="Overall fit 0-100")
    verdict: Literal["strong", "good", "stretch", "poor"]
    matched_skills: list[str]
    missing_skills: list[str]
    strengths: list[str] = Field(description="Specific evidence from the resume that fits this job")
    gaps: list[str] = Field(description="What the candidate lacks, and how serious it is")
    advice: str = Field(description="Short advice on whether and how to apply")


class FitAnalysis(BaseModel):
    """JD analysis + fit score in one call (halves API usage during search)."""

    requirements: JobRequirements
    fit: FitReport


class ScoredJob(BaseModel):
    job: JobPosting
    keyword_score: float
    fit: FitReport | None = None

    @property
    def best_score(self) -> float:
        return float(self.fit.score) if self.fit else self.keyword_score


# ---------- Tailoring ----------
class TailoredResume(BaseModel):
    summary: str = Field(description="3-4 line summary aimed at this job")
    skills: list[str] = Field(description="Skills ordered by relevance to the job; only skills the candidate has")
    experience: list[Experience] = Field(description="Same roles, bullets rewritten and reordered for this job")
    projects: list[str]
    keywords_added: list[str] = Field(description="Job keywords now present in the resume")


class CoverLetter(BaseModel):
    subject: str
    body: str = Field(description="The full letter, 250-350 words, plain text paragraphs")


class CritiqueIssue(BaseModel):
    claim: str = Field(description="The exact text that is a problem")
    problem: Literal["unsupported", "exaggerated", "irrelevant", "other"]
    fix: str


class Critique(BaseModel):
    approved: bool = Field(description="True only if every claim is backed by the original resume")
    issues: list[CritiqueIssue]


class ApplicationPack(BaseModel):
    job: JobPosting
    resume: TailoredResume
    cover_letter: CoverLetter
    critique: Critique
    revisions: int


# ---------- Interview ----------
class InterviewTurn(BaseModel):
    question: str
    answer: str = ""
    score: int | None = None
    feedback: str = ""


class InterviewStep(BaseModel):
    feedback_on_last_answer: str = Field(description="Empty string if there was no previous answer")
    score_for_last_answer: int = Field(description="1-10, or 0 if there was no previous answer")
    model_answer_hint: str = Field(description="What a strong answer would include; empty if no previous answer")
    next_question: str = Field(description="The next interview question; empty string if the interview is over")
    question_type: Literal["behavioral", "technical", "system_design", "role_fit", "none"]


class InterviewSummary(BaseModel):
    overall_score: int = Field(description="1-10")
    strengths: list[str]
    improve: list[str]
    practice_plan: list[str] = Field(description="Concrete next steps to prepare")
