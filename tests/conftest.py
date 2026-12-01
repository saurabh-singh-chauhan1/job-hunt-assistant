from __future__ import annotations

from pathlib import Path

import pytest

from jobhunt.config import Settings
from jobhunt.schemas import (
    CandidateProfile,
    CoverLetter,
    Critique,
    CritiqueIssue,
    Education,
    Experience,
    FitAnalysis,
    FitReport,
    InterviewStep,
    InterviewSummary,
    JobRequirements,
    TailoredResume,
)

from jobhunt.agents.emailer import EmailDraft
from jobhunt.storybank import StoryDraft, StoryDrafts

SAMPLES = Path(__file__).parent.parent / "samples"


class FakeLLM:
    """Returns canned objects per schema and records every call."""

    def __init__(self, critic_rejections: int = 0):
        self.calls: list[dict] = []
        self.critic_rejections = critic_rejections
        self.interview_q = 0

    def structured(self, *, system, prompt, schema, effort="medium", max_tokens=16000):
        self.calls.append({"schema": schema.__name__, "prompt": prompt, "effort": effort})
        exp = [Experience(title="Software Engineer II", company="FinLeap Payments", start="Jun 2023", end="Present",
                          bullets=["Built a RAG support assistant with pgvector"])]
        if schema is CandidateProfile:
            return CandidateProfile(name="Priya Sharma", headline="Backend + ML engineer", location="Bengaluru",
                                    email="priya.sharma@example.com", years_experience=4,
                                    skills=["Python", "FastAPI", "PostgreSQL", "Redis", "Docker", "RAG"],
                                    experience=exp, education=[Education(degree="B.Tech", institution="VIT", year="2021")],
                                    projects=["DocChat"], target_roles=["Backend Engineer"])
        if schema is JobRequirements:
            return JobRequirements(seniority="senior", must_have_skills=["Python", "PostgreSQL"],
                                   nice_to_have_skills=["Qdrant"], responsibilities=["Run RAG services"],
                                   min_years_experience=4, keywords=["RAG"])
        if schema is FitAnalysis:
            reqs = self.structured(system=system, prompt=prompt, schema=JobRequirements)
            self.calls.pop()
            return FitAnalysis(requirements=reqs, fit=FitReport(
                score=82 if "Acme" in prompt else 40, verdict="good", matched_skills=["Python"],
                missing_skills=["Qdrant"], strengths=["RAG in prod"], gaps=["No Qdrant"], advice="Apply."))
        if schema is TailoredResume:
            return TailoredResume(summary="s", skills=["Python"], experience=exp, projects=[], keywords_added=["RAG"])
        if schema is CoverLetter:
            return CoverLetter(subject="Application", body="Dear team...")
        if schema is Critique:
            if self.critic_rejections > 0:
                self.critic_rejections -= 1
                return Critique(approved=False, issues=[CritiqueIssue(claim="10 years", problem="exaggerated", fix="4 years")])
            return Critique(approved=True, issues=[])
        if schema is InterviewStep:
            self.interview_q += 1
            return InterviewStep(feedback_on_last_answer="ok" if self.interview_q > 1 else "",
                                 score_for_last_answer=7 if self.interview_q > 1 else 0, model_answer_hint="",
                                 next_question=f"Question {self.interview_q}?", question_type="technical")
        if schema is InterviewSummary:
            return InterviewSummary(overall_score=7, strengths=["clear"], improve=["metrics"], practice_plan=["STAR"])
        if schema is EmailDraft:
            return EmailDraft(subject="Following up on my application", body="Hello,\n...\nPriya Sharma")
        if schema is StoryDrafts:
            return StoryDrafts(stories=[StoryDraft(
                title="RAG support assistant", situation="Support team overloaded at FinLeap",
                task="Reduce tier-1 tickets", action="I built a RAG assistant over 12,000 articles with pgvector",
                result="Deflected 31% of tier-1 tickets", skills=["RAG", "pgvector", "FastAPI"])])
        raise AssertionError(f"unexpected schema {schema}")


@pytest.fixture
def fake_llm():
    return FakeLLM()


@pytest.fixture
def cfg(tmp_path):
    return Settings(provider="anthropic", model="claude-opus-5-5", data_dir=tmp_path, max_llm_matches=2,
                    max_parallel_agents=2, max_revisions=2, retrieval="bm25")


@pytest.fixture
def resume_text():
    return (SAMPLES / "resume.md").read_text(encoding="utf-8")


@pytest.fixture
def jd_text():
    return (SAMPLES / "job_description.txt").read_text(encoding="utf-8")
