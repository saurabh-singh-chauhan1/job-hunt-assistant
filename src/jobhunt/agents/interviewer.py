"""Mock Interviewer + Coach.

Each step is one stateless structured call: the agent sees the job, the
candidate's evidence and the transcript so far, then grades the last answer and
asks the next question. Stateless steps make sessions easy to save and resume.
"""

from __future__ import annotations

from dataclasses import dataclass, field

from ..llm import LLM
from ..rag import Retriever
from ..schemas import InterviewStep, InterviewSummary, InterviewTurn, JobPosting, JobRequirements

INTERVIEWER_SYSTEM = """You are an experienced interviewer for the role described, running a realistic mock interview.
- Ask one question at a time. Mix behavioral, technical and role-fit questions that match the job's requirements
  and seniority, and probe the candidate's actual resume experience.
- Follow up on vague answers before moving on.
- Grade each answer 1-10: structure (STAR for behavioral), specificity, technical correctness, relevance.
  Feedback is 2-4 direct sentences: what worked and what to change.
- The candidate excerpts may include STAR stories from their story bank (sources starting with "story:").
  Ask questions those stories can answer, and in model_answer_hint point to the story that fits best
  ("Use your story '<title>': ...").
- When the planned number of questions has been asked and answered, return an empty next_question and
  question_type "none"."""

SUMMARY_SYSTEM = """You are an interview coach. Summarise the mock interview: honest overall score, strengths,
what to improve, and a concrete practice plan tied to this job."""


@dataclass
class InterviewSession:
    job: JobPosting
    reqs: JobRequirements
    num_questions: int = 5
    turns: list[InterviewTurn] = field(default_factory=list)

    @property
    def finished(self) -> bool:
        return bool(self.turns) and not self.turns[-1].question

    def transcript(self) -> str:
        out = []
        for i, t in enumerate(self.turns, 1):
            if t.question:
                out.append(f"Q{i}: {t.question}")
            if t.answer:
                out.append(f"A{i}: {t.answer}")
        return "\n".join(out) or "(interview not started)"


def next_step(llm: LLM, session: InterviewSession, retriever: Retriever, answer: str | None = None) -> InterviewStep:
    """Record `answer` to the current question (if any), get feedback and the next question."""
    if answer is not None and session.turns:
        session.turns[-1].answer = answer
    asked = sum(1 for t in session.turns if t.question)
    evidence = retriever.context(" ".join(session.reqs.must_have_skills + session.reqs.responsibilities), k=6)
    prompt = f"""<job title="{session.job.title}" company="{session.job.company}">
<requirements>{session.reqs.model_dump_json()}</requirements>
</job>
<candidate_resume_excerpts>
{evidence}
</candidate_resume_excerpts>
<plan>{session.num_questions} questions total; {asked} asked so far.</plan>
<transcript>
{session.transcript()}
</transcript>

{"Grade the last answer, then ask the next question." if asked else "Open the interview with the first question."}"""
    step = llm.structured(system=INTERVIEWER_SYSTEM, prompt=prompt, schema=InterviewStep, effort="medium")
    if answer is not None and session.turns:
        session.turns[-1].score = step.score_for_last_answer or None
        session.turns[-1].feedback = step.feedback_on_last_answer
    if asked >= session.num_questions:
        step.next_question = ""
    session.turns.append(InterviewTurn(question=step.next_question))
    return step


def summarize(llm: LLM, session: InterviewSession) -> InterviewSummary:
    graded = "\n".join(
        f"Q: {t.question}\nA: {t.answer}\nScore: {t.score}\nFeedback: {t.feedback}" for t in session.turns if t.answer
    )
    prompt = f"<job title='{session.job.title}' company='{session.job.company}'/>\n<graded_transcript>\n{graded}\n</graded_transcript>"
    return llm.structured(system=SUMMARY_SYSTEM, prompt=prompt, schema=InterviewSummary, effort="medium")
