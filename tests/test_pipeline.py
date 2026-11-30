from __future__ import annotations

from conftest import FakeLLM

from jobhunt.agents import interviewer, scout
from jobhunt.orchestrator import JobHuntAssistant
from jobhunt.parsing import extract_text, html_to_text
from jobhunt.rag import Retriever, keyword_overlap
from jobhunt.schemas import JobRequirements


def test_parsing_and_html(resume_text):
    assert "FinLeap" in extract_text(resume_text.encode(), "resume.md")
    assert html_to_text("<p>Hello&nbsp;<b>world</b></p><ul><li>Python</li></ul>").splitlines() == ["Hello world", "- Python"]


def test_retriever_finds_relevant_chunk(resume_text):
    r = Retriever.from_documents({"resume": resume_text})
    assert "churn" in r.search("scikit-learn churn model AUC", k=1)[0].text


def test_keyword_overlap():
    assert keyword_overlap(["Python", "FastAPI", "Go"], "We use python and fastapi") == 66.7


def test_full_flow(cfg, fake_llm, resume_text, jd_text):
    a = JobHuntAssistant(llm=fake_llm, cfg=cfg)
    a.set_resume(resume_text)
    assert cfg.profile_path.exists()

    # profile is reloaded from disk by a fresh assistant
    assert JobHuntAssistant(llm=fake_llm, cfg=cfg).profile.name == "Priya Sharma"

    jobs = [scout.job_from_text(jd_text, "Senior Backend Engineer", "Acme"),
            scout.job_from_text("Frontend React role", "Frontend Dev", "Other"),
            scout.job_from_text("Barista needed", "Barista", "Cafe")]
    results = a.match_jobs(jobs)
    assert sum(1 for r in results if r.fit) == 2  # only top-N get LLM scoring
    assert results[0].job.title == "Senior Backend Engineer" and results[0].fit.score == 82

    pack, out = a.prepare_application(results[0].job, fit_score=82)
    assert pack.critique.approved and pack.revisions == 0
    assert (out / "resume.md").read_text(encoding="utf-8").startswith("# Priya Sharma")
    assert a.tracker.list()[0]["fit_score"] == 82
    # one combined call per scored job; requirements reused for tailoring, never re-extracted
    assert sum(c["schema"] == "FitAnalysis" for c in fake_llm.calls) == 2
    assert sum(c["schema"] == "JobRequirements" for c in fake_llm.calls) == 0


def test_critic_loop_revises(cfg, resume_text, jd_text):
    llm = FakeLLM(critic_rejections=1)
    a = JobHuntAssistant(llm=llm, cfg=cfg)
    a.set_resume(resume_text)
    pack, _ = a.prepare_application(scout.job_from_text(jd_text))
    assert pack.revisions == 1 and pack.critique.approved
    revision_prompt = [c for c in llm.calls if c["schema"] == "TailoredResume"][-1]["prompt"]
    assert "10 years" in revision_prompt  # critic feedback reached the tailor


def test_tracker_status(cfg, fake_llm):
    a = JobHuntAssistant(llm=fake_llm, cfg=cfg)
    a.tracker.upsert(job_id="j1", title="T", company="C")
    assert a.tracker.set_status("j1", "applied")
    a.tracker.upsert(job_id="j1", title="T", company="C", fit_score=90)  # re-save keeps status
    row = a.tracker.list()[0]
    assert row["status"] == "applied" and row["fit_score"] == 90
    assert a.tracker.stats()["applied"] == 1


def test_interview_session(fake_llm, resume_text, jd_text):
    job = scout.job_from_text(jd_text)
    reqs = fake_llm.structured(system="", prompt="", schema=JobRequirements)
    s = interviewer.InterviewSession(job=job, reqs=reqs, num_questions=2)
    r = Retriever.from_documents({"resume": resume_text})
    assert interviewer.next_step(fake_llm, s, r).next_question == "Question 1?"
    interviewer.next_step(fake_llm, s, r, "my answer 1")
    assert s.turns[0].score == 7
    last = interviewer.next_step(fake_llm, s, r, "my answer 2")
    assert last.next_question == "" and s.finished
    assert interviewer.summarize(fake_llm, s).overall_score == 7
