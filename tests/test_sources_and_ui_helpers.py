"""Job sources (mocked HTTP), JD upload, tailoring progress, DOCX export, Gemini thinking fallback."""

from __future__ import annotations

import io
from types import SimpleNamespace

import docx
import pytest
from google.genai import errors

from conftest import FakeLLM
from jobhunt.agents import scout, tailor
from jobhunt.config import Settings
from jobhunt.llm import GeminiLLM
from jobhunt.orchestrator import JobHuntAssistant
from jobhunt.schemas import FitReport

ADZUNA = {"results": [{"id": "123", "title": "<strong>Python</strong> Developer", "company": {"display_name": "Infosys"},
                       "location": {"display_name": "Bengaluru, Karnataka"}, "description": "Build APIs...",
                       "redirect_url": "https://adzuna.in/x", "salary_min": 1200000, "salary_max": 1800000,
                       "category": {"label": "IT Jobs"}}]}
JSEARCH = {"data": [{"job_id": "abc", "job_title": "Backend Engineer", "employer_name": "Razorpay",
                     "job_publisher": "Naukri.com", "job_apply_link": "https://naukri.com/y",
                     "job_description": "Full description here", "job_city": "Bengaluru", "job_state": "KA",
                     "job_is_remote": False, "job_employment_type": "FULLTIME"},
                    {"job_id": "dup", "job_title": "Python Developer", "employer_name": "Infosys",
                     "job_publisher": "LinkedIn", "job_description": "same job cross-posted"}]}


@pytest.fixture
def boards(monkeypatch):
    seen = []

    def fake_get(url, params=None, headers=None):
        seen.append((url, params, headers))
        return ADZUNA if "adzuna" in url else JSEARCH

    monkeypatch.setattr(scout, "_get_json", fake_get)
    for k in ("ADZUNA_APP_ID", "ADZUNA_APP_KEY", "RAPIDAPI_KEY"):
        monkeypatch.setenv(k, "test")
    return seen


def test_india_sources_parse_and_dedupe(boards):
    jobs = scout.search_jobs("python", "Bengaluru")
    by_id = {j.id: j for j in jobs}
    assert set(by_id) == {"adzuna-123", "jsearch-abc"}  # cross-posted Infosys job kept once
    az = by_id["adzuna-123"]
    assert az.title == "Python Developer" and az.company == "Infosys" and "₹12,00,000" not in az.tags[1]
    assert az.tags[1].startswith("₹1,200,000")
    js = by_id["jsearch-abc"]
    assert js.source == "Naukri.com" and js.location == "Bengaluru, KA" and js.description == "Full description here"
    adz_url, adz_params, _ = boards[0]
    assert "/jobs/in/search/" in adz_url and adz_params["where"] == "Bengaluru"
    assert boards[1][1]["query"] == "python in Bengaluru" and boards[1][1]["country"] == "in"


def test_no_keys_gives_clear_error(monkeypatch):
    for k in ("ADZUNA_APP_ID", "ADZUNA_APP_KEY", "RAPIDAPI_KEY"):
        monkeypatch.delenv(k, raising=False)
    assert scout.configured_sources() == []
    with pytest.raises(scout.JobSourceError, match="No job board API keys"):
        scout.search_jobs("python")


def test_jd_upload_docx_and_txt(jd_text):
    d = docx.Document()
    for line in jd_text.splitlines():
        d.add_paragraph(line)
    buf = io.BytesIO()
    d.save(buf)
    job = scout.job_from_file(buf.getvalue(), "acme_backend.docx", company="Acme")
    assert "pgvector" in job.description and job.title == "acme_backend" and job.company == "Acme"
    assert scout.job_from_file(jd_text.encode(), "jd.txt").description.startswith("Senior Backend")
    with pytest.raises(ValueError):
        scout.job_from_file(b"tiny", "jd.txt")


def test_tailoring_reports_progress_and_exports_docx(cfg, resume_text, jd_text):
    llm = FakeLLM(critic_rejections=1)
    a = JobHuntAssistant(llm=llm, cfg=cfg)
    a.set_resume(resume_text)
    steps = []
    pack, _ = a.prepare_application(scout.job_from_text(jd_text), progress=steps.append)
    assert steps[0].startswith("Tailoring") and any("revision 1" in s for s in steps) and steps[-1] == "Done."
    doc = docx.Document(io.BytesIO(tailor.resume_to_docx(a.profile, pack.resume)))
    text = "\n".join(p.text for p in doc.paragraphs)
    assert "Priya Sharma" in text and "FinLeap Payments" in text


def test_gemini_thinking_level_and_fallback(tmp_path):
    ok = SimpleNamespace(text='{"score": 70, "verdict": "good", "matched_skills": [], "missing_skills": [], '
                              '"strengths": [], "gaps": [], "advice": "a"}',
                         parsed=None, prompt_feedback=None, candidates=[SimpleNamespace(finish_reason="STOP")])
    bad = errors.ClientError(400, {"error": {"code": 400, "status": "INVALID_ARGUMENT",
                                             "message": "Thinking level is not supported for this model."}})
    calls = []

    def gen(*, model, contents, config):
        calls.append(config.thinking_config)
        if len(calls) == 1:
            raise bad
        return ok

    cfg = Settings(provider="gemini", data_dir=tmp_path, gemini_rpm=0, gemini_thinking="low")
    llm = GeminiLLM(cfg, client=SimpleNamespace(models=SimpleNamespace(generate_content=gen)))
    assert llm.structured(system="s", prompt="p", schema=FitReport).score == 70
    assert str(calls[0].thinking_level).endswith("LOW") and calls[1] is None  # retried without thinking config
