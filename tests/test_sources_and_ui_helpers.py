"""Job sources (mocked HTTP), JD upload, tailoring progress, DOCX export, Gemini thinking fallback."""

from __future__ import annotations

import io
import json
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
    for k in ("GEMINI_API_KEY", "GOOGLE_API_KEY"):  # keep the Google Search source (real API) out of these tests
        monkeypatch.delenv(k, raising=False)
    return seen


def test_india_sources_parse_and_dedupe(boards):
    jobs = scout.search_jobs("python", "Bengaluru", sources=["adzuna", "jsearch"])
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


def test_default_sources_need_no_keys(monkeypatch):
    for k in ("ADZUNA_APP_ID", "ADZUNA_APP_KEY", "RAPIDAPI_KEY", "JOBHUNT_GOOGLE_SEARCH"):
        monkeypatch.delenv(k, raising=False)
    monkeypatch.setenv("GEMINI_API_KEY", "x")
    assert scout.configured_sources() == ["himalayas", "jobicy"]  # Google search is opt-in (no free quota)
    monkeypatch.setenv("JOBHUNT_GOOGLE_SEARCH", "1")
    assert "google" in scout.configured_sources()


def test_himalayas_keeps_india_and_worldwide_only(monkeypatch):
    data = {"jobs": [
        {"title": "ML Engineer", "companyName": "Aidaptive", "locationRestrictions": ["India"], "guid": "1",
         "applicationLink": "https://himalayas.app/a", "description": "<p>Build models</p>", "employmentType": "Full Time"},
        {"title": "Data Scientist", "companyName": "Anywhere Inc", "locationRestrictions": [], "guid": "2",
         "applicationLink": "https://himalayas.app/b", "excerpt": "Remote anywhere"},
        {"title": "US Only Role", "companyName": "X", "locationRestrictions": ["United States"], "guid": "3"},
    ]}
    seen = {}
    monkeypatch.setattr(scout, "_get_json", lambda url, params=None, headers=None: seen.update(params) or data)
    jobs = scout.search_himalayas("machine learning")
    assert [j.company for j in jobs] == ["Aidaptive", "Anywhere Inc"]
    assert jobs[0].location == "Remote · India" and jobs[0].description == "Build models"
    assert seen == {"q": "machine learning", "country": "India"}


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


def test_google_search_keeps_only_grounded_jobs(monkeypatch):
    """Jobs whose site wasn't in Google's results are dropped; fake URLs on real sites are replaced."""
    reply = json.dumps([
        {"title": "ML Engineer", "company": "Swiggy", "location": "Bengaluru", "url": "https://www.naukri.com/job-1",
         "site": "naukri.com", "posted": "3 days ago", "summary": "Build ranking models."},
        {"title": "Data Scientist", "company": "Ghost Corp", "url": "https://fakejobs.example/2", "site": "fakejobs.example"},
        {"title": "AI Engineer", "company": "Zoho", "url": "https://made-up.linkedin.com/x", "site": "linkedin.com"},
    ])
    sources = [{"domain": "naukri.com", "title": "naukri.com", "uri": "https://grounding/1"},
               {"domain": "linkedin.com", "title": "linkedin.com", "uri": "https://grounding/2"}]
    monkeypatch.setattr("jobhunt.llm.GeminiLLM.search_web", lambda self, system, prompt: (f"Here:\n{reply}", sources))
    monkeypatch.setattr("jobhunt.llm.GeminiLLM.__init__", lambda self, *a, **k: None)
    jobs = scout.search_google("ml engineer", "Bengaluru")
    assert [j.company for j in jobs] == ["Swiggy", "Zoho"]  # Ghost Corp dropped
    assert jobs[0].url == "https://www.naukri.com/job-1" and jobs[0].source == "naukri.com"
    assert jobs[1].url.endswith("made-up.linkedin.com/x")  # subdomain of a grounded site is kept


def test_google_search_without_sources_fails_safely(monkeypatch):
    monkeypatch.setattr("jobhunt.llm.GeminiLLM.search_web", lambda self, system, prompt: ('[{"title": "x"}]', []))
    monkeypatch.setattr("jobhunt.llm.GeminiLLM.__init__", lambda self, *a, **k: None)
    with pytest.raises(scout.JobSourceError, match="no verifiable sources"):
        scout.search_google("anything")


def test_site_search_links():
    links = {l["site"]: l["url"] for l in scout.site_search_links("Machine Learning Engineer", "Bengaluru", 0, 7)}
    assert set(links) == {"Naukri", "LinkedIn", "Indeed", "Foundit", "Internshala", "Google Jobs"}
    assert links["Naukri"].startswith("https://www.naukri.com/machine-learning-engineer-jobs-in-bengaluru?")
    assert "experience=0" in links["Naukri"] and "jobAge=7" in links["Naukri"]
    assert "keywords=Machine+Learning+Engineer" in links["LinkedIn"] and "f_TPR=r604800" in links["LinkedIn"]
    assert "fromage=7" in links["Indeed"]
    no_city = {l["site"]: l["url"] for l in scout.site_search_links("Data Scientist")}
    assert no_city["Naukri"].startswith("https://www.naukri.com/data-scientist-jobs?")
    assert "location=India" in no_city["LinkedIn"]
