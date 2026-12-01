"""Phase 3: PDF export, Email Writer, Gmail/Calendar links, tracker reminders."""

from __future__ import annotations

import io
from datetime import date, datetime
from urllib.parse import parse_qs, urlparse

import pytest
from pypdf import PdfReader

from conftest import FakeLLM
from jobhunt import exporters, integrations
from jobhunt.agents import scout
from jobhunt.orchestrator import JobHuntAssistant
from jobhunt.tracker import Tracker


@pytest.fixture
def applied(cfg, resume_text, jd_text):
    llm = FakeLLM()
    a = JobHuntAssistant(llm=llm, cfg=cfg)
    a.set_resume(resume_text)
    job = scout.job_from_text(jd_text, "Senior Backend Engineer", "Acme Cloud")
    pack, out = a.prepare_application(job, fit_score=82)
    return a, llm, job, pack, out


def test_pack_includes_pdfs_with_real_text(applied):
    a, _, _, pack, out = applied
    for name in ("resume.pdf", "cover_letter.pdf"):
        assert (out / name).read_bytes().startswith(b"%PDF")
    text = PdfReader(out / "resume.pdf").pages[0].extract_text()
    assert "Priya Sharma" in text and "FinLeap Payments" in text  # ATS-readable text, not an image


def test_pdf_without_unicode_font_replaces_symbols(monkeypatch, applied):
    a, _, _, pack, _ = applied
    monkeypatch.setattr(exporters, "FONT_CANDIDATES", [])
    resume = pack.resume.model_copy(update={"summary": "Saved ₹12 lakh — “fast” → done"})
    text = PdfReader(io.BytesIO(exporters.resume_to_pdf(a.profile, resume))).pages[0].extract_text()
    assert "Rs. 12 lakh" in text and '"fast"' in text


def test_follow_up_reminder_lifecycle(tmp_path):
    t = Tracker(tmp_path / "t.db")
    t.upsert(job_id="j1", title="ML Engineer", company="Acme")
    t.set_status("j1", "applied", today=date(2026, 12, 1))
    row = t.get("j1")
    assert row["applied_on"] == "2026-12-01" and row["follow_up_on"] == "2026-12-08"
    assert t.due_follow_ups(date(2026, 12, 7)) == []
    assert [r["job_id"] for r in t.due_follow_ups(date(2026, 12, 8))] == ["j1"]
    t.set_status("j1", "rejected")
    assert t.get("j1")["follow_up_on"] is None and t.due_follow_ups(date(2027, 1, 1)) == []
    with pytest.raises(ValueError):
        t.update("j1", status="hacked")


def test_tracker_migrates_old_database(tmp_path):
    import sqlite3

    db = tmp_path / "old.db"
    with sqlite3.connect(db) as c:  # Phase 1 schema, no new columns
        c.execute("CREATE TABLE applications (job_id TEXT PRIMARY KEY, title TEXT NOT NULL, company TEXT NOT NULL, "
                  "url TEXT, source TEXT, status TEXT NOT NULL DEFAULT 'saved', fit_score INTEGER, notes TEXT DEFAULT '', "
                  "pack_dir TEXT, created_at TEXT NOT NULL, updated_at TEXT NOT NULL)")
        c.execute("INSERT INTO applications VALUES ('old','T','C','','','applied',70,'',NULL,'x','x')")
    t = Tracker(db)
    assert t.update("old", interview_at="2026-12-05T15:30") and t.get("old")["title"] == "T"


def test_email_writer_uses_tracked_application(applied):
    a, llm, job, _, _ = applied
    a.tracker.update(job.id, contact_name="Rahul", contact_email="rahul@acme.example")
    draft = a.draft_email(job.id, "thank_you", "we discussed pgvector")
    assert draft.subject
    prompt = llm.calls[-1]["prompt"]
    assert "Senior Backend Engineer at Acme Cloud" in prompt and "Rahul" in prompt and "pgvector" in prompt
    with pytest.raises(ValueError):
        a.draft_email(job.id, "angry_rant")


def test_gmail_and_calendar_links():
    g = urlparse(integrations.gmail_compose_url("hr@acme.example", "Hello & thanks", "Line 1\nLine 2"))
    q = parse_qs(g.query)
    assert g.netloc == "mail.google.com" and q["to"] == ["hr@acme.example"] and q["su"] == ["Hello & thanks"]
    assert q["body"] == ["Line 1\nLine 2"]
    start = datetime(2026, 12, 5, 15, 30)  # 15:30 IST = 10:00 UTC
    cal = parse_qs(urlparse(integrations.google_calendar_url("Interview", start, 45)).query)
    assert cal["dates"] == ["20261205T100000Z/20261205T104500Z"] and cal["action"] == ["TEMPLATE"]
    ics = integrations.make_ics("Interview: ML, Acme", start, 60, "Line1\nLine2")
    assert "DTSTART:20261205T100000Z" in ics and "SUMMARY:Interview: ML\\, Acme" in ics
    assert "DESCRIPTION:Line1\\nLine2" in ics and "TRIGGER:-PT60M" in ics and ics.endswith("\r\n")


def test_interview_event_from_tracker(applied):
    a, _, job, _, _ = applied
    with pytest.raises(ValueError):
        a.interview_event(job.id)
    a.tracker.update(job.id, interview_at="2026-12-05T15:30", interview_where="https://meet.google.com/abc")
    ev = a.interview_event(job.id)
    assert ev["start"] == datetime(2026, 12, 5, 15, 30) and ev["location"].startswith("https://meet")
    assert "Acme Cloud" in ev["title"]
