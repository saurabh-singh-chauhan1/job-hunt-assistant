"""Coordinator: wires the agents into the job-hunt workflow.

    resume ──► Resume Parser ──► profile ─┐
                                          ▼
    query ──► Job Scout ──► keyword pre-filter ──► JD Analyst + Fit Scorer (one call per job, top N)
                                                          │
                       pick a job ◄───────────────────────┘
                           ▼
            Tailor ⇄ Truth Critic  +  Cover Letter ──► saved pack + Tracker
                           ▼
                     Mock Interviewer

    Evidence for every agent = resume + notes + story bank, indexed by the hybrid retriever
    (BM25 + local embeddings). The Storyteller drafts STAR stories from the resume.
"""

from __future__ import annotations

import json
import re
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime
from pathlib import Path

from . import exporters
from .agents import emailer, matcher, profiler, scout, storyteller, tailor
from .config import Settings, settings as default_settings
from .llm import LLM, make_llm
from .rag import Retriever, build_retriever, keyword_overlap
from .schemas import ApplicationPack, CandidateProfile, JobPosting, JobRequirements, ScoredJob
from .storybank import Story, StoryBank, StoryDraft
from .tracker import Tracker


class JobHuntAssistant:
    def __init__(self, llm: LLM | None = None, cfg: Settings | None = None):
        self.cfg = cfg or default_settings
        self.cfg.ensure_dirs()
        self.llm = llm or make_llm(self.cfg)
        self.tracker = Tracker(self.cfg.db_path)
        self.stories = StoryBank(self.cfg.stories_path)
        self.profile: CandidateProfile | None = None
        self.resume_text: str = ""
        self.notes: str = ""
        self.retriever: Retriever | None = None
        self._reqs_cache: dict[str, JobRequirements] = {}
        self._load_profile()

    # ---------- profile ----------
    def _load_profile(self) -> None:
        p = self.cfg.profile_path
        if p.exists():
            data = json.loads(p.read_text(encoding="utf-8"))
            self.resume_text = data["resume_text"]
            self.notes = data.get("notes", "")
            self.profile = CandidateProfile.model_validate(data["profile"])
            self._build_retriever()

    def _build_retriever(self) -> None:
        docs = {"resume": self.resume_text, "notes": self.notes}
        self.retriever = build_retriever(docs, whole=self.stories.documents(), mode=self.cfg.retrieval)

    def facts_text(self) -> str:
        """Everything the candidate has told us is true: resume + notes + story bank.
        The Tailor writes from this and the Truth Critic checks against it."""
        parts = [self.resume_text]
        if self.notes.strip():
            parts.append("ADDITIONAL NOTES FROM THE CANDIDATE:\n" + self.notes.strip())
        stories = self.stories.list()
        if stories:
            parts.append("CANDIDATE'S STORY BANK:\n" + "\n\n".join(s.as_text() for s in stories))
        return "\n\n".join(parts)

    def set_resume(self, resume_text: str, notes: str = "") -> CandidateProfile:
        """Parse a resume, store it, and index it. `notes` = extra stories/projects not on the resume."""
        self.resume_text = resume_text
        self.notes = notes
        self.profile = profiler.build_profile(self.llm, resume_text)
        self._build_retriever()
        self.cfg.profile_path.write_text(
            json.dumps({"resume_text": resume_text, "notes": notes, "profile": self.profile.model_dump()}, indent=2),
            encoding="utf-8",
        )
        return self.profile

    def require_profile(self) -> CandidateProfile:
        if not self.profile or not self.retriever:
            raise RuntimeError("No profile yet - load a resume first.")
        return self.profile

    # ---------- story bank ----------
    def add_story(self, draft: StoryDraft) -> Story:
        story = self.stories.add(draft, source="user")
        self._reindex()
        return story

    def update_story(self, story_id: str, draft: StoryDraft) -> Story:
        story = self.stories.update(story_id, draft)
        self._reindex()
        return story

    def delete_story(self, story_id: str) -> bool:
        ok = self.stories.delete(story_id)
        self._reindex()
        return ok

    def draft_stories(self, count: int = 4) -> list[Story]:
        """Storyteller agent drafts STAR stories from the resume; saved as unreviewed drafts."""
        profile = self.require_profile()
        existing = [s.title for s in self.stories.list()]
        drafts = storyteller.draft_stories(self.llm, self.resume_text, profile, existing, self.notes, count)
        added = [self.stories.add(d, source="ai") for d in drafts]
        self._reindex()
        return added

    def _reindex(self) -> None:
        if self.resume_text:
            self._build_retriever()

    # ---------- search & match ----------
    def requirements(self, job: JobPosting) -> JobRequirements:
        if job.id not in self._reqs_cache:
            self._reqs_cache[job.id] = matcher.analyze_job(self.llm, job)
        return self._reqs_cache[job.id]

    def match_jobs(self, jobs: list[JobPosting], top_n: int | None = None) -> list[ScoredJob]:
        """Rank all jobs by keyword overlap, then run the LLM fit agents on the top N in parallel."""
        profile = self.require_profile()
        top_n = self.cfg.max_llm_matches if top_n is None else top_n
        scored = [
            ScoredJob(job=j, keyword_score=keyword_overlap(profile.skills, f"{j.title} {' '.join(j.tags)} {j.description}"))
            for j in jobs
        ]
        scored.sort(key=lambda s: s.keyword_score, reverse=True)

        def run(s: ScoredJob) -> ScoredJob:
            reqs, fit = matcher.score_fit(self.llm, profile, self.retriever, s.job, self._reqs_cache.get(s.job.id))
            self._reqs_cache[s.job.id] = reqs
            s.fit = fit
            return s

        with ThreadPoolExecutor(max_workers=self.cfg.max_parallel_agents) as pool:
            list(pool.map(run, scored[:top_n]))
        scored.sort(key=lambda s: s.best_score, reverse=True)
        return scored

    def search(self, query: str | None = None, location: str = "", sources: list[str] | None = None,
               top_n: int | None = None) -> list[ScoredJob]:
        profile = self.require_profile()
        query = query or (profile.target_roles[0] if profile.target_roles else profile.headline)
        return self.match_jobs(scout.search_jobs(query, location, sources), top_n)

    # ---------- apply ----------
    def prepare_application(self, job: JobPosting, fit_score: int | None = None,
                            progress=None) -> tuple[ApplicationPack, Path]:
        profile = self.require_profile()
        pack = tailor.build_application(self.llm, self.facts_text(), profile, job, self.requirements(job),
                                       max_revisions=self.cfg.max_revisions, progress=progress)
        out = self._save_pack(profile, pack)
        self.tracker.upsert(job_id=job.id, title=job.title, company=job.company, url=job.url, source=job.source,
                            fit_score=fit_score, pack_dir=str(out))
        return pack, out

    def _save_pack(self, profile: CandidateProfile, pack: ApplicationPack) -> Path:
        slug = re.sub(r"[^a-z0-9]+", "-", f"{pack.job.company}-{pack.job.title}".lower()).strip("-")[:60]
        out = self.cfg.outputs_dir / slug
        out.mkdir(parents=True, exist_ok=True)
        (out / "resume.md").write_text(tailor.resume_to_markdown(profile, pack.resume), encoding="utf-8")
        (out / "cover_letter.md").write_text(f"**{pack.cover_letter.subject}**\n\n{pack.cover_letter.body}\n", encoding="utf-8")
        (out / "pack.json").write_text(pack.model_dump_json(indent=2), encoding="utf-8")
        (out / "resume.pdf").write_bytes(exporters.resume_to_pdf(profile, pack.resume))
        (out / "cover_letter.pdf").write_bytes(exporters.cover_letter_to_pdf(profile, pack.cover_letter, pack.job.company))
        return out

    # ---------- follow-ups, emails, calendar ----------
    def load_pack(self, job_id: str) -> ApplicationPack | None:
        row = self.tracker.get(job_id)
        if row and row.get("pack_dir") and (Path(row["pack_dir"]) / "pack.json").exists():
            return ApplicationPack.model_validate_json((Path(row["pack_dir"]) / "pack.json").read_text(encoding="utf-8"))
        return None

    def draft_email(self, job_id: str, kind: str, notes: str = "") -> emailer.EmailDraft:
        """Email Writer agent, using the tracked application (role, contact, tailored summary)."""
        profile = self.require_profile()
        row = self.tracker.get(job_id)
        if not row:
            raise ValueError(f"No tracked application {job_id}")
        pack = self.load_pack(job_id)
        fit = pack.resume.summary if pack else ""
        return emailer.draft_email(self.llm, kind, profile, row["title"], row["company"],
                                   row.get("contact_name") or "", notes or row.get("notes") or "", fit)

    def interview_event(self, job_id: str) -> dict:
        """Title/start/details/location for calendar links; raises if no interview is scheduled."""
        row = self.tracker.get(job_id)
        if not row or not row.get("interview_at"):
            raise ValueError("No interview time saved for this application.")
        start = datetime.fromisoformat(row["interview_at"])
        details = (f"Interview for {row['title']} at {row['company']}."
                   + (f"\nContact: {row['contact_name']} {row.get('contact_email') or ''}" if row.get("contact_name") else "")
                   + (f"\nPosting: {row['url']}" if row.get("url") else "")
                   + "\nPrepare: Job Hunt Assistant > Mock interview")
        return {"title": f"Interview: {row['title']} @ {row['company']}", "start": start,
                "details": details, "location": row.get("interview_where") or ""}
