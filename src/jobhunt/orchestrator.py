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
"""

from __future__ import annotations

import json
import re
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from .agents import matcher, profiler, scout, tailor
from .config import Settings, settings as default_settings
from .llm import LLM, make_llm
from .rag import Retriever, keyword_overlap
from .schemas import ApplicationPack, CandidateProfile, JobPosting, JobRequirements, ScoredJob
from .tracker import Tracker


class JobHuntAssistant:
    def __init__(self, llm: LLM | None = None, cfg: Settings | None = None):
        self.cfg = cfg or default_settings
        self.cfg.ensure_dirs()
        self.llm = llm or make_llm(self.cfg)
        self.tracker = Tracker(self.cfg.db_path)
        self.profile: CandidateProfile | None = None
        self.resume_text: str = ""
        self.retriever: Retriever | None = None
        self._reqs_cache: dict[str, JobRequirements] = {}
        self._load_profile()

    # ---------- profile ----------
    def _load_profile(self) -> None:
        p = self.cfg.profile_path
        if p.exists():
            data = json.loads(p.read_text(encoding="utf-8"))
            self.resume_text = data["resume_text"]
            self.profile = CandidateProfile.model_validate(data["profile"])
            self._build_retriever(data.get("notes", ""))

    def _build_retriever(self, notes: str = "") -> None:
        docs = {"resume": self.resume_text}
        if notes:
            docs["notes"] = notes
        self.retriever = Retriever.from_documents(docs)

    def set_resume(self, resume_text: str, notes: str = "") -> CandidateProfile:
        """Parse a resume, store it, and index it. `notes` = extra stories/projects not on the resume."""
        self.resume_text = resume_text
        self.profile = profiler.build_profile(self.llm, resume_text)
        self._build_retriever(notes)
        self.cfg.profile_path.write_text(
            json.dumps({"resume_text": resume_text, "notes": notes, "profile": self.profile.model_dump()}, indent=2),
            encoding="utf-8",
        )
        return self.profile

    def require_profile(self) -> CandidateProfile:
        if not self.profile or not self.retriever:
            raise RuntimeError("No profile yet - load a resume first.")
        return self.profile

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
        pack = tailor.build_application(self.llm, self.resume_text, profile, job, self.requirements(job),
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
        return out
