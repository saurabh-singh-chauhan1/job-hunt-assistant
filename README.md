# 🧭 Multi-Agent Job Hunt Assistant

Finds jobs, scores how well you fit each one, tailors your resume and cover letter (with a fact-checking critic),
runs mock interviews and tracks your applications.

## Agents

| Agent | Job |
|---|---|
| **Resume Parser** (`agents/profiler.py`) | Resume text → structured `CandidateProfile` |
| **Job Scout** (`agents/scout.py`) | Searches Indian jobs on Adzuna India and JSearch (Google for Jobs: Naukri, LinkedIn, Indeed…), or takes an uploaded (PDF/Word/TXT) or pasted JD |
| **JD Analyst + Fit Scorer** (`agents/matcher.py`) | One call per job: requirements + ATS keywords, then a 0-100 fit score with gaps and advice, using RAG over your resume |
| **Resume Tailor** (`agents/tailor.py`) | Rewrites and reorders bullets for the job, using only your real facts |
| **Cover Letter Writer** (`agents/tailor.py`) | 250-350 word letter tied to the job's needs |
| **Truth Critic** (`agents/tailor.py`) | Fact-checks both against the original resume; loops back to the writers until approved |
| **Mock Interviewer + Coach** (`agents/interviewer.py`) | Asks questions one at a time, grades each answer, writes a practice plan |
| **Tracker** (`tracker.py`) | SQLite pipeline: saved → applied → interviewing → offer/rejected |

The **Coordinator** (`orchestrator.py`) wires them together:

```
resume ─► Resume Parser ─► profile + BM25 index of your resume
query  ─► Job Scout ─► keyword pre-filter (all jobs) ─► JD Analyst + Fit Scorer (top N, in parallel)
pick a job ─► Tailor ⇄ Truth Critic + Cover Letter ─► data/outputs/<job>/ + Tracker
          └─► Mock Interviewer
```

### Design choices
- **Two providers behind one interface** (`llm.py`): **Google Gemini (free tier, default)** or **Claude**. Every agent returns **structured output** (Pydantic schemas in `schemas.py`) so agents pass typed data instead of parsing text.
- **Right model per task**: on Gemini, light steps (parsing, scoring, interviews) use `gemini-3.5-flash-lite` and writing and fact-checking use `gemini-3.6-flash`, so each model's separate free quota is used where it matters.
- **Free-tier friendly**: thinking is capped at `low` and the smart model is `gemini-3.6-flash` (a fact-check took 281 s on 3.8-flash vs 12 s on 3.6-flash), an overloaded or slow model falls back to the other model, every response is cached on disk (re-runs are free), requests are throttled per minute, a per-minute 429 is retried, a used-up daily quota stops with a clear message, and `jobhunt usage` shows today's calls.
- **Grounding**: the Fit Scorer and Interviewer get the most relevant resume chunks through BM25 retrieval (`rag.py`), and the Truth Critic blocks invented claims.
- **Cost control**: every job gets a free keyword score; only the top N (default 3 on Gemini, 8 on Claude) get the LLM analysis. System prompts are prompt-cached.
- **Safety net**: refusals / safety blocks, output-limit cut-offs and API errors are all turned into readable errors (Claude also uses server-side fallbacks).

## Job sources (India)
| Source | What you get | Key (free plan) |
|---|---|---|
| **JSearch** | Google for Jobs listings, including jobs posted on **Naukri, LinkedIn, Indeed, Foundit**, with full descriptions | `RAPIDAPI_KEY` from rapidapi.com (subscribe to JSearch "Basic") |
| **Adzuna India** | adzuna.in listings with salary ranges; descriptions are snippets only | `ADZUNA_APP_ID` + `ADZUNA_APP_KEY` from developer.adzuna.com |
| **Your own JD** | Upload a PDF/Word/TXT file or paste text from any site (Naukri, company careers pages…) | none |

Naukri has no public API and blocks automated access, so it isn't scraped directly. Its jobs come through JSearch, or you can upload or paste a specific posting.

## Notes
- Your resume and profile stay local in `data/`; only the text the agents need is sent to the AI provider.
- On Gemini's free tier, Google may use what you send (including your resume) to improve its products.

## Roadmap
- [x] **Phase 1:** core agents, BM25 RAG, CLI, Streamlit UI, tracker, tests
- [x] Indian job sources (Adzuna India, JSearch), JD upload (PDF/Word), Word resume export, Gemini free-tier support
- [ ] **Phase 2:** embedding retrieval (Chroma/pgvector) over resume + a "story bank"
- [ ] **Phase 3:** PDF export; follow-up email drafts; Gmail/Calendar hooks for interview scheduling
- [ ] **Phase 4:** voice mock interviews (Whisper/TTS); an eval set for fit scoring and fact-checking accuracy
