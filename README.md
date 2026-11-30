# 🧭 Multi-Agent Job Hunt Assistant

Finds jobs, scores how well you fit each one, tailors your resume and cover letter (with a fact-checking critic),
runs mock interviews and tracks your applications.

## Agents

| Agent | Job | Effort |
|---|---|---|
| **Resume Parser** (`agents/profiler.py`) | Resume text → structured `CandidateProfile` | low |
| **Job Scout** (`agents/scout.py`) | Searches Indian jobs on Adzuna India and JSearch (Google for Jobs: Naukri, LinkedIn, Indeed…), or takes an uploaded (PDF/Word/TXT) or pasted JD | – |
| **JD Analyst + Fit Scorer** (`agents/matcher.py`) | One call per job: requirements + ATS keywords, then a 0-100 fit score with gaps and advice, using RAG over your resume | medium |
| **Resume Tailor** (`agents/tailor.py`) | Rewrites and reorders bullets for the job, using only your real facts | high |
| **Cover Letter Writer** (`agents/tailor.py`) | 250-350 word letter tied to the job's needs | medium |
| **Truth Critic** (`agents/tailor.py`) | Fact-checks both against the original resume; loops back to the writers until approved | high |
| **Mock Interviewer + Coach** (`agents/interviewer.py`) | Asks questions one at a time, grades each answer, writes a practice plan | medium |
| **Tracker** (`tracker.py`) | SQLite pipeline: saved → applied → interviewing → offer/rejected | – |

The **Coordinator** (`orchestrator.py`) wires them together:

```
resume ─► Resume Parser ─► profile + BM25 index of your resume
query  ─► Job Scout ─► keyword pre-filter (all jobs) ─► JD Analyst + Fit Scorer (top N, in parallel)
pick a job ─► Tailor ⇄ Truth Critic + Cover Letter ─► data/outputs/<job>/ + Tracker
          └─► Mock Interviewer
```

### Design choices
- **Two providers behind one interface** (`llm.py`): **Google Gemini (free tier, default)** or **Claude**. Every agent returns **structured output** (Pydantic schemas in `schemas.py`) so agents pass typed data instead of parsing text.
- **Effort per agent**: cheap extraction runs at `low`/`medium`, writing and fact-checking at `high`. On Gemini that picks the model: `gemini-3.5-flash-lite` for light steps, `gemini-3.6-flash` for heavy ones, so each model's separate free quota is used where it matters.
- **Free-tier friendly**: thinking is capped at `low` and the smart model is `gemini-3.6-flash` (a fact-check took 281 s on 3.8-flash vs 12 s on 3.6-flash), an overloaded or slow model falls back to the other model, every response is cached on disk (re-runs are free), requests are throttled per minute, a per-minute 429 is retried, a used-up daily quota stops with a clear message, and `jobhunt usage` shows today's calls.
- **Grounding**: the Fit Scorer and Interviewer get the most relevant resume chunks through BM25 retrieval (`rag.py`), and the Truth Critic blocks invented claims.
- **Cost control**: every job gets a free keyword score; only the top N (default 8) get the LLM analysis. System prompts are prompt-cached.
- **Safety net**: refusals / safety blocks, output-limit cut-offs and API errors are all turned into readable errors (Claude also uses server-side fallbacks).

## Setup

```bash
cd job-hunt-assistant
uv sync
Copy-Item .env.example .env   # PowerShell  (macOS/Linux: cp .env.example .env)
```
Then open `.env` and set **one** key:
- **Free:** `GEMINI_API_KEY` from https://aistudio.google.com/apikey (no card needed)
- **Paid:** `ANTHROPIC_API_KEY` from https://platform.claude.com/

## Free-tier budget (Gemini)
Google doesn't publish fixed free limits, changes them often, and gives each model its own daily quota.
Check yours in AI Studio. Roughly what each command costs:

| Command | API calls | Model |
|---|---|---|
| `profile` | 1 | fast |
| `search` / `match` | 1 per AI-scored job (default 3) | fast |
| `apply` | 3 + 3 per revision (default max 1) → 3-6; about 1 minute | smart (letter: fast) |
| `interview` (5 questions) | about 7 | fast |
| any repeat of the same request | 0 (cached) | - |

A full flow (profile, search, apply to one job, interview) takes about 15 calls, and only 2-4 of them go to the smart model.
If the smart model's daily quota runs out, set `JOBHUNT_GEMINI_MODEL=gemini-3.8-flash` (another free model; stricter but much slower) or wait until midnight Pacific.

> **Privacy:** on Gemini's free tier, Google may use what you send (including your resume) to improve its products. Use the paid tier, or Claude, if that matters to you.

## Use it

**Web UI**
```bash
uv run streamlit run app/streamlit_app.py
```

**CLI**
```bash
uv run jobhunt profile samples/resume.md                  # 1. parse your resume (PDF/DOCX/TXT/MD)
uv run jobhunt search "python backend" -l Bengaluru       # 2. find and score jobs in India
uv run jobhunt match --jd samples/job_description.txt     #    ...or score one JD file (PDF/DOCX/TXT)
uv run jobhunt apply --job-id <id from search>            # 3. tailored resume + cover letter
uv run jobhunt apply --jd samples/job_description.txt --title "Senior Backend Engineer" --company "Acme Cloud"
uv run jobhunt interview --jd samples/job_description.txt # 4. mock interview
uv run jobhunt track list                                 # 5. tracker
uv run jobhunt track set <job-id> applied
uv run jobhunt usage                                     # today's API calls
```

Outputs are saved in `data/outputs/<company-title>/` as `resume.md`, `cover_letter.md` and `pack.json`. The web UI also offers a Word (.docx) resume download.

**Tests** (no API key needed; they use a fake LLM and a mocked HTTP transport)
```bash
uv run pytest
```

## Job sources (India)
| Source | What you get | Key (free plan) |
|---|---|---|
| **JSearch** | Google for Jobs listings, including jobs posted on **Naukri, LinkedIn, Indeed, Foundit**, with full descriptions | `RAPIDAPI_KEY` from rapidapi.com (subscribe to JSearch "Basic") |
| **Adzuna India** | adzuna.in listings with salary ranges; descriptions are snippets only | `ADZUNA_APP_ID` + `ADZUNA_APP_KEY` from developer.adzuna.com |
| **Your own JD** | Upload a PDF/Word/TXT file or paste text from any site (Naukri, company careers pages…) | none |

Naukri has no public API and blocks automated access, so it isn't scraped directly. Its jobs come through JSearch, or you can upload or paste a specific posting.

## Notes
- Your resume and profile stay local in `data/`; only the text the agents need is sent to the Anthropic API.

## Roadmap
- [x] **Phase 1:** core agents, BM25 RAG, CLI, Streamlit UI, tracker, tests
- [ ] **Phase 2:** embedding retrieval (Chroma/pgvector) over resume + a "story bank"; more job sources (Adzuna, JSearch via API keys)
- [ ] **Phase 3:** DOCX/PDF export of the tailored resume; follow-up email drafts; Gmail/Calendar hooks for interview scheduling
- [ ] **Phase 4:** voice mock interviews (Whisper/TTS); an eval set for fit scoring and fact-checking accuracy
