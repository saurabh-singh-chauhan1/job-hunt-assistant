# 🧭 Multi-Agent Job Hunt Assistant

Finds jobs, scores how well you fit each one, tailors your resume and cover letter (with a fact-checking critic),
runs mock interviews and tracks your applications.

## Agents

| Agent | Job |
|---|---|
| **Resume Parser** (`agents/profiler.py`) | Resume text → structured `CandidateProfile` |
| **Job Scout** (`agents/scout.py`) | Builds searches for Naukri, LinkedIn, Indeed, Foundit, Internshala and Google Jobs; fetches remote jobs open to India; or takes an uploaded (PDF/Word/TXT) or pasted JD |
| **JD Analyst + Fit Scorer** (`agents/matcher.py`) | One call per job: requirements + ATS keywords, then a 0-100 fit score with gaps and advice, using RAG over your resume |
| **Resume Tailor** (`agents/tailor.py`) | Rewrites and reorders bullets for the job, using only your real facts |
| **Cover Letter Writer** (`agents/tailor.py`) | 250-350 word letter tied to the job's needs |
| **Truth Critic** (`agents/tailor.py`) | Fact-checks both against the original resume; loops back to the writers until approved |
| **Mock Interviewer + Coach** (`agents/interviewer.py`) | Asks questions one at a time, grades each answer, writes a practice plan |
| **Storyteller** (`agents/storyteller.py`) | Drafts STAR interview stories from your resume, using only facts it states; gaps are left for you to fill |
| **Email Writer** (`agents/emailer.py`) | Follow-up, thank-you, referral-request and offer emails for a tracked application, opened as a ready-to-send Gmail draft |
| **Tracker** (`tracker.py`) | SQLite pipeline: saved → applied → interviewing → offer/rejected |

The **Coordinator** (`orchestrator.py`) wires them together:

```
resume ─► Resume Parser ─► profile ─┐
story bank (yours + Storyteller drafts) ┴─► hybrid index (BM25 + embeddings) = evidence for every agent
query  ─► Job Scout ─► keyword pre-filter (all jobs) ─► JD Analyst + Fit Scorer (top N, in parallel)
pick a job ─► Tailor ⇄ Truth Critic + Cover Letter ─► data/outputs/<job>/ + Tracker
          └─► Mock Interviewer
```

### Design choices
- **Two providers behind one interface** (`llm.py`): **Google Gemini (free tier, default)** or **Claude**. Every agent returns **structured output** (Pydantic schemas in `schemas.py`) so agents pass typed data instead of parsing text.
- **Right model per task**: on Gemini, light steps (parsing, scoring, interviews) use `gemini-3.5-flash-lite` and writing and fact-checking use `gemini-3.6-flash`, so each model's separate free quota is used where it matters.
- **Free-tier friendly**: thinking is capped at `low` and the smart model is `gemini-3.6-flash` (a fact-check took 281 s on 3.8-flash vs 12 s on 3.6-flash), an overloaded or slow model falls back to the other model, every response is cached on disk (re-runs are free), requests are throttled per minute, a per-minute 429 is retried, a used-up daily quota stops with a clear message, and `jobhunt usage` shows today's calls.
- **Hybrid RAG** (`rag.py`): resume, notes and STAR stories are indexed twice, by BM25 (exact terms like "PyTorch") and by dense embeddings in Chroma (meaning, e.g. "LLM Q&A over documents" → "RAG chatbot"). The two rankings are merged with Reciprocal Rank Fusion. Embeddings run locally (all-MiniLM-L6-v2 via ONNX), so retrieval uses no API quota; if the model is unavailable it falls back to BM25.
- **Story bank** (`storybank.py`): STAR stories you write or the Storyteller drafts. The Fit Scorer and Interviewer retrieve them (the interviewer points you to the story that fits each question), and the Tailor and Truth Critic treat them as verified facts alongside the resume.
- **Grounding**: the Truth Critic blocks any claim that isn't in the resume, notes or story bank.
- **Cost control**: every job gets a free keyword score; only the top N (default 3 on Gemini, 8 on Claude) get the LLM analysis. System prompts are prompt-cached.
- **Documents** (`exporters.py`): the tailored resume and cover letter export to PDF (single column, real text, so applicant-tracking systems can read them) and Word, generated locally.
- **Gmail & Calendar without API setup** (`integrations.py`): emails open as pre-filled Gmail drafts (or in any mail app); interviews and follow-up reminders go to Google Calendar via a pre-filled event link or a standard `.ics` file. Nothing is sent automatically.
- **Reminders**: marking an application "applied" schedules a follow-up 7 days later; the Tracker shows follow-ups that are due and upcoming interviews.
- **Safety net**: refusals / safety blocks, output-limit cut-offs and API errors are all turned into readable errors (Claude also uses server-side fallbacks).

## Job sources (India)
| Source | How it works | Key |
|---|---|---|
| **Job-site search links** (main) | Enter role, city, experience and "posted within"; the app opens the matching search on **Naukri, LinkedIn, Indeed, Foundit, Internshala and Google Jobs** in your browser. Pick a job and add it to the app | none |
| **Add a job** | Upload a PDF/Word/TXT job description or paste the text | none |
| Himalayas + Jobicy (auto-fetch) | Remote jobs open to candidates in India, fetched and scored automatically | none |
| JSearch / Adzuna India (optional) | Extra auto-fetched listings | `RAPIDAPI_KEY` / `ADZUNA_APP_ID` + `ADZUNA_APP_KEY` |

The job sites are opened in your own browser rather than scraped: Naukri and LinkedIn have no public API and block automated access.

## Notes
- Your resume and profile stay local in `data/`; only the text the agents need is sent to the AI provider.
- On Gemini's free tier, Google may use what you send (including your resume) to improve its products.

## Roadmap
- [x] **Phase 1:** core agents, BM25 RAG, CLI, Streamlit UI, tracker, tests
- [x] Job-site search links (Naukri, LinkedIn, Indeed, Foundit, Internshala, Google Jobs), JD upload (PDF/Word), Word resume export, Gemini free-tier support
- [x] **Phase 2:** hybrid retrieval (BM25 + local Chroma embeddings, Reciprocal Rank Fusion) over resume, notes and a STAR story bank; Storyteller agent; Story bank page with a retrieval tester
- [x] **Phase 3:** PDF export (resume + cover letter); Email Writer agent; Gmail compose links; Google Calendar links and `.ics` files for interviews and follow-ups; tracker with interview time, contact and follow-up reminders
- [ ] **Phase 4:** voice mock interviews (Whisper/TTS); an eval set for fit scoring and fact-checking accuracy
