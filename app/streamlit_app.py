"""
cd job-hunt-assistant
Streamlit UI:  uv run streamlit run app/streamlit_app.py"""

from __future__ import annotations

import html

import streamlit as st

from jobhunt.agents import interviewer, scout
from jobhunt.agents.tailor import resume_to_docx, resume_to_markdown
from jobhunt.llm import LLMError, UsageTracker
from jobhunt.orchestrator import JobHuntAssistant
from jobhunt.parsing import extract_text
from jobhunt.schemas import ScoredJob
from jobhunt.tracker import STATUSES

st.set_page_config(page_title="Job Hunt Assistant", page_icon="🧭", layout="wide")

CSS = """
<style>
.block-container {padding-top: 4.5rem; max-width: 1200px;}
.card {border: 1px solid rgba(128,128,128,.25); border-radius: 12px; padding: .9rem 1.1rem;
       margin-bottom: .4rem; background: rgba(128,128,128,.04); overflow: hidden;}
.card .title {font-weight: 650; font-size: 1.05rem;}
.card .meta {opacity: .7; font-size: .88rem; margin-top: .1rem;}
.score {float: right; text-align: center; border-radius: 10px; padding: .25rem .7rem; margin-left: .8rem;
        font-weight: 700; font-size: 1.15rem; line-height: 1.2; color: white;}
.score small {display: block; font-size: .65rem; font-weight: 600; text-transform: uppercase; opacity: .9;}
.s-strong {background: #16a34a;} .s-good {background: #2563eb;} .s-stretch {background: #d97706;}
.s-poor {background: #dc2626;} .s-none {background: #6b7280;}
.chip {display: inline-block; padding: .12rem .55rem; margin: .15rem .2rem .15rem 0; border-radius: 999px;
       font-size: .8rem; border: 1px solid rgba(128,128,128,.35);}
.chip.ok {background: rgba(22,163,74,.12); border-color: rgba(22,163,74,.4);}
.chip.miss {background: rgba(220,38,38,.10); border-color: rgba(220,38,38,.35);}
.muted {opacity: .7; font-size: .9rem;}
.name {font-size: 2.2rem; font-weight: 700; line-height: 1.35; padding-top: .2rem;}
.headline {opacity: .75; font-size: 1.05rem; margin: .25rem 0 1rem 0;}
</style>
"""
st.markdown(CSS, unsafe_allow_html=True)


@st.cache_resource
def get_assistant() -> JobHuntAssistant:
    return JobHuntAssistant()


a = get_assistant()
ss = st.session_state
ss.setdefault("jobs", {})          # job_id -> ScoredJob (search results + uploaded/pasted jobs)
ss.setdefault("selected", None)    # job_id chosen for tailoring / interview
ss.setdefault("packs", {})         # job_id -> (ApplicationPack, out_dir)
ss.setdefault("session", None)
ss.setdefault("summary", None)


# ------------------------------------------------------------------ helpers
def guard(fn, *args, **kwargs):
    try:
        return fn(*args, **kwargs)
    except (LLMError, RuntimeError, ValueError) as e:
        st.error(str(e))
        return None


def esc(x) -> str:
    return html.escape(str(x or ""))


def chips(items, kind="") -> str:
    return "".join(f'<span class="chip {kind}">{esc(i)}</span>' for i in items) or '<span class="muted">-</span>'


def score_badge(r: ScoredJob) -> str:
    if r.fit:
        return f'<div class="score s-{r.fit.verdict}">{r.fit.score}<small>{r.fit.verdict}</small></div>'
    return f'<div class="score s-none">~{r.keyword_score:.0f}<small>keywords</small></div>'


def add_jobs(results: list[ScoredJob]) -> None:
    for r in results:
        ss.jobs[r.job.id] = r


def job_label(job_id: str) -> str:
    r = ss.jobs[job_id]
    return f"{r.job.title} · {r.job.company}" + (f"  ({r.fit.score})" if r.fit else "")


def pick_job(key: str) -> ScoredJob | None:
    if not ss.jobs:
        st.info("No jobs yet. Go to **Find jobs** to search, or upload a job description.")
        if st.button("Go to Find jobs →"):
            st.switch_page(PAGES["find"])
        return None
    ids = list(ss.jobs)
    idx = ids.index(ss.selected) if ss.selected in ids else 0
    choice = st.selectbox("Job", ids, index=idx, format_func=job_label, key=key)
    ss.selected = choice
    return ss.jobs[choice]


def need_profile() -> bool:
    if a.profile:
        return True
    st.warning("Upload your resume first.")
    if st.button("Go to Profile →"):
        st.switch_page(PAGES["profile"])
    return False


def job_card(r: ScoredJob, idx: int) -> None:
    j = r.job
    meta = " · ".join(esc(x) for x in [j.company, j.location, j.source] if x)
    st.markdown(
        f'<div class="card">{score_badge(r)}<div class="title">{esc(j.title)}</div><div class="meta">{meta}</div></div>',
        unsafe_allow_html=True,
    )
    with st.expander("Details", expanded=idx == 0 and r.fit is not None):
        if r.fit:
            c1, c2 = st.columns(2)
            c1.markdown("**You have**<br>" + chips(r.fit.matched_skills, "ok"), unsafe_allow_html=True)
            c2.markdown("**Missing**<br>" + chips(r.fit.missing_skills, "miss"), unsafe_allow_html=True)
            c1.markdown("**Strengths**\n" + "\n".join(f"- {s}" for s in r.fit.strengths))
            c2.markdown("**Gaps**\n" + "\n".join(f"- {g}" for g in r.fit.gaps))
            st.info(f"💡 {r.fit.advice}")
        else:
            st.caption("Not AI-scored yet (only the top matches are scored, to save free-tier quota).")
        if j.url:
            st.markdown(f"[Open original posting ↗]({j.url})")
        st.text_area("Job description", j.description, height=180, disabled=True, key=f"desc_{j.id}")
    b1, b2, b3, _ = st.columns([1.2, 1.6, 1.2, 3])
    if b1.button("✍️ Tailor", key=f"tailor_{j.id}", type="primary"):
        ss.selected = j.id
        st.switch_page(PAGES["apply"])
    if b2.button("🎤 Practice interview", key=f"iv_{j.id}"):
        ss.selected = j.id
        st.switch_page(PAGES["interview"])
    if not r.fit and b3.button("Score fit", key=f"score_{j.id}"):
        with st.spinner("Scoring..."):
            res = guard(a.match_jobs, [j], 1)
        if res:
            add_jobs(res)
            st.rerun()


# ------------------------------------------------------------------ pages
def page_profile():
    if a.profile:
        p = a.profile
        st.markdown(f'<div class="name">{esc(p.name)}</div><div class="headline">{esc(p.headline)}</div>',
                    unsafe_allow_html=True)
        c1, c2, c3, _ = st.columns(4)
        c1.metric("Experience", f"{p.years_experience:g} yrs")
        c2.metric("Roles", len(p.experience))
        c3.metric("Skills", len(p.skills))
        st.markdown("**Skills**<br>" + chips(p.skills), unsafe_allow_html=True)
        st.markdown("**Suggested target roles**<br>" + chips(p.target_roles, "ok"), unsafe_allow_html=True)
        st.write("")
        for e in p.experience:
            with st.expander(f"{e.title} · {e.company}  ({e.start} - {e.end})"):
                st.markdown("\n".join(f"- {b}" for b in e.bullets))
        st.divider()
        st.subheader("Replace resume")
    up = st.file_uploader("Resume (PDF, DOCX, TXT or MD)", type=["pdf", "docx", "txt", "md"])
    notes = st.text_area("Extra stories or projects not on your resume (optional)", height=90,
                         help="The agents can use these as evidence, e.g. for interview answers.")
    if st.button("Parse resume", type="primary", disabled=up is None):
        with st.spinner("Resume Parser agent is reading your resume..."):
            text = guard(extract_text, up.getvalue(), up.name)
            if text and guard(a.set_resume, text, notes):
                st.success("Profile saved.")
                st.rerun()


def page_find():
    if not need_profile():
        return
    tab_own, tab_search = st.tabs(["Upload or paste a job description", "Search job boards"])

    with tab_own:
        c1, c2 = st.columns(2)
        title = c1.text_input("Job title", placeholder="Senior Backend Engineer")
        company = c2.text_input("Company", placeholder="Acme")
        up = st.file_uploader("Upload job description (PDF, Word, TXT)", type=["pdf", "docx", "txt", "md"],
                              key="jd_upload")
        pasted = st.text_area("…or paste it here", height=160)
        if st.button("Score my fit", type="primary", disabled=not (up or pasted.strip())):
            job = (guard(scout.job_from_file, up.getvalue(), up.name, title, company or "Unknown") if up
                   else scout.job_from_text(pasted.strip(), title or "Pasted job", company or "Unknown"))
            if job:
                with st.spinner("JD Analyst + Fit Scorer are working..."):
                    res = guard(a.match_jobs, [job], 1)
                if res:
                    add_jobs(res)
                    ss.selected = job.id

    with tab_search:
        available = scout.configured_sources()
        if not available:
            st.warning(
                "No job-board API keys yet. Add one or both to `.env` (free plans), then restart the app:\n\n"
                "- **Adzuna India**: `ADZUNA_APP_ID` + `ADZUNA_APP_KEY` from developer.adzuna.com\n"
                "- **JSearch** (Naukri, LinkedIn, Indeed via Google Jobs): `RAPIDAPI_KEY` from rapidapi.com\n\n"
                "Meanwhile, use the **Upload or paste** tab."
            )
        else:
            c1, c2 = st.columns([3, 2])
            query = c1.text_input("Role or keywords",
                                  value=a.profile.target_roles[0] if a.profile.target_roles else "")
            location = c2.text_input("Location", placeholder="Bengaluru, Pune, Remote...")
            c3, c4 = st.columns([3, 2])
            sources = c3.multiselect("Sources", available, default=available,
                                     format_func=lambda s: scout.SOURCES[s]["label"])
            top = c4.slider("Jobs to AI-score", 1, 10, a.cfg.max_llm_matches,
                            help="Every job gets a free keyword score; only the top N use your AI quota.")
            if st.button("Search", type="primary"):
                with st.spinner("Job Scout is searching, then the Fit Scorer analyses the top matches..."):
                    res = guard(a.search, query, location, sources, top)
                if res is not None:
                    add_jobs(res)
                    if not res:
                        st.info("No jobs found - try broader keywords or another city.")

    if ss.jobs:
        st.divider()
        ranked = sorted(ss.jobs.values(), key=lambda r: r.best_score, reverse=True)
        h1, h2 = st.columns([4, 1])
        h1.subheader(f"{len(ranked)} job(s)")
        if h2.button("Clear list"):
            ss.jobs.clear()
            st.rerun()
        for i, r in enumerate(ranked):
            job_card(r, i)


def page_apply():
    if not need_profile():
        return
    r = pick_job("apply_job")
    if not r:
        return
    st.caption("On the free tier this takes 1-3 minutes and uses 3-6 API calls (none if you've run it before).")
    if st.button("Generate application pack", type="primary"):
        with st.status("Working...", expanded=True) as status:
            res = guard(a.prepare_application, r.job, r.fit.score if r.fit else None, progress=st.write)
            status.update(label="Done" if res else "Failed", state="complete" if res else "error")
        if res:
            ss.packs[r.job.id] = res

    if r.job.id not in ss.packs:
        return
    pack, out = ss.packs[r.job.id]
    if pack.critique.approved:
        st.success(f"✅ Fact-check passed after {pack.revisions} revision(s). Saved to `{out}`")
    else:
        st.warning(f"⚠️ Fact-check still has {len(pack.critique.issues)} concern(s). Review them before sending.")
    md = resume_to_markdown(a.profile, pack.resume)
    t1, t2, t3 = st.tabs(["Resume", "Cover letter", f"Fact-check ({len(pack.critique.issues)})"])
    with t1:
        c1, c2, _ = st.columns([1, 1, 3])
        c1.download_button("⬇ Word (.docx)", resume_to_docx(a.profile, pack.resume), "resume.docx",
                           mime="application/vnd.openxmlformats-officedocument.wordprocessingml.document")
        c2.download_button("⬇ Markdown", md, "resume.md")
        st.markdown("**Keywords added:** " + chips(pack.resume.keywords_added, "ok"), unsafe_allow_html=True)
        with st.container(border=True):
            st.markdown(md)
    with t2:
        st.download_button("⬇ cover_letter.txt", f"{pack.cover_letter.subject}\n\n{pack.cover_letter.body}",
                           "cover_letter.txt")
        with st.container(border=True):
            st.markdown(f"**{pack.cover_letter.subject}**")
            st.write(pack.cover_letter.body)
    with t3:
        if not pack.critique.issues:
            st.write("No issues found. Every claim is backed by your original resume.")
        for i in pack.critique.issues:
            st.markdown(f"- **{i.problem}**: “{i.claim}”  \n  → {i.fix}")


def page_interview():
    if not need_profile():
        return
    r = pick_job("iv_job")
    if not r:
        return
    c1, c2 = st.columns([1, 4])
    n = c1.number_input("Questions", 3, 10, 5)
    c2.write("")
    if c2.button("Start new interview", type="primary"):
        with st.spinner("Interviewer is preparing..."):
            reqs = guard(a.requirements, r.job)
            if reqs:
                ss.session = interviewer.InterviewSession(job=r.job, reqs=reqs, num_questions=int(n))
                ss.summary = None
                guard(interviewer.next_step, a.llm, ss.session, a.retriever)

    s = ss.session
    if not s:
        return
    answered = sum(1 for t in s.turns if t.answer)
    st.progress(min(answered / s.num_questions, 1.0), text=f"{answered} of {s.num_questions} answered · {s.job.title}")
    for t in s.turns:
        if t.question:
            st.chat_message("assistant", avatar="🎤").write(t.question)
        if t.answer:
            st.chat_message("user").write(t.answer)
            if t.feedback:
                st.caption(f"**{t.score}/10** · {t.feedback}")
    if not s.finished:
        ans = st.chat_input("Type your answer...")
        if ans:
            with st.spinner("Grading your answer..."):
                guard(interviewer.next_step, a.llm, s, a.retriever, ans)
            st.rerun()
    elif answered:
        if ss.summary is None:
            with st.spinner("Coach is writing your summary..."):
                ss.summary = guard(interviewer.summarize, a.llm, s)
        summ = ss.summary
        if summ:
            st.divider()
            st.metric("Overall score", f"{summ.overall_score}/10")
            c1, c2 = st.columns(2)
            c1.markdown("**Strengths**\n" + "\n".join(f"- {x}" for x in summ.strengths))
            c2.markdown("**Improve**\n" + "\n".join(f"- {x}" for x in summ.improve))
            st.markdown("**Practice plan**\n" + "\n".join(f"- {x}" for x in summ.practice_plan))


def page_tracker():
    stats = a.tracker.stats()
    cols = st.columns(len(stats))
    for col, (k, v) in zip(cols, stats.items()):
        col.metric(k.title(), v)
    rows = a.tracker.list()
    if not rows:
        st.info("Nothing tracked yet. Generate an application pack to add a job here.")
        return
    data = [{"job_id": r["job_id"], "Status": r["status"], "Title": r["title"], "Company": r["company"],
             "Fit": r["fit_score"], "Link": r["url"] or None, "Updated": r["updated_at"][:10]} for r in rows]
    edited = st.data_editor(
        data, hide_index=True, key="tracker_editor",
        column_order=["Status", "Title", "Company", "Fit", "Link", "Updated"],
        column_config={
            "Status": st.column_config.SelectboxColumn(options=STATUSES, required=True),
            "Fit": st.column_config.ProgressColumn(min_value=0, max_value=100, format="%d"),
            "Link": st.column_config.LinkColumn(display_text="open ↗"),
        },
        disabled=["Title", "Company", "Fit", "Link", "Updated"],
    )
    changed = [(new["job_id"], new["Status"]) for old, new in zip(data, edited) if old["Status"] != new["Status"]]
    for job_id, status in changed:
        a.tracker.set_status(job_id, status)
    if changed:
        st.toast("Status updated")
        st.rerun()


# ------------------------------------------------------------------ navigation + sidebar
PAGES = {
    "profile": st.Page(page_profile, title="Profile", icon="👤", default=True),
    "find": st.Page(page_find, title="Find jobs", icon="🔎", url_path="find"),
    "apply": st.Page(page_apply, title="Tailor & apply", icon="✍️", url_path="apply"),
    "interview": st.Page(page_interview, title="Mock interview", icon="🎤", url_path="interview"),
    "tracker": st.Page(page_tracker, title="Tracker", icon="📋", url_path="tracker"),
}
nav = st.navigation(list(PAGES.values()))

with st.sidebar:
    st.markdown("### 🧭 Job Hunt Assistant")
    if a.profile:
        st.caption(f"Profile: **{a.profile.name}** · {a.profile.years_experience:g} yrs")
    st.divider()
    cfg = a.cfg
    if cfg.provider == "gemini":
        st.caption(f"**AI:** Gemini free tier  \nfast `{cfg.gemini_fast_model}`  \nsmart `{cfg.gemini_model}`")
    else:
        st.caption(f"**AI:** Claude `{cfg.model}`")
    usage = UsageTracker(cfg.usage_path).get_today()
    live = {k: v for k, v in usage.items() if "(cached)" not in k}
    cached = sum(v for k, v in usage.items() if "(cached)" in k)
    st.caption("**API calls today:** " + (", ".join(f"`{k}` {v}" for k, v in live.items()) or "none")
               + (f"  \n**Served from cache:** {cached}" if cached else ""))
    srcs = scout.configured_sources()
    st.caption("**Job boards:** " + (", ".join(scout.SOURCES[s]["label"].split(" (")[0] for s in srcs)
                                     if srcs else "none configured"))

nav.run()
