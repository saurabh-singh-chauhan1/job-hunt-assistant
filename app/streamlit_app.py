"""
cd job-hunt-assistant
Streamlit UI:  uv run streamlit run app/streamlit_app.py"""

from __future__ import annotations

import html
from datetime import date, datetime, time

import streamlit as st

from jobhunt.agents import interviewer, scout
from jobhunt import integrations
from jobhunt.agents import emailer
from jobhunt.agents.tailor import resume_to_docx, resume_to_markdown
from jobhunt.exporters import cover_letter_to_pdf, resume_to_pdf
from jobhunt.llm import LLMError, UsageTracker
from jobhunt.orchestrator import JobHuntAssistant
from jobhunt.parsing import extract_text
from jobhunt.schemas import ScoredJob
from jobhunt.storybank import StoryDraft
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
    tab_search, tab_own = st.tabs(["🔗 Search job sites", "➕ Add a job (upload or paste)"])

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
        c1, c2 = st.columns([3, 2])
        query = c1.text_input("Role or keywords",
                              value=a.profile.target_roles[0] if a.profile.target_roles else "")
        location = c2.text_input("City", placeholder="Bengaluru, Pune, Hyderabad...")
        c3, c4 = st.columns(2)
        exp_opts = {"Any": None, "Fresher (0 yrs)": 0, "1 yr": 1, "2 yrs": 2, "3 yrs": 3, "5 yrs": 5}
        exp = exp_opts[c3.selectbox("Experience", list(exp_opts), index=1 if a.profile.years_experience < 1 else 0)]
        days = {"Last 24 hours": 1, "Last 3 days": 3, "Last 7 days": 7, "Last 30 days": 30}[
            c4.selectbox("Posted within", ["Last 24 hours", "Last 3 days", "Last 7 days", "Last 30 days"], index=2)]

        if query.strip():
            st.markdown("**Open the search on each site:**")
            links = scout.site_search_links(query, location, exp, days)
            for row in range(0, len(links), 3):
                cols = st.columns(3)
                for col, link in zip(cols, links[row:row + 3]):
                    col.link_button(f"🔗 {link['site']}", link["url"], use_container_width=True)
            st.info("Found a job you like? Copy its description (or save it as PDF) and add it in the "
                    "**➕ Add a job** tab. The agents will score your fit, tailor your resume and prepare you "
                    "for the interview.")

        with st.expander("Or fetch remote jobs open to India automatically (Himalayas, Jobicy)"):
            available = scout.configured_sources()
            top = st.slider("Jobs to AI-score", 1, 10, a.cfg.max_llm_matches,
                            help="Every job gets a free keyword score; only the top N use your AI quota.")
            if st.button("Fetch remote jobs", disabled=not (available and query.strip())):
                with st.spinner("Job Scout is fetching, then the Fit Scorer analyses the top matches..."):
                    res = guard(a.search, query, location, available, top)
                if res is not None:
                    add_jobs(res)
                    if not res:
                        st.info("No remote jobs found - try broader keywords.")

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
        c0, c1, c2, _ = st.columns([1, 1, 1, 2])
        c0.download_button("⬇ PDF", resume_to_pdf(a.profile, pack.resume), "resume.pdf",
                           mime="application/pdf", type="primary")
        c1.download_button("⬇ Word (.docx)", resume_to_docx(a.profile, pack.resume), "resume.docx",
                           mime="application/vnd.openxmlformats-officedocument.wordprocessingml.document")
        c2.download_button("⬇ Markdown", md, "resume.md")
        st.markdown("**Keywords added:** " + chips(pack.resume.keywords_added, "ok"), unsafe_allow_html=True)
        with st.container(border=True):
            st.markdown(md)
    with t2:
        c0, c1, _ = st.columns([1, 1, 3])
        c0.download_button("⬇ PDF", cover_letter_to_pdf(a.profile, pack.cover_letter, pack.job.company),
                           "cover_letter.pdf", mime="application/pdf", type="primary")
        c1.download_button("⬇ Text", f"{pack.cover_letter.subject}\n\n{pack.cover_letter.body}",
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

    # ---- alerts
    due = a.tracker.due_follow_ups()
    upcoming = a.tracker.upcoming_interviews()
    for r in due:
        st.warning(f"🔔 Follow-up due for **{r['title']} @ {r['company']}** (applied {r['applied_on'] or '?'}). "
                   "Draft one below in ✉️ Email → Follow-up.")
    for r in upcoming[:3]:
        when = datetime.fromisoformat(r["interview_at"]).strftime("%a %d %b, %I:%M %p")
        st.info(f"📅 Interview: **{r['title']} @ {r['company']}** on {when}. Practise in 🎤 Mock interview.")

    # ---- table
    data = [{"job_id": r["job_id"], "Status": r["status"], "Title": r["title"], "Company": r["company"],
             "Fit": r["fit_score"], "Interview": (r["interview_at"] or "").replace("T", " "),
             "Follow up": r["follow_up_on"] or "", "Link": r["url"] or None} for r in rows]
    edited = st.data_editor(
        data, hide_index=True, key="tracker_editor",
        column_order=["Status", "Title", "Company", "Fit", "Interview", "Follow up", "Link"],
        column_config={
            "Status": st.column_config.SelectboxColumn(options=STATUSES, required=True),
            "Fit": st.column_config.ProgressColumn(min_value=0, max_value=100, format="%d"),
            "Link": st.column_config.LinkColumn(display_text="open ↗"),
        },
        disabled=["Title", "Company", "Fit", "Interview", "Follow up", "Link"],
    )
    changed = [(new["job_id"], new["Status"]) for old, new in zip(data, edited) if old["Status"] != new["Status"]]
    for job_id, status in changed:
        a.tracker.set_status(job_id, status)
    if changed:
        st.toast("Status updated (marking 'applied' sets a follow-up reminder in 7 days)")
        st.rerun()

    # ---- manage one application
    st.divider()
    st.subheader("Manage an application")
    labels = {r["job_id"]: f"{r['title']} @ {r['company']} ({r['status']})" for r in rows}
    job_id = st.selectbox("Application", list(labels), format_func=labels.get, key="manage_job")
    row = a.tracker.get(job_id)
    t_iv, t_mail, t_docs = st.tabs(["📅 Interview & contact", "✉️ Email", "📄 Documents"])

    with t_iv:
        cur = datetime.fromisoformat(row["interview_at"]) if row.get("interview_at") else None
        with st.form(f"iv_form_{job_id}"):
            c1, c2, c3 = st.columns(3)
            d = c1.date_input("Interview date", value=cur.date() if cur else None, format="DD/MM/YYYY")
            t = c2.time_input("Time (IST)", value=cur.time() if cur else time(11, 0), step=900)
            mins = c3.number_input("Duration (min)", 15, 240, 60, step=15)
            where = st.text_input("Meeting link or address", value=row.get("interview_where") or "",
                                  placeholder="https://meet.google.com/... or office address")
            c4, c5 = st.columns(2)
            cname = c4.text_input("Recruiter / contact name", value=row.get("contact_name") or "")
            cemail = c5.text_input("Contact email", value=row.get("contact_email") or "")
            fu = st.date_input("Follow-up reminder", value=date.fromisoformat(row["follow_up_on"])
                               if row.get("follow_up_on") else None, format="DD/MM/YYYY")
            if st.form_submit_button("Save", type="primary"):
                fields = {"interview_where": where.strip() or None, "contact_name": cname.strip() or None,
                          "contact_email": cemail.strip() or None,
                          "follow_up_on": fu.isoformat() if fu else None,
                          "interview_at": datetime.combine(d, t).strftime("%Y-%m-%dT%H:%M") if d else None}
                a.tracker.update(job_id, **fields)
                if d and row["status"] in ("saved", "applied"):
                    a.tracker.set_status(job_id, "interviewing")
                ss[f"iv_mins_{job_id}"] = int(mins)
                st.toast("Saved")
                st.rerun()
        if row.get("interview_at"):
            ev = a.interview_event(job_id)
            mins = ss.get(f"iv_mins_{job_id}", 60)
            b1, b2, _ = st.columns([1.3, 1.3, 2])
            b1.link_button("📅 Add to Google Calendar", integrations.google_calendar_url(
                ev["title"], ev["start"], mins, ev["details"], ev["location"]), use_container_width=True)
            b2.download_button("⬇ Calendar file (.ics)", integrations.make_ics(
                ev["title"], ev["start"], mins, ev["details"], ev["location"]), "interview.ics",
                mime="text/calendar", use_container_width=True)
            st.caption("The .ics file works with Google Calendar, Outlook and Apple Calendar, with a reminder 1 hour before.")
        if row.get("follow_up_on"):
            fu_start = datetime.combine(date.fromisoformat(row["follow_up_on"]), time(10, 0))
            st.link_button("🔔 Add follow-up reminder to Google Calendar", integrations.google_calendar_url(
                f"Follow up: {row['title']} @ {row['company']}", fu_start, 15,
                "Send a follow-up email (draft it in Job Hunt Assistant > Tracker > Email)."))

    with t_mail:
        c1, c2 = st.columns([1, 1])
        kind = c1.selectbox("Email type", list(emailer.KINDS), format_func=emailer.LABELS.get,
                            index=1 if row["status"] == "interviewing" else 0, key=f"kind_{job_id}")
        to = c2.text_input("To", value=row.get("contact_email") or "", key=f"to_{job_id}",
                           placeholder="recruiter@company.com")
        notes = st.text_area("Anything to mention? (optional)", key=f"notes_{job_id}", height=70,
                             placeholder="e.g. we discussed their RAG search pipeline; interviewer was Priya")
        if st.button("✨ Draft email", type="primary", key=f"draft_{job_id}"):
            with st.spinner("Email Writer agent is drafting..."):
                draft = guard(a.draft_email, job_id, kind, notes)
            if draft:
                ss[f"mail_{job_id}"] = draft
        draft = ss.get(f"mail_{job_id}")
        if draft:
            subject = st.text_input("Subject", value=draft.subject, key=f"subj_{job_id}_{kind}")
            body = st.text_area("Body (edit freely)", value=draft.body, height=260, key=f"body_{job_id}_{kind}")
            b1, b2, _ = st.columns([1.2, 1.2, 2])
            b1.link_button("✉️ Open in Gmail", integrations.gmail_compose_url(to, subject, body),
                           type="primary", use_container_width=True)
            b2.link_button("📧 Other mail app", integrations.mailto_url(to, subject, body), use_container_width=True)
            st.caption("Opens a ready-to-send draft. Nothing is sent until you press Send.")

    with t_docs:
        pack = a.load_pack(job_id)
        if not pack:
            st.info("No application pack saved for this job yet.")
        else:
            c1, c2, c3 = st.columns(3)
            c1.download_button("⬇ Resume PDF", resume_to_pdf(a.profile, pack.resume), "resume.pdf",
                               mime="application/pdf", use_container_width=True, key=f"rpdf_{job_id}")
            c2.download_button("⬇ Resume Word", resume_to_docx(a.profile, pack.resume), "resume.docx",
                               use_container_width=True, key=f"rdocx_{job_id}")
            c3.download_button("⬇ Cover letter PDF", cover_letter_to_pdf(a.profile, pack.cover_letter, pack.job.company),
                               "cover_letter.pdf", mime="application/pdf", use_container_width=True, key=f"cpdf_{job_id}")
            st.caption(f"Also saved in `{row['pack_dir']}`")


def story_form(key: str, story=None) -> StoryDraft | None:
    """Editable STAR form. Returns a StoryDraft when submitted."""
    with st.form(key, clear_on_submit=story is None):
        title = st.text_input("Title", value=story.title if story else "",
                              placeholder="Won Smart India Hackathon with a crop-disease detector")
        c1, c2 = st.columns(2)
        situation = c1.text_area("Situation", value=story.situation if story else "", height=100,
                                 help="Context: where, when, what was going on")
        task = c2.text_area("Task", value=story.task if story else "", height=100,
                            help="What you were responsible for")
        action = st.text_area("Action", value=story.action if story else "", height=110,
                              help="What YOU did, step by step")
        result = st.text_area("Result", value=story.result if story else "", height=80,
                              help="The outcome, with numbers if you have them")
        skills = st.text_input("Skills shown (comma-separated)", value=", ".join(story.skills) if story else "")
        if st.form_submit_button("Save story" if story else "Add story", type="primary"):
            if not title.strip() or not action.strip():
                st.error("A story needs at least a title and an action.")
                return None
            return StoryDraft(title=title.strip(), situation=situation.strip(), task=task.strip(),
                              action=action.strip(), result=result.strip(),
                              skills=[s.strip() for s in skills.split(",") if s.strip()])
    return None


def page_stories():
    if not need_profile():
        return
    st.markdown('<div class="name">Story bank</div><div class="headline">Your STAR stories (Situation, Task, '
                'Action, Result). The interviewer, fit scorer and resume tailor all use them as evidence.</div>',
                unsafe_allow_html=True)
    stories = a.stories.list()
    drafts = [s for s in stories if not s.reviewed]
    c1, c2, c3 = st.columns(3)
    c1.metric("Stories", len(stories))
    c2.metric("Drafts to review", len(drafts))
    c3.metric("Retrieval", "Hybrid" if "Hybrid" in a.retriever.mode else "Keyword")

    b1, b2 = st.columns([1, 2])
    n = b1.number_input("How many", 1, 6, 3, label_visibility="collapsed")
    if b2.button("✨ Draft stories from my resume", type="primary"):
        with st.spinner("Storyteller agent is drafting STAR stories from your resume..."):
            added = guard(a.draft_stories, int(n))
        if added:
            st.success(f"Added {len(added)} draft(s). Review them below: fill in missing parts and fix anything wrong.")
            st.rerun()
    st.caption("Drafts only use facts from your resume. Empty fields mean the resume didn't say; fill them in.")

    st.divider()
    for s in sorted(stories, key=lambda s: s.reviewed):
        badge = "📝 draft, review me" if not s.reviewed else ("✨ AI-drafted, reviewed" if s.source == "ai" else "✍️ yours")
        with st.expander(f"**{s.title}** · {badge}", expanded=not s.reviewed and s is drafts[0]):
            st.markdown("**Skills**<br>" + chips(s.skills), unsafe_allow_html=True)
            draft = story_form(f"edit_{s.id}", s)
            if draft:
                a.update_story(s.id, draft)
                st.toast("Story saved")
                st.rerun()
            if st.button("🗑 Delete", key=f"del_{s.id}"):
                a.delete_story(s.id)
                st.rerun()

    st.subheader("Add your own story")
    new = story_form("new_story")
    if new:
        a.add_story(new)
        st.toast("Story added")
        st.rerun()

    st.divider()
    with st.expander("🔍 Test retrieval: what evidence do the agents see?"):
        q = st.text_input("Ask about your experience", placeholder="e.g. teamwork under pressure, deploying ML models")
        if q.strip():
            st.caption(f"Retriever: {a.retriever.mode}")
            for i, chunk in enumerate(a.retriever.search(q, k=4), 1):
                st.markdown(f"**{i}. `{esc(chunk.source)}`**")
                st.text(chunk.text[:600])


# ------------------------------------------------------------------ navigation + sidebar
PAGES = {
    "profile": st.Page(page_profile, title="Profile", icon="👤", default=True),
    "stories": st.Page(page_stories, title="Story bank", icon="📚", url_path="stories"),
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
    if a.retriever:
        st.caption(f"**Evidence search:** {a.retriever.mode} · {len(a.retriever.chunks)} chunks · "
                   f"{len(a.stories.list())} stories")

nav.run()
