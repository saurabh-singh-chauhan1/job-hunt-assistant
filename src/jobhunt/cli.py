"""Command-line interface:  uv run jobhunt --help"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Optional

import typer

from .agents import interviewer, scout
from .config import settings
from .llm import LLMError
from .parsing import read_resume
from .schemas import JobPosting, ScoredJob
from .tracker import STATUSES

app = typer.Typer(help="Multi-agent job hunt assistant", no_args_is_help=True)
track_app = typer.Typer(help="Application tracker")
app.add_typer(track_app, name="track")
stories_app = typer.Typer(help="Story bank: your STAR interview stories")
app.add_typer(stories_app, name="stories")

LAST_SEARCH = settings.data_dir / "last_search.json"


def _assistant():
    from .orchestrator import JobHuntAssistant

    a = JobHuntAssistant()
    if settings.provider == "gemini":
        typer.secho(f"[Gemini: {settings.gemini_fast_model} + {settings.gemini_model}]", fg="bright_black", err=True)
    else:
        typer.secho(f"[Claude: {settings.model}]", fg="bright_black", err=True)
    return a


def _load_job(job_id: Optional[str], jd_file: Optional[Path], title: str, company: str) -> JobPosting:
    if jd_file:
        return scout.job_from_file(jd_file.read_bytes(), jd_file.name, title=title, company=company)
    if job_id and LAST_SEARCH.exists():
        for s in json.loads(LAST_SEARCH.read_text(encoding="utf-8")):
            if s["job"]["id"] == job_id:
                return JobPosting.model_validate(s["job"])
    raise typer.BadParameter("Give --jd <file>, or --job-id from your last `jobhunt search`.")


@app.command()
def profile(resume: Path = typer.Argument(..., exists=True, help="PDF, DOCX, TXT or MD resume"),
            notes: Optional[Path] = typer.Option(None, help="Extra stories/projects not on the resume")):
    """Parse your resume and save your profile."""
    p = _assistant().set_resume(read_resume(resume), notes.read_text(encoding="utf-8") if notes else "")
    typer.secho(f"\n{p.name} - {p.headline}", bold=True)
    typer.echo(f"{p.years_experience:g} yrs · {len(p.experience)} roles · {len(p.skills)} skills")
    typer.echo("Skills: " + ", ".join(p.skills[:20]))
    typer.echo("Target roles: " + ", ".join(p.target_roles))


@app.command()
def search(query: Optional[str] = typer.Argument(None, help="Defaults to your top target role"),
           location: str = typer.Option("", "--location", "-l", help="City, e.g. Bengaluru, Pune, Remote"),
           top: int = typer.Option(settings.max_llm_matches, help="How many jobs get a full AI fit analysis"),
           source: Optional[list[str]] = typer.Option(None, help="adzuna and/or jsearch (default: all with keys)")):
    """Find jobs in India and score your fit."""
    results = _assistant().search(query, location, source, top)
    LAST_SEARCH.write_text(json.dumps([r.model_dump() for r in results], indent=1), encoding="utf-8")
    _print_results(results)


@app.command()
def links(query: str = typer.Argument(..., help="Role or keywords, e.g. 'machine learning engineer'"),
          location: str = typer.Option("", "--location", "-l", help="City, e.g. Bengaluru"),
          experience: Optional[int] = typer.Option(None, "--exp", help="Years of experience (0 = fresher)"),
          days: int = typer.Option(7, help="Posted within this many days")):
    """Print ready-made job searches for Naukri, LinkedIn, Indeed, Foundit, Internshala and Google Jobs."""
    for link in scout.site_search_links(query, location, experience, days):
        typer.secho(f"{link['site']:12}", bold=True, nl=False)
        typer.echo(link["url"])
    typer.echo("\nFound a job? Save its description to a file and run: jobhunt match --jd <file>")


@app.command()
def match(jd: Path = typer.Option(..., exists=True, help="Job description file: PDF, DOCX, TXT or MD"),
          title: str = "", company: str = "Unknown"):
    """Score your fit for one job description file."""
    job = scout.job_from_file(jd.read_bytes(), jd.name, title, company)
    _print_results(_assistant().match_jobs([job], top_n=1), detail=True)


@app.command()
def apply(job_id: Optional[str] = typer.Option(None), jd: Optional[Path] = typer.Option(None, exists=True),
          title: str = "", company: str = "Unknown"):
    """Tailor your resume + write a cover letter (with fact-checking) for a job."""
    job = _load_job(job_id, jd, title, company)
    pack, out = _assistant().prepare_application(job, progress=lambda m: typer.secho(m, fg="bright_black"))
    status = "approved" if pack.critique.approved else f"{len(pack.critique.issues)} issue(s) left - review them"
    typer.secho(f"\nSaved to {out}", bold=True)
    typer.echo(f"Fact-check: {status} after {pack.revisions} revision(s)")
    for i in pack.critique.issues:
        typer.echo(f"  - [{i.problem}] {i.claim}")


@app.command()
def interview(job_id: Optional[str] = typer.Option(None), jd: Optional[Path] = typer.Option(None, exists=True),
              title: str = "", company: str = "Unknown", questions: int = 5):
    """Run a mock interview in the terminal. Type 'quit' to stop early."""
    a = _assistant()
    a.require_profile()
    job = _load_job(job_id, jd, title, company)
    session = interviewer.InterviewSession(job=job, reqs=a.requirements(job), num_questions=questions)
    step = interviewer.next_step(a.llm, session, a.retriever)
    while step.next_question:
        typer.secho(f"\nInterviewer ({step.question_type}): {step.next_question}", fg="cyan")
        answer = typer.prompt("You")
        if answer.strip().lower() == "quit":
            break
        step = interviewer.next_step(a.llm, session, a.retriever, answer)
        typer.secho(f"Score {step.score_for_last_answer}/10 - {step.feedback_on_last_answer}", fg="yellow")
        if step.model_answer_hint:
            typer.echo(f"Strong answer would include: {step.model_answer_hint}")
    if any(t.answer for t in session.turns):
        s = interviewer.summarize(a.llm, session)
        typer.secho(f"\nOverall: {s.overall_score}/10", bold=True)
        typer.echo("Strengths: " + "; ".join(s.strengths))
        typer.echo("Improve: " + "; ".join(s.improve))
        typer.echo("Practice plan:\n" + "\n".join(f"  - {p}" for p in s.practice_plan))


@app.command()
def usage():
    """Show today's API calls (free-tier quotas reset at midnight Pacific time)."""
    from .llm import UsageTracker

    cfg = settings
    typer.echo(f"Provider: {cfg.provider}")
    if cfg.provider == "gemini":
        typer.echo(f"  fast model  (parsing, scoring, interview): {cfg.gemini_fast_model}")
        typer.echo(f"  smart model (tailoring, fact-check):       {cfg.gemini_model}")
    else:
        typer.echo(f"  model: {cfg.model}")
    today = UsageTracker(cfg.usage_path).get_today()
    typer.echo(f"\nCalls today ({UsageTracker.today()}, Pacific):")
    for model, n in sorted(today.items()):
        typer.echo(f"  {model}: {n}")
    if not today:
        typer.echo("  none yet")
    typer.echo("\nCheck your exact free-tier limits at https://aistudio.google.com (Usage / Rate limits).")


@app.command()
def email(job_id: str = typer.Argument(..., help="Application id from `jobhunt track list`"),
          kind: str = typer.Option("follow_up", "--type", help="follow_up | thank_you | referral | accept_offer | "
                                                                "decline_offer | withdraw"),
          notes: str = typer.Option("", help="Anything to mention")):
    """Draft a job-search email and print a ready-to-send Gmail link."""
    from . import integrations
    from .tracker import Tracker

    draft = _assistant().draft_email(job_id, kind, notes)
    to = (Tracker(settings.db_path).get(job_id) or {}).get("contact_email") or ""
    typer.secho(f"Subject: {draft.subject}\n", bold=True)
    typer.echo(draft.body)
    typer.echo("\nOpen in Gmail (nothing is sent until you press Send):")
    typer.echo(integrations.gmail_compose_url(to, draft.subject, draft.body))


@track_app.command("due")
def track_due():
    """Follow-ups that are due and upcoming interviews."""
    from .tracker import Tracker

    t = Tracker(settings.db_path)
    due, upcoming = t.due_follow_ups(), t.upcoming_interviews()
    for r in due:
        typer.secho(f"FOLLOW UP  {r['title']} @ {r['company']}  (due {r['follow_up_on']})  [{r['job_id']}]", fg="yellow")
    for r in upcoming:
        typer.secho(f"INTERVIEW  {r['title']} @ {r['company']}  {r['interview_at'].replace('T', ' ')}  "
                    f"[{r['job_id']}]", fg="cyan")
    if not due and not upcoming:
        typer.echo("Nothing due. Mark applications as 'applied' to get follow-up reminders.")


@stories_app.command("list")
def stories_list(full: bool = typer.Option(False, "--full", help="Show the full STAR text")):
    """List your stories."""
    from .storybank import StoryBank

    stories = StoryBank(settings.stories_path).list()
    if not stories:
        typer.echo("No stories yet - run `jobhunt stories draft` or add them in the web app.")
    for s in stories:
        flag = "draft" if not s.reviewed else s.source
        typer.secho(f"[{s.id}] ({flag}) {s.title}", bold=True)
        if full:
            typer.echo(s.as_text() + "\n")


@stories_app.command("draft")
def stories_draft(count: int = typer.Option(3, help="How many stories to draft")):
    """Draft STAR stories from your resume (saved as drafts for you to review)."""
    added = _assistant().draft_stories(count)
    for s in added:
        typer.secho(f"+ [{s.id}] {s.title}", fg="green")
        typer.echo(s.as_text() + "\n")
    typer.echo("Review and complete them in the web app (Story bank page).")


@stories_app.command("delete")
def stories_delete(story_id: str):
    """Delete a story by id."""
    from .storybank import StoryBank

    typer.echo("Deleted." if StoryBank(settings.stories_path).delete(story_id) else f"No story with id {story_id}.")


@track_app.command("list")
def track_list(status: Optional[str] = None):
    """List tracked applications."""
    from .tracker import Tracker

    rows = Tracker(settings.db_path).list(status)
    if not rows:
        typer.echo("Nothing tracked yet - run `jobhunt apply`.")
    for r in rows:
        typer.echo(f"[{r['status']:>12}] {r['fit_score'] or '--':>3}  {r['title']} @ {r['company']}  ({r['job_id']})")


@track_app.command("set")
def track_set(job_id: str, status: str = typer.Argument(..., help=" | ".join(STATUSES)), notes: Optional[str] = None):
    """Update an application's status."""
    from .tracker import Tracker

    ok = Tracker(settings.db_path).set_status(job_id, status, notes)
    typer.echo("Updated." if ok else f"No application with id {job_id}.")


def _print_results(results: list[ScoredJob], detail: bool = False) -> None:
    if not results:
        typer.echo("No jobs found - try a broader query.")
    for r in results:
        score = f"{r.fit.score:>3} {r.fit.verdict:<7}" if r.fit else f"~{r.keyword_score:>3.0f} keyword"
        typer.echo(f"{score}  {r.job.title} @ {r.job.company}  [{r.job.id}]")
        if r.fit and (detail or r.fit.score >= 70):
            typer.echo(f"      missing: {', '.join(r.fit.missing_skills) or '-'}")
            typer.echo(f"      advice: {r.fit.advice}")


def main():
    try:
        app()
    except (LLMError, RuntimeError, ValueError) as e:  # JobSourceError is a RuntimeError
        typer.secho(f"Error: {e}", fg="red", err=True)
        raise SystemExit(1)
