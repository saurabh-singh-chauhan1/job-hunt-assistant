"""Job Scout agent: searches Indian job listings through official APIs, or takes a job
description you paste or upload.

Sources (each needs its own free API key in .env; sources without a key are skipped):
- adzuna  - Adzuna India (adzuna.in). Key: https://developer.adzuna.com/  -> ADZUNA_APP_ID + ADZUNA_APP_KEY
            Note: Adzuna only returns a snippet of each description.
- jsearch - JSearch on RapidAPI, built on Google for Jobs, so it includes listings posted on
            Naukri, LinkedIn, Indeed, Foundit, etc. with full descriptions.
            Key: https://rapidapi.com/letscrape-6bRBa3QguO5/api/jsearch  -> RAPIDAPI_KEY

Naukri itself has no public API and blocks automated access, so we don't scrape it.
For a specific Naukri posting, copy or upload its description instead.
"""

from __future__ import annotations

import hashlib
import logging
import os

import httpx2 as httpx

from ..parsing import extract_text, html_to_text
from ..schemas import JobPosting

log = logging.getLogger(__name__)
HEADERS = {"User-Agent": "jobhunt-assistant/0.2 (personal job search tool)"}


class JobSourceError(RuntimeError):
    pass


def _get_json(url: str, params: dict | None = None, headers: dict | None = None) -> dict:
    with httpx.Client(timeout=30, headers=HEADERS | (headers or {}), follow_redirects=True) as client:
        r = client.get(url, params=params)
        if r.status_code in (401, 403):
            raise JobSourceError(f"{url.split('/')[2]} rejected the API key (HTTP {r.status_code}) - check .env")
        if r.status_code == 429:
            raise JobSourceError(f"{url.split('/')[2]} monthly/rate limit reached (HTTP 429)")
        r.raise_for_status()
        return r.json()


# --------------------------------------------------------------------------- Adzuna India
def search_adzuna(query: str, location: str = "", limit: int = 20) -> list[JobPosting]:
    app_id, app_key = os.getenv("ADZUNA_APP_ID"), os.getenv("ADZUNA_APP_KEY")
    params = {"app_id": app_id, "app_key": app_key, "what": query, "results_per_page": min(limit, 50),
              "content-type": "application/json"}
    if location:
        params["where"] = location
    data = _get_json("https://api.adzuna.com/v1/api/jobs/in/search/1", params)
    jobs = []
    for j in data.get("results", [])[:limit]:
        salary = ""
        if j.get("salary_min"):
            salary = f"₹{int(j['salary_min']):,}" + (f" - ₹{int(j['salary_max']):,}" if j.get("salary_max") else "")
        jobs.append(JobPosting(
            id=f"adzuna-{j.get('id')}",
            source="Adzuna",
            title=html_to_text(j.get("title", "")),
            company=(j.get("company") or {}).get("display_name", ""),
            location=(j.get("location") or {}).get("display_name", ""),
            url=j.get("redirect_url", ""),
            description=html_to_text(j.get("description", "")),
            tags=[t for t in [(j.get("category") or {}).get("label", ""), salary, j.get("contract_time") or ""] if t],
        ))
    return jobs


# --------------------------------------------------------------------------- JSearch (Google for Jobs)
def search_jsearch(query: str, location: str = "", limit: int = 20) -> list[JobPosting]:
    key = os.getenv("RAPIDAPI_KEY")
    q = f"{query} in {location}" if location else f"{query} in India"
    data = _get_json(
        "https://jsearch.p.rapidapi.com/search",
        {"query": q, "page": 1, "num_pages": 1, "country": "in", "date_posted": "month"},
        {"X-RapidAPI-Key": key, "X-RapidAPI-Host": "jsearch.p.rapidapi.com"},
    )
    jobs = []
    for j in (data.get("data") or [])[:limit]:
        loc = ", ".join(x for x in [j.get("job_city"), j.get("job_state")] if x) or j.get("job_country", "")
        if j.get("job_is_remote"):
            loc = f"Remote · {loc}" if loc else "Remote"
        publisher = j.get("job_publisher") or "JSearch"
        jobs.append(JobPosting(
            id=f"jsearch-{j.get('job_id')}",
            source=publisher,  # e.g. "Naukri.com", "LinkedIn", "Indeed"
            title=j.get("job_title", ""),
            company=j.get("employer_name", ""),
            location=loc,
            url=j.get("job_apply_link") or j.get("job_google_link") or "",
            description=j.get("job_description", ""),
            tags=[t for t in [j.get("job_employment_type") or "", f"via {publisher}"] if t],
        ))
    return jobs


SOURCES = {
    "adzuna": {"label": "Adzuna India", "fn": search_adzuna, "env": ["ADZUNA_APP_ID", "ADZUNA_APP_KEY"]},
    "jsearch": {"label": "JSearch (Naukri, LinkedIn, Indeed… via Google Jobs)", "fn": search_jsearch,
                "env": ["RAPIDAPI_KEY"]},
}


def configured_sources() -> list[str]:
    return [name for name, s in SOURCES.items() if all(os.getenv(e) for e in s["env"])]


def search_jobs(query: str, location: str = "", sources: list[str] | None = None,
                limit_per_source: int = 20) -> list[JobPosting]:
    available = configured_sources()
    wanted = [s for s in (sources or available) if s in SOURCES]
    if not available:
        raise JobSourceError(
            "No job board API keys found. Add ADZUNA_APP_ID + ADZUNA_APP_KEY and/or RAPIDAPI_KEY to .env "
            "(both have free plans), or paste/upload a job description instead."
        )
    missing = [s for s in wanted if s not in available]
    if missing:
        log.warning("Skipping sources without API keys: %s", missing)
    found: dict[str, JobPosting] = {}
    errors = []
    for name in [s for s in wanted if s in available]:
        try:
            for job in SOURCES[name]["fn"](query, location, limit_per_source):
                key = f"{job.title.lower().strip()}|{job.company.lower().strip()}"  # same job cross-posted
                found.setdefault(key, job)
        except Exception as e:  # one board failing shouldn't stop the search
            log.warning("Job source %s failed: %s", name, e)
            errors.append(f"{SOURCES[name]['label']}: {e}")
    if not found and errors:
        raise JobSourceError("All job sources failed - " + "; ".join(errors))
    return list(found.values())


# --------------------------------------------------------------------------- manual input
def job_from_text(description: str, title: str = "Pasted job", company: str = "Unknown", url: str = "") -> JobPosting:
    digest = hashlib.sha1(description.encode()).hexdigest()[:10]
    return JobPosting(
        id=f"manual-{digest}", source="manual", title=title, company=company, url=url, description=description
    )


def job_from_file(data: bytes, filename: str, title: str = "", company: str = "Unknown") -> JobPosting:
    """Job description uploaded as PDF, DOCX, TXT or MD."""
    text = extract_text(data, filename, min_chars=50)
    return job_from_text(text, title=title or filename.rsplit(".", 1)[0], company=company)
