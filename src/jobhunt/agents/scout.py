"""Job Scout agent: searches Indian job listings, or takes a job description you paste or upload.

Default sources (free, no API key):
- himalayas - Himalayas.app remote jobs open to candidates in India, with full descriptions.
- jobicy    - Jobicy remote jobs for India / APAC.
Optional sources:
- google  - Google Search through Gemini "grounding" (Naukri, LinkedIn, Indeed...). Uses GEMINI_API_KEY but the
            Gemini FREE tier has no search quota, so it is off unless JOBHUNT_GOOGLE_SEARCH=1 (paid tier).
            Every job must come from a site Google actually returned, so the model can't invent listings.
- adzuna / jsearch - need their own free API keys in .env (skipped without one):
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
import json
import logging
import os
import re
from urllib.parse import urlparse

import httpx2 as httpx

from ..config import settings  # noqa: F401  (loads .env so the key checks below work)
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


# --------------------------------------------------------------------------- Google Search (via Gemini)
GOOGLE_SYSTEM = """You find real, currently open job postings in India using Google Search.
Search job sites such as naukri.com, linkedin.com/jobs, indeed.co.in, foundit.in, instahyre.com, wellfound.com,
cutshort.io and company career pages. Only include postings you actually found in the search results, posted
within roughly the last 30 days. Never invent a job, company or URL.
Reply with ONLY a JSON array (no prose, no markdown fences). Each item:
{"title": str, "company": str, "location": str, "url": str (the posting's URL from the results),
 "site": str (domain, e.g. "naukri.com"), "posted": str (as shown, or ""),
 "summary": str (80-150 words: role, key responsibilities, required skills, experience level)}"""


def _domain(url_or_host: str) -> str:
    host = urlparse(url_or_host).netloc if "://" in url_or_host else url_or_host
    host = host.lower().split(":")[0]
    return host[4:] if host.startswith("www.") else host


def _same_site(a: str, b: str) -> bool:
    a, b = _domain(a), _domain(b)
    return bool(a and b) and (a == b or a.endswith("." + b) or b.endswith("." + a))


def search_google(query: str, location: str = "", limit: int = 15) -> list[JobPosting]:
    from ..llm import GeminiLLM, UsageTracker

    where = location or "India"
    prompt = (f"Find up to {limit} open job postings for: {query}\nLocation: {where}\n"
              "Prefer postings that list responsibilities and requirements.")
    llm = GeminiLLM(settings, usage=UsageTracker(settings.usage_path))
    text, sources = llm.search_web(system=GOOGLE_SYSTEM, prompt=prompt)
    if not sources:
        raise JobSourceError("Google Search returned no verifiable sources - try different keywords.")
    match = re.search(r"\[.*\]", text, re.S)
    try:
        items = json.loads(match.group(0)) if match else []
    except json.JSONDecodeError:
        items = []
    jobs = []
    for it in items if isinstance(items, list) else []:
        if not isinstance(it, dict) or not it.get("title"):
            continue
        url, site = str(it.get("url", "")), str(it.get("site", "")) or _domain(str(it.get("url", "")))
        src = next((s for s in sources if _same_site(site, s["domain"]) or _same_site(url, s["domain"])), None)
        if src is None:  # not backed by a real search result -> drop it
            continue
        if not _same_site(url, src["domain"]):
            url = src["uri"]
        jobs.append(JobPosting(
            id="google-" + hashlib.sha1(f"{it['title']}|{it.get('company', '')}|{url}".encode()).hexdigest()[:12],
            source=_domain(site) or src["domain"],
            title=str(it["title"]),
            company=str(it.get("company", "")),
            location=str(it.get("location", "")) or where,
            url=url,
            description=str(it.get("summary", "")),
            tags=[t for t in [str(it.get("posted", "")), "via Google Search"] if t],
        ))
    return jobs[:limit]


# --------------------------------------------------------------------------- Himalayas (no key)
def search_himalayas(query: str, location: str = "", limit: int = 20) -> list[JobPosting]:
    """Remote jobs that accept candidates in India. `location` is ignored (all jobs are remote)."""
    data = _get_json("https://himalayas.app/jobs/api/search", {"q": query, "country": "India"})
    jobs = []
    for j in data.get("jobs", []):
        allowed = j.get("locationRestrictions") or []
        if allowed and "India" not in allowed:
            continue
        salary = ""
        if j.get("minSalary") and j.get("currency"):
            salary = f"{j['currency']} {int(j['minSalary']):,}" + (f"-{int(j['maxSalary']):,}" if j.get("maxSalary") else "")
        jobs.append(JobPosting(
            id=f"himalayas-{hashlib.sha1(str(j.get('guid') or j.get('applicationLink')).encode()).hexdigest()[:12]}",
            source="Himalayas",
            title=html_to_text(j.get("title", "")),
            company=html_to_text(j.get("companyName", "")),
            location="Remote · India" if allowed else "Remote · Worldwide",
            url=j.get("applicationLink", ""),
            description=html_to_text(j.get("description") or j.get("excerpt") or ""),
            tags=[t for t in [j.get("employmentType") or "", j.get("seniority") and str(j["seniority"]) or "", salary] if t],
        ))
    return jobs[:limit]


# --------------------------------------------------------------------------- Jobicy (no key)
def search_jobicy(query: str, location: str = "", limit: int = 20) -> list[JobPosting]:
    """Remote jobs for India (falls back to APAC-wide). `location` is ignored."""
    jobs: list[JobPosting] = []
    for geo in ("india", "apac"):
        data = _get_json("https://jobicy.com/api/v2/remote-jobs", {"count": 50, "geo": geo, "tag": query})
        for j in data.get("jobs", []) or []:
            jobs.append(JobPosting(
                id=f"jobicy-{j.get('id')}",
                source="Jobicy",
                title=html_to_text(j.get("jobTitle", "")),
                company=html_to_text(j.get("companyName", "")),
                location=f"Remote · {j.get('jobGeo', '')}".strip(" ·"),
                url=j.get("url", ""),
                description=html_to_text(j.get("jobDescription") or j.get("jobExcerpt") or ""),
                tags=[t for t in [str(j.get("jobLevel") or ""), ", ".join(j.get("jobType") or [])
                                  if isinstance(j.get("jobType"), list) else str(j.get("jobType") or "")] if t],
            ))
        if len(jobs) >= 5:
            break
    return jobs[:limit]


SOURCES = {
    "himalayas": {"label": "Himalayas (remote jobs open to India, no key)", "fn": search_himalayas, "env": []},
    "jobicy": {"label": "Jobicy (remote India/APAC jobs, no key)", "fn": search_jobicy, "env": []},
    "google": {"label": "Google Search via Gemini (paid tier only)", "fn": search_google,
               "env": ["GEMINI_API_KEY"]},
    "adzuna": {"label": "Adzuna India", "fn": search_adzuna, "env": ["ADZUNA_APP_ID", "ADZUNA_APP_KEY"]},
    "jsearch": {"label": "JSearch (Naukri, LinkedIn, Indeed… via Google Jobs)", "fn": search_jsearch,
                "env": ["RAPIDAPI_KEY"]},
}


def configured_sources() -> list[str]:
    def has_key(name: str, src: dict) -> bool:
        if name == "google":  # needs the Gemini key AND an explicit opt-in (no search quota on the free tier)
            return os.getenv("JOBHUNT_GOOGLE_SEARCH") == "1" and bool(
                os.getenv("GEMINI_API_KEY") or os.getenv("GOOGLE_API_KEY"))
        return all(os.getenv(e) for e in src["env"])

    return [name for name, s in SOURCES.items() if has_key(name, s)]


def search_jobs(query: str, location: str = "", sources: list[str] | None = None,
                limit_per_source: int = 20) -> list[JobPosting]:
    available = configured_sources()
    wanted = [s for s in (sources or available) if s in SOURCES]
    if not available:
        raise JobSourceError(
            "No job source available - paste or upload a job description instead."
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


# --------------------------------------------------------------------------- job-site search links
def _slug(text: str) -> str:
    return re.sub(r"[^a-z0-9]+", "-", text.lower()).strip("-")


def site_search_links(query: str, location: str = "", experience: int | None = None,
                      days: int = 7) -> list[dict]:
    """Ready-made search URLs for Indian job sites. They open in the user's browser - nothing is
    scraped, so they can't be blocked. `experience` = years (0 = fresher); `days` = posted within."""
    from urllib.parse import quote_plus

    q, loc = query.strip(), location.strip()
    qp, lp = quote_plus(q), quote_plus(loc)
    links = []

    naukri = f"https://www.naukri.com/{_slug(q)}-jobs" + (f"-in-{_slug(loc)}" if loc else "")
    params = [f"k={qp}"] + ([f"l={lp}"] if loc else []) + ([f"experience={experience}"] if experience is not None else [])
    params.append(f"jobAge={days}")
    links.append({"site": "Naukri", "url": f"{naukri}?{'&'.join(params)}"})

    li = f"https://www.linkedin.com/jobs/search/?keywords={qp}&location={quote_plus(loc or 'India')}" \
         f"&f_TPR=r{days * 86400}"
    if experience is not None:
        li += "&f_E=" + ("1%2C2" if experience <= 1 else "2%2C3" if experience <= 4 else "4")
    links.append({"site": "LinkedIn", "url": li})

    links.append({"site": "Indeed", "url": f"https://in.indeed.com/jobs?q={qp}&l={lp}&fromage={days}"})
    links.append({"site": "Foundit", "url": f"https://www.foundit.in/srp/results?query={qp}"
                                            + (f"&locations={lp}" if loc else "")
                                            + (f"&experienceRanges={experience}~{experience}" if experience is not None else "")})
    links.append({"site": "Internshala", "url": f"https://internshala.com/jobs/{_slug(q)}-jobs"
                                                + (f"-in-{_slug(loc)}" if loc else "") + "/"})
    links.append({"site": "Google Jobs", "url": "https://www.google.com/search?ibp=htl;jobs&q="
                                                + quote_plus(f"{q} jobs" + (f" in {loc}" if loc else " in India"))})
    return links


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
