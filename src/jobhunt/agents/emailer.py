"""Email Writer agent: short, specific job-search emails grounded in your real application data."""

from __future__ import annotations

from pydantic import BaseModel, Field

from ..llm import LLM
from ..schemas import CandidateProfile

KINDS = {
    "follow_up": "Polite follow-up on an application with no response yet: restate interest and one strong fit point.",
    "thank_you": "Thank-you email within 24 hours after an interview: thank them, recall one specific topic "
                 "from the interview (from the notes if given), restate fit in one line.",
    "referral": "Short message to a recruiter or employee asking for a referral or a quick chat about the role.",
    "accept_offer": "Accept the job offer warmly and confirm next steps.",
    "decline_offer": "Decline the offer graciously and keep the door open.",
    "withdraw": "Withdraw the application politely.",
}
LABELS = {
    "follow_up": "Follow-up (no response yet)", "thank_you": "Thank-you after interview",
    "referral": "Ask for a referral / chat", "accept_offer": "Accept offer",
    "decline_offer": "Decline offer", "withdraw": "Withdraw application",
}

SYSTEM = """You write job-search emails for the candidate.
- 80-160 words, warm but professional, plain text, no placeholders like [Name] unless the recipient's name is
  unknown - then use a neutral greeting ("Hello," / "Dear Hiring Team,").
- Be specific to the company and role. Use only facts about the candidate that appear in the profile or notes.
- End with the candidate's name. No subject line inside the body."""


class EmailDraft(BaseModel):
    subject: str
    body: str = Field(description="Email body only, plain text, ending with the candidate's name")


def draft_email(llm: LLM, kind: str, profile: CandidateProfile, title: str, company: str,
                recipient_name: str = "", notes: str = "", fit_summary: str = "") -> EmailDraft:
    if kind not in KINDS:
        raise ValueError(f"Unknown email type {kind!r}; choose from {list(KINDS)}")
    prompt = (
        f"<email_type>{KINDS[kind]}</email_type>\n"
        f"<role>{title} at {company}</role>\n"
        f"<recipient>{recipient_name or 'unknown'}</recipient>\n"
        f"<candidate>{profile.model_dump_json(include={'name', 'headline', 'skills', 'email'})}</candidate>\n"
        + (f"<why_good_fit>{fit_summary}</why_good_fit>\n" if fit_summary else "")
        + (f"<notes>{notes}</notes>\n" if notes.strip() else "")
        + "\nWrite the email."
    )
    return llm.structured(system=SYSTEM, prompt=prompt, schema=EmailDraft, effort="medium")
