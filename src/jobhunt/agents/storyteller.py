"""Storyteller agent: drafts STAR interview stories from the resume.

Drafts only restate what the resume says (no invented numbers or events); gaps are
left empty for you to fill in. They are saved as unreviewed drafts in the story bank.
"""

from __future__ import annotations

from ..llm import LLM
from ..schemas import CandidateProfile
from ..storybank import StoryDraft, StoryDrafts

SYSTEM = """You help a job seeker prepare STAR stories (Situation, Task, Action, Result) for interviews.
Turn the most interview-worthy achievements and projects in the resume into STAR stories.
Rules:
- Use only facts stated in the resume (and the candidate's notes). Never invent numbers, tools, team sizes,
  employers or outcomes. If a part of the STAR is not in the resume, leave that field as an empty string -
  the candidate will fill it in.
- Write in first person ("I built..."), plain and specific.
- Prefer stories that show different skills (technical depth, ownership, teamwork, learning, impact).
- Skip anything already covered by an existing story."""


def draft_stories(llm: LLM, resume_text: str, profile: CandidateProfile, existing_titles: list[str],
                  notes: str = "", count: int = 4) -> list[StoryDraft]:
    prompt = (
        f"<resume>\n{resume_text}\n</resume>\n"
        + (f"<candidate_notes>\n{notes}\n</candidate_notes>\n" if notes.strip() else "")
        + f"<target_roles>{', '.join(profile.target_roles)}</target_roles>\n"
        + f"<existing_stories>{'; '.join(existing_titles) or 'none'}</existing_stories>\n\n"
        + f"Draft up to {count} new STAR stories."
    )
    result = llm.structured(system=SYSTEM, prompt=prompt, schema=StoryDrafts, effort="high")
    return result.stories[:count]
