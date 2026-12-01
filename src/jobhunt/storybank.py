"""Story bank: your STAR stories (Situation, Task, Action, Result).

Stories are evidence the agents can use beyond the resume's one-line bullets:
the Fit Scorer and Interviewer retrieve them, and the Tailor and Truth Critic treat
them as verified facts. AI-drafted stories are marked as drafts until you review them.
"""

from __future__ import annotations

import json
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, Field


class StoryDraft(BaseModel):
    """What the Storyteller agent returns (also the editable fields)."""

    title: str = Field(description="Short name, e.g. 'Cut API latency 5x with Redis caching'")
    situation: str = Field(description="Context: where, when, what was going on")
    task: str = Field(description="What you were responsible for")
    action: str = Field(description="What YOU did, step by step")
    result: str = Field(description="Outcome, with the numbers from the resume; empty if the resume has none")
    skills: list[str] = Field(description="Skills this story demonstrates")


class StoryDrafts(BaseModel):
    stories: list[StoryDraft]


class Story(StoryDraft):
    id: str
    source: Literal["user", "ai"] = "user"
    reviewed: bool = True
    updated_at: str = ""

    def as_text(self) -> str:
        return (f"STORY: {self.title}\nSituation: {self.situation}\nTask: {self.task}\n"
                f"Action: {self.action}\nResult: {self.result}\nSkills: {', '.join(self.skills)}")


class StoryBank:
    def __init__(self, path: str | Path):
        self.path = Path(path)

    def list(self) -> list[Story]:
        try:
            data = json.loads(self.path.read_text(encoding="utf-8"))
        except (FileNotFoundError, json.JSONDecodeError):
            return []
        return [Story.model_validate(s) for s in data]

    def _save(self, stories: list[Story]) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.path.write_text(json.dumps([s.model_dump() for s in stories], indent=1), encoding="utf-8")

    def get(self, story_id: str) -> Story | None:
        return next((s for s in self.list() if s.id == story_id), None)

    def add(self, draft: StoryDraft, source: Literal["user", "ai"] = "user") -> Story:
        story = Story(**draft.model_dump(), id=uuid.uuid4().hex[:8], source=source,
                      reviewed=source == "user", updated_at=_now())
        self._save(self.list() + [story])
        return story

    def update(self, story_id: str, draft: StoryDraft) -> Story:
        stories = self.list()
        for i, s in enumerate(stories):
            if s.id == story_id:
                stories[i] = Story(**draft.model_dump(), id=s.id, source=s.source, reviewed=True, updated_at=_now())
                self._save(stories)
                return stories[i]
        raise KeyError(f"No story with id {story_id}")

    def delete(self, story_id: str) -> bool:
        stories = self.list()
        kept = [s for s in stories if s.id != story_id]
        self._save(kept)
        return len(kept) < len(stories)

    def documents(self) -> dict[str, str]:
        """One retrieval document per story, keyed by a readable source label."""
        return {f"story: {s.title}": s.as_text() for s in self.list()}


def _now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")
