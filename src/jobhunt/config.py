"""Central settings. Override any value with an environment variable (or a .env file).

Provider choice (JOBHUNT_PROVIDER):
  auto (default) -> Gemini if GEMINI_API_KEY is set, else Claude if ANTHROPIC_API_KEY is set
  gemini         -> Google Gemini API (has a free tier)
  anthropic      -> Claude API (paid)
"""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path

from dotenv import load_dotenv

load_dotenv()


def _env(name: str, default: str) -> str:
    return os.getenv(name) or default


def _detect_provider() -> str:
    p = _env("JOBHUNT_PROVIDER", "auto").lower()
    if p != "auto":
        return p
    if os.getenv("GEMINI_API_KEY") or os.getenv("GOOGLE_API_KEY"):
        return "gemini"
    return "anthropic"


@dataclass(frozen=True)
class Settings:
    provider: str = field(default_factory=_detect_provider)

    # Claude
    model: str = field(default_factory=lambda: _env("JOBHUNT_MODEL", "claude-opus-5-5"))

    # Gemini: the free tier gives each model its own small daily quota, so quick
    # extraction/scoring uses the lighter model and writing/fact-checking uses the stronger one.
    # gemini-3.8-flash is stronger but took ~5 min per fact-check on the free tier; 3.6-flash took ~12 s.
    gemini_model: str = field(default_factory=lambda: _env("JOBHUNT_GEMINI_MODEL", "gemini-3.6-flash"))
    gemini_fast_model: str = field(default_factory=lambda: _env("JOBHUNT_GEMINI_FAST_MODEL", "gemini-3.5-flash-lite"))
    gemini_rpm: int = field(default_factory=lambda: int(_env("JOBHUNT_GEMINI_RPM", "8")))
    # How much the model "thinks" before answering: minimal | low | medium | high | default.
    # Higher is slower (fact-checking at the model default took 3+ minutes per call).
    gemini_thinking: str = field(default_factory=lambda: _env("JOBHUNT_GEMINI_THINKING", "low").lower())
    gemini_timeout_s: int = field(default_factory=lambda: int(_env("JOBHUNT_GEMINI_TIMEOUT", "120")))

    data_dir: Path = field(default_factory=lambda: Path(_env("JOBHUNT_DATA_DIR", "data")))
    # hybrid = BM25 + local embeddings (Chroma, no API quota); bm25 = keywords only
    retrieval: str = field(default_factory=lambda: _env("JOBHUNT_RETRIEVAL", "hybrid").lower())
    # Cache every LLM response on disk so re-running a command costs no quota.
    cache_enabled: bool = field(default_factory=lambda: _env("JOBHUNT_CACHE", "1") != "0")

    # Free-tier-friendly defaults on Gemini; larger on Claude. Both overridable.
    max_llm_matches: int = field(default=-1)
    max_parallel_agents: int = field(default=-1)
    max_revisions: int = field(default=-1)

    def __post_init__(self):
        free = self.provider == "gemini"
        defaults = {
            "max_llm_matches": ("JOBHUNT_MAX_LLM_MATCHES", 3 if free else 8),
            "max_parallel_agents": ("JOBHUNT_PARALLEL", 1 if free else 4),
            "max_revisions": ("JOBHUNT_MAX_REVISIONS", 1 if free else 2),
        }
        for attr, (env, default) in defaults.items():
            if getattr(self, attr) < 0:
                object.__setattr__(self, attr, int(_env(env, str(default))))

    @property
    def profile_path(self) -> Path:
        return self.data_dir / "profile.json"

    @property
    def db_path(self) -> Path:
        return self.data_dir / "tracker.db"

    @property
    def outputs_dir(self) -> Path:
        return self.data_dir / "outputs"

    @property
    def stories_path(self) -> Path:
        return self.data_dir / "stories.json"

    @property
    def cache_dir(self) -> Path:
        return self.data_dir / "llm_cache"

    @property
    def usage_path(self) -> Path:
        return self.data_dir / "usage.json"

    def ensure_dirs(self) -> None:
        self.outputs_dir.mkdir(parents=True, exist_ok=True)


settings = Settings()
