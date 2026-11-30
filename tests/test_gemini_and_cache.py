"""Gemini provider, disk cache, usage tracking and free-tier defaults - all offline."""

from __future__ import annotations

from types import SimpleNamespace

import pytest
from google.genai import errors

from jobhunt.config import Settings
from jobhunt.llm import CachedLLM, GeminiLLM, LLMRefusal, QuotaExhausted, UsageTracker
from jobhunt.schemas import FitReport

FIT_JSON = ('{"score": 75, "verdict": "good", "matched_skills": ["Python"], "missing_skills": [], '
            '"strengths": ["x"], "gaps": [], "advice": "Apply"}')


def ok_response(text=FIT_JSON, finish="STOP"):
    return SimpleNamespace(text=text, parsed=None, prompt_feedback=None,
                           candidates=[SimpleNamespace(finish_reason=finish)])


class FakeModels:
    def __init__(self, outcomes):
        self.outcomes = list(outcomes)
        self.calls = []

    def generate_content(self, *, model, contents, config):
        self.calls.append({"model": model, "contents": contents, "config": config})
        out = self.outcomes.pop(0)
        if isinstance(out, Exception):
            raise out
        return out


def gemini(tmp_path, outcomes, **cfg_kw):
    cfg = Settings(provider="gemini", data_dir=tmp_path, gemini_rpm=0, **cfg_kw)
    models = FakeModels(outcomes)
    llm = GeminiLLM(cfg, client=SimpleNamespace(models=models), usage=UsageTracker(cfg.usage_path))
    return llm, models, cfg


def test_free_tier_defaults(tmp_path):
    g = Settings(provider="gemini", data_dir=tmp_path)
    c = Settings(provider="anthropic", data_dir=tmp_path)
    assert (g.max_llm_matches, g.max_parallel_agents, g.max_revisions) == (3, 1, 1)
    assert (c.max_llm_matches, c.max_parallel_agents, c.max_revisions) == (8, 4, 2)


def test_gemini_structured_and_model_routing(tmp_path):
    llm, models, cfg = gemini(tmp_path, [ok_response(), ok_response()])
    assert llm.structured(system="s", prompt="p", schema=FitReport, effort="low").score == 75
    llm.structured(system="s", prompt="p", schema=FitReport, effort="high")
    assert [c["model"] for c in models.calls] == [cfg.gemini_fast_model, cfg.gemini_model]
    config = models.calls[0]["config"]
    assert config.response_mime_type == "application/json" and config.system_instruction == "s"
    assert UsageTracker(cfg.usage_path).get_today() == {cfg.gemini_fast_model: 1, cfg.gemini_model: 1}


def test_gemini_daily_quota_stops_cleanly(tmp_path):
    err = errors.ClientError(429, {"error": {"code": 429, "status": "RESOURCE_EXHAUSTED", "message": "quota",
                                             "details": [{"violations": [{"quotaId": "GenerateRequestsPerDayPerProjectPerModel-FreeTier"}]}]}})
    llm, models, _ = gemini(tmp_path, [err])
    with pytest.raises(QuotaExhausted):
        llm.structured(system="s", prompt="p", schema=FitReport)
    assert len(models.calls) == 1  # no pointless retries on a daily cap


def test_gemini_retries_per_minute_limit(tmp_path, monkeypatch):
    monkeypatch.setattr("jobhunt.llm.time.sleep", lambda s: None)
    err = errors.ClientError(429, {"error": {"code": 429, "status": "RESOURCE_EXHAUSTED", "message": "rpm",
                                             "details": [{"retryDelay": "3s"}]}})
    llm, models, _ = gemini(tmp_path, [err, ok_response()])
    assert llm.structured(system="s", prompt="p", schema=FitReport).score == 75
    assert len(models.calls) == 2


def test_gemini_safety_block(tmp_path):
    llm, _, _ = gemini(tmp_path, [ok_response(text="", finish="SAFETY")])
    with pytest.raises(LLMRefusal):
        llm.structured(system="s", prompt="p", schema=FitReport)


def test_cache_avoids_second_call(tmp_path):
    llm, models, cfg = gemini(tmp_path, [ok_response()])
    cached = CachedLLM(llm, cfg.cache_dir, "gemini:test", UsageTracker(cfg.usage_path))
    a = cached.structured(system="s", prompt="same", schema=FitReport)
    b = cached.structured(system="s", prompt="same", schema=FitReport)  # FakeModels would raise if called again
    assert a == b and len(models.calls) == 1
    assert UsageTracker(cfg.usage_path).get_today()["gemini:test (cached)"] == 1


def test_overloaded_model_falls_back_to_other_model(tmp_path, monkeypatch):
    monkeypatch.setattr("jobhunt.llm.time.sleep", lambda s: None)
    busy = errors.ServerError(503, {"error": {"code": 503, "status": "UNAVAILABLE", "message": "high demand"}})
    llm, models, cfg = gemini(tmp_path, [busy] * 4 + [ok_response()])
    assert llm.structured(system="s", prompt="p", schema=FitReport, effort="high").score == 75
    used = [c["model"] for c in models.calls]
    assert used[:4] == [cfg.gemini_model] * 4 and used[-1] == cfg.gemini_fast_model
