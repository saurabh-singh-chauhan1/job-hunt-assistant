"""Checks the exact request ClaudeLLM sends, using a mocked HTTP transport (no API key needed)."""

from __future__ import annotations

import json

import anthropic
import httpx2 as httpx
import pytest

from jobhunt.llm import ClaudeLLM, LLMRefusal
from jobhunt.schemas import FitReport

FIT = {"score": 80, "verdict": "good", "matched_skills": ["Python"], "missing_skills": [],
       "strengths": ["x"], "gaps": [], "advice": "Apply"}


def make_llm(stop_reason="end_turn", stop_details=None):
    seen = {}

    def handler(request: httpx.Request) -> httpx.Response:
        seen["body"] = json.loads(request.content)
        seen["headers"] = request.headers
        return httpx.Response(200, json={
            "id": "msg_1", "type": "message", "role": "assistant", "model": "claude-opus-5-5",
            "content": [{"type": "text", "text": json.dumps(FIT)}] if stop_reason != "refusal" else [],
            "stop_reason": stop_reason, "stop_sequence": None, "stop_details": stop_details,
            "usage": {"input_tokens": 10, "output_tokens": 10},
        })

    client = anthropic.Anthropic(api_key="test", http_client=anthropic.DefaultHttpxClient(transport=httpx.MockTransport(handler)))
    return ClaudeLLM(model="claude-opus-5-5", client=client), seen


def test_request_shape():
    llm, seen = make_llm()
    fit = llm.structured(system="sys", prompt="hi", schema=FitReport, effort="low")
    assert fit.score == 80
    body = seen["body"]
    assert body["model"] == "claude-opus-5-5"
    assert body["fallbacks"] == "default"
    assert "server-side-fallback-2026-07-01" in seen["headers"]["anthropic-beta"]
    assert body["output_config"]["effort"] == "low"
    assert body["output_config"]["format"]["type"] == "json_schema"
    assert body["system"][0]["cache_control"] == {"type": "ephemeral"}
    assert "thinking" not in body  # Opus 5.5: thinking is always on; effort controls depth


def test_refusal_raises():
    llm, _ = make_llm("refusal", {"type": "refusal", "category": None, "explanation": None})
    with pytest.raises(LLMRefusal):
        llm.structured(system="s", prompt="p", schema=FitReport)
