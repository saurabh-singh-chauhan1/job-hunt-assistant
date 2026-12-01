"""Phase 2: hybrid retrieval (BM25 + embeddings, RRF) and the story bank."""

from __future__ import annotations

import pytest
from chromadb import Documents, EmbeddingFunction, Embeddings

from conftest import FakeLLM
from jobhunt.orchestrator import JobHuntAssistant
from jobhunt.rag import HybridRetriever, Retriever, build_retriever
from jobhunt.storybank import StoryBank, StoryDraft

# Tiny deterministic "semantic" space: each text is scored on 3 concepts.
CONCEPTS = {
    "llm": ["rag", "retrieval", "llm", "chatbot", "question", "answering", "documents", "assistant"],
    "ml": ["churn", "model", "scikit", "predict", "classifier", "auc"],
    "ops": ["docker", "kubernetes", "deploy", "ecs", "ci"],
}


class ConceptEmbedding(EmbeddingFunction):
    def __init__(self):
        pass

    def __call__(self, input: Documents) -> Embeddings:
        out = []
        for text in input:
            words = text.lower().replace("-", " ").split()
            out.append([float(sum(w.strip(".,") in vocab for w in words)) + 0.01 for vocab in CONCEPTS.values()])
        return out

    @staticmethod
    def name() -> str:
        return "concept-test"

    def get_config(self) -> dict:
        return {}

    @staticmethod
    def build_from_config(config):
        return ConceptEmbedding()


DOCS = {"resume": "Built a RAG chatbot over help-centre articles with pgvector.\n\n"
                  "Trained a churn model with scikit-learn, AUC 0.84.\n\n"
                  "Migrated 9 services to ECS with Docker."}


def test_hybrid_finds_meaning_match_bm25_misses():
    query = "LLM question answering for documents"  # shares no words with the RAG bullet
    bm25 = Retriever.from_documents({}, whole={f"c{i}": t for i, t in enumerate(DOCS["resume"].split("\n\n"))})
    assert bm25.rank(query) == []  # keyword search finds nothing
    hybrid = HybridRetriever.from_documents({}, whole={f"c{i}": t for i, t in enumerate(DOCS["resume"].split("\n\n"))},
                                            embedding_function=ConceptEmbedding())
    assert "RAG chatbot" in hybrid.search(query, k=1)[0].text


def test_rrf_rewards_agreement():
    whole = {"a": "Docker deploy on ECS", "b": "churn model scikit", "c": "RAG chatbot documents"}
    hybrid = HybridRetriever.from_documents({}, whole=whole, embedding_function=ConceptEmbedding())
    assert hybrid.search("docker deploy", k=1)[0].source == "a"  # top in both rankings


def test_build_retriever_falls_back_to_bm25(monkeypatch):
    def boom(*a, **k):
        raise RuntimeError("offline")

    monkeypatch.setattr("jobhunt.rag.default_embedding_function", boom)
    r = build_retriever(DOCS, mode="hybrid")
    assert type(r) is Retriever and r.mode == "BM25 keyword"
    assert type(build_retriever(DOCS, mode="bm25")) is Retriever


def test_story_bank_crud(tmp_path):
    bank = StoryBank(tmp_path / "stories.json")
    draft = StoryDraft(title="T", situation="S", task="Tk", action="A", result="R", skills=["Python"])
    s = bank.add(draft)
    assert s.reviewed and s.source == "user" and bank.get(s.id).title == "T"
    ai = bank.add(draft.model_copy(update={"title": "AI one"}), source="ai")
    assert not ai.reviewed
    edited = bank.update(ai.id, draft.model_copy(update={"title": "AI edited"}))
    assert edited.reviewed and edited.source == "ai"
    assert set(bank.documents()) == {"story: T", "story: AI edited"}
    assert bank.delete(s.id) and not bank.delete("nope")
    with pytest.raises(KeyError):
        bank.update("nope", draft)


def test_stories_feed_retrieval_tailoring_and_drafting(cfg, resume_text, jd_text):
    from jobhunt.agents import scout

    llm = FakeLLM()
    a = JobHuntAssistant(llm=llm, cfg=cfg)
    a.set_resume(resume_text)
    a.add_story(StoryDraft(title="Hackathon win", situation="Smart India Hackathon 2024",
                           task="Build a crop disease detector", action="I trained a CNN in PyTorch",
                           result="Won first prize", skills=["PyTorch", "CNN"]))
    # retrieval sees the story (BM25 in tests)
    hit = a.retriever.search("crop disease CNN hackathon", k=1)[0]
    assert hit.source == "story: Hackathon win"
    # the Storyteller drafts are saved as unreviewed AI drafts and indexed
    drafted = a.draft_stories()
    assert drafted[0].source == "ai" and not drafted[0].reviewed
    assert any(c.source == "story: RAG support assistant" for c in a.retriever.chunks)
    # tailoring and fact-checking see the stories as verified facts
    a.prepare_application(scout.job_from_text(jd_text))
    critic_prompt = [c for c in llm.calls if c["schema"] == "Critique"][-1]["prompt"]
    assert "CANDIDATE'S STORY BANK" in critic_prompt and "Won first prize" in critic_prompt
    # deleting re-indexes
    hack = next(s for s in a.stories.list() if s.title == "Hackathon win")
    a.delete_story(hack.id)
    assert all(c.source != "story: Hackathon win" for c in a.retriever.chunks)
