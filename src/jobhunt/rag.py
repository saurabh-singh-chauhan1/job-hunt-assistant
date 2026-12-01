"""Retrieval over the candidate's own material (resume, extra notes, story bank).

Agents ask "what evidence do I have for X?" and get the most relevant chunks back,
so prompts stay grounded and small.

Two retrievers share one interface (`search`, `context`):
- Retriever        - BM25 keyword search. Exact terms ("PyTorch", "FastAPI").
- HybridRetriever  - BM25 + dense embeddings in Chroma, merged with Reciprocal Rank Fusion.
                     Also finds meaning matches ("LLM Q&A over documents" -> "RAG chatbot").
                     Embeddings run locally (Chroma's ONNX all-MiniLM-L6-v2), so no API quota is used.
"""

from __future__ import annotations

import logging
import re
import uuid
from dataclasses import dataclass

from rank_bm25 import BM25Okapi

log = logging.getLogger(__name__)

_TOKEN = re.compile(r"[a-z0-9][a-z0-9+#.\-]*")
_STOP = set(
    "a an and are as at be by for from has have in is it its of on or our that the this to was were will with you your we "
    "they their them i my me who what when where how all any can our us".split()
)


def tokenize(text: str) -> list[str]:
    return [t.strip(".-") for t in _TOKEN.findall(text.lower()) if t not in _STOP and len(t) > 1]


@dataclass
class Chunk:
    text: str
    source: str


def chunk_text(text: str, source: str, max_chars: int = 350) -> list[Chunk]:
    """Split on blank lines / bullets, then pack lines into chunks of ~max_chars."""
    lines = [ln.strip() for ln in re.split(r"\n+", text) if ln.strip()]
    chunks, buf = [], ""
    for line in lines:
        if buf and len(buf) + len(line) > max_chars:
            chunks.append(Chunk(buf.strip(), source))
            buf = ""
        buf += line + "\n"
    if buf.strip():
        chunks.append(Chunk(buf.strip(), source))
    return chunks


class Retriever:
    """BM25 keyword retriever."""

    mode = "BM25 keyword"

    def __init__(self, chunks: list[Chunk]):
        if not chunks:
            raise ValueError("Retriever needs at least one chunk")
        self.chunks = chunks
        self._bm25 = BM25Okapi([tokenize(c.text) or ["_"] for c in chunks])

    @classmethod
    def from_documents(cls, docs: dict[str, str], whole: dict[str, str] | None = None, **kw) -> "Retriever":
        """`docs` are split into chunks; `whole` items (e.g. stories) are kept as one chunk each."""
        chunks: list[Chunk] = []
        for source, text in docs.items():
            if text.strip():
                chunks.extend(chunk_text(text, source))
        for source, text in (whole or {}).items():
            if text.strip():
                chunks.append(Chunk(text.strip(), source))
        return cls(chunks, **kw)

    def rank(self, query: str) -> list[int]:
        scores = self._bm25.get_scores(tokenize(query))
        return [i for i in sorted(range(len(self.chunks)), key=lambda i: scores[i], reverse=True) if scores[i] > 0]

    def search(self, query: str, k: int = 5) -> list[Chunk]:
        hits = [self.chunks[i] for i in self.rank(query)[:k]]
        return hits or self.chunks[:k]

    def context(self, query: str, k: int = 6) -> str:
        return "\n---\n".join(f"[{c.source}]\n{c.text}" for c in self.search(query, k))


def default_embedding_function():
    from chromadb.utils import embedding_functions

    return embedding_functions.DefaultEmbeddingFunction()  # local ONNX all-MiniLM-L6-v2 (~80 MB, cached)


class HybridRetriever(Retriever):
    """BM25 + dense vectors, fused with Reciprocal Rank Fusion (score = sum 1 / (rrf_k + rank))."""

    mode = "Hybrid (BM25 + embeddings)"

    def __init__(self, chunks: list[Chunk], embedding_function=None, rrf_k: int = 60):
        super().__init__(chunks)
        import chromadb
        from chromadb.config import Settings

        self.rrf_k = rrf_k
        client = chromadb.EphemeralClient(Settings(anonymized_telemetry=False))
        self._col = client.create_collection(
            f"jobhunt_{uuid.uuid4().hex[:12]}",
            embedding_function=embedding_function or default_embedding_function(),
            metadata={"hnsw:space": "cosine"},
        )
        self._col.add(ids=[str(i) for i in range(len(chunks))], documents=[c.text for c in chunks],
                      metadatas=[{"source": c.source} for c in chunks])

    def dense_rank(self, query: str, n: int) -> list[int]:
        res = self._col.query(query_texts=[query], n_results=min(n, len(self.chunks)))
        return [int(i) for i in res["ids"][0]]

    def search(self, query: str, k: int = 5) -> list[Chunk]:
        n = max(k * 3, 10)
        fused: dict[int, float] = {}
        for ranking in (self.rank(query)[:n], self.dense_rank(query, n)):
            for pos, idx in enumerate(ranking):
                fused[idx] = fused.get(idx, 0.0) + 1.0 / (self.rrf_k + pos + 1)
        order = sorted(fused, key=fused.get, reverse=True)
        return [self.chunks[i] for i in order[:k]] or self.chunks[:k]


def build_retriever(docs: dict[str, str], whole: dict[str, str] | None = None, mode: str = "hybrid") -> Retriever:
    """Hybrid when possible; falls back to BM25 if Chroma or the embedding model is unavailable."""
    if mode == "hybrid":
        try:
            return HybridRetriever.from_documents(docs, whole)
        except Exception as e:  # e.g. offline on first run, before the model is cached
            log.warning("Embedding retrieval unavailable (%s); using BM25 only.", e)
    return Retriever.from_documents(docs, whole)


def keyword_overlap(candidate_skills: list[str], text: str) -> float:
    """Cheap 0-100 pre-filter score: share of the candidate's skills mentioned in a job."""
    if not candidate_skills:
        return 0.0
    haystack = " " + " ".join(tokenize(text)) + " "
    hits = sum(1 for s in candidate_skills if f" {' '.join(tokenize(s))} " in haystack)
    return round(100 * hits / len(candidate_skills), 1)
