"""Retrieval over the candidate's own material (resume + extra notes).

Agents ask "what evidence do I have for X?" and get the most relevant resume
chunks back, so prompts stay grounded and small. BM25 keeps Phase 1 free of
embedding services; the `Retriever` interface lets a vector store replace it later.
"""

from __future__ import annotations

import re
from dataclasses import dataclass

from rank_bm25 import BM25Okapi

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


def chunk_text(text: str, source: str, max_chars: int = 600) -> list[Chunk]:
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
    def __init__(self, chunks: list[Chunk]):
        if not chunks:
            raise ValueError("Retriever needs at least one chunk")
        self.chunks = chunks
        self._bm25 = BM25Okapi([tokenize(c.text) or ["_"] for c in chunks])

    @classmethod
    def from_documents(cls, docs: dict[str, str]) -> "Retriever":
        chunks: list[Chunk] = []
        for source, text in docs.items():
            chunks.extend(chunk_text(text, source))
        return cls(chunks)

    def search(self, query: str, k: int = 5) -> list[Chunk]:
        scores = self._bm25.get_scores(tokenize(query))
        ranked = sorted(range(len(self.chunks)), key=lambda i: scores[i], reverse=True)
        hits = [self.chunks[i] for i in ranked[:k] if scores[i] > 0]
        return hits or self.chunks[:k]

    def context(self, query: str, k: int = 6) -> str:
        return "\n---\n".join(f"[{c.source}]\n{c.text}" for c in self.search(query, k))


def keyword_overlap(candidate_skills: list[str], text: str) -> float:
    """Cheap 0-100 pre-filter score: share of the candidate's skills mentioned in a job."""
    if not candidate_skills:
        return 0.0
    haystack = " " + " ".join(tokenize(text)) + " "
    hits = sum(1 for s in candidate_skills if f" {' '.join(tokenize(s))} " in haystack)
    return round(100 * hits / len(candidate_skills), 1)
