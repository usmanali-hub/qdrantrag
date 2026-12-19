"""Retrievers: Qdrant dense search plus BM25 and brute-force baselines.

Every retriever returns chunk-level hits; ``rank_docs`` aggregates to a
document ranking (best chunk score per document) because the labelled
questions carry gold document ids.
"""

from __future__ import annotations

import math
import re
from collections import Counter, defaultdict

import numpy as np

from .chunking import Chunk
from .embedders import TfidfEmbedder
from .store import Hit, QdrantStore

TOKEN_RE = re.compile(r"[a-z0-9]+")


def tokenize(text: str) -> list[str]:
    return TOKEN_RE.findall(text.lower())


def rank_docs(hits: list[Hit]) -> list[str]:
    """Aggregate chunk hits to a document ranking by best chunk score."""
    best: dict[str, float] = {}
    for h in hits:
        if h.doc_id not in best or h.score > best[h.doc_id]:
            best[h.doc_id] = h.score
    return [doc for doc, _ in sorted(best.items(), key=lambda kv: -kv[1])]


class QdrantRetriever:
    """Dense search over TF-IDF vectors stored in Qdrant."""

    name = "qdrant"

    def __init__(self, store: QdrantStore, embedder: TfidfEmbedder):
        self.store = store
        self.embedder = embedder

    def search(self, query: str, limit: int = 20) -> list[Hit]:
        return self.store.search(self.embedder.embed_one(query), limit=limit)

    def rank(self, query: str, limit: int = 20) -> list[str]:
        return rank_docs(self.search(query, limit=limit))


class BruteForceRetriever:
    """Exact cosine search over the same vectors, in numpy, no index.

    This is the correctness baseline for Qdrant: on the same vectors it
    must return the same ranking (Qdrant in-memory search is also exact
    at this scale), so any disagreement is a bug, not an approximation.
    """

    name = "bruteforce"

    def __init__(self, chunks: list[Chunk], vectors: np.ndarray, embedder: TfidfEmbedder):
        self.chunks = chunks
        self.vectors = vectors
        self.embedder = embedder

    def search(self, query: str, limit: int = 20) -> list[Hit]:
        q = self.embedder.embed_one(query)
        scores = self.vectors @ q
        order = np.argsort(-scores)[:limit]
        return [
            Hit(
                doc_id=self.chunks[i].doc_id,
                chunk_id=self.chunks[i].chunk_id,
                start=self.chunks[i].start,
                end=self.chunks[i].end,
                text=self.chunks[i].text,
                score=float(scores[i]),
            )
            for i in order
        ]

    def rank(self, query: str, limit: int = 20) -> list[str]:
        return rank_docs(self.search(query, limit=limit))


class BM25Retriever:
    """Hand-written Okapi BM25 over chunks (k1=1.5, b=0.75)."""

    name = "bm25"

    def __init__(self, chunks: list[Chunk], k1: float = 1.5, b: float = 0.75):
        self.chunks = chunks
        self.k1 = k1
        self.b = b
        self.doc_tokens = [tokenize(c.text) for c in chunks]
        self.doc_len = [len(t) for t in self.doc_tokens]
        self.avg_len = sum(self.doc_len) / max(len(self.doc_len), 1)
        self.tf = [Counter(t) for t in self.doc_tokens]
        df: Counter = Counter()
        for tokens in self.doc_tokens:
            df.update(set(tokens))
        n = len(chunks)
        self.idf = {
            term: math.log(1 + (n - d + 0.5) / (d + 0.5)) for term, d in df.items()
        }

    def search(self, query: str, limit: int = 20) -> list[Hit]:
        terms = tokenize(query)
        scores = np.zeros(len(self.chunks))
        for i, tf in enumerate(self.tf):
            norm = 1 - self.b + self.b * (self.doc_len[i] / self.avg_len)
            s = 0.0
            for t in terms:
                f = tf.get(t, 0)
                if f:
                    s += self.idf.get(t, 0.0) * (f * (self.k1 + 1)) / (f + self.k1 * norm)
            scores[i] = s
        order = np.argsort(-scores)[:limit]
        return [
            Hit(
                doc_id=self.chunks[i].doc_id,
                chunk_id=self.chunks[i].chunk_id,
                start=self.chunks[i].start,
                end=self.chunks[i].end,
                text=self.chunks[i].text,
                score=float(scores[i]),
            )
            for i in order
        ]

    def rank(self, query: str, limit: int = 20) -> list[str]:
        return rank_docs(self.search(query, limit=limit))


class HybridRetriever:
    """Reciprocal-rank fusion (RRF, k=60) of Qdrant dense + BM25 rankings."""

    name = "hybrid"

    def __init__(self, dense: QdrantRetriever, bm25: BM25Retriever, k: int = 60):
        self.dense = dense
        self.bm25 = bm25
        self.k = k

    def rank(self, query: str, limit: int = 20) -> list[str]:
        fused: dict[str, float] = defaultdict(float)
        for ranking in (self.dense.rank(query, limit=limit), self.bm25.rank(query, limit=limit)):
            for pos, doc in enumerate(ranking):
                fused[doc] += 1.0 / (self.k + pos + 1)
        return [doc for doc, _ in sorted(fused.items(), key=lambda kv: -kv[1])]

    def search(self, query: str, limit: int = 20) -> list[Hit]:
        # Chunk-level hits come from the dense side; doc order follows RRF.
        doc_order = self.rank(query, limit=limit)
        pos = {d: i for i, d in enumerate(doc_order)}
        hits = self.dense.search(query, limit=limit * 2)
        hits.sort(key=lambda h: (pos.get(h.doc_id, 10**9), -h.score))
        return hits[:limit]
