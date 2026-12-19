"""Qdrant vector store.

Default mode is Qdrant's local in-memory client
(``QdrantClient(":memory:")``), so the whole pipeline runs with no
server. Pass a URL (``--url http://localhost:6333``) to talk to a real
Qdrant server, e.g. the one in ``docker-compose.yml``. The code path is
identical; only the client construction differs.
"""

from __future__ import annotations

import uuid
from dataclasses import dataclass

import numpy as np
from qdrant_client import QdrantClient, models

from .chunking import Chunk

COLLECTION = "qdrantrag_chunks"
_NAMESPACE = uuid.UUID("6f1f2f3a-3f6d-4c1f-9d3a-2b7c5e8a1d40")


@dataclass(frozen=True)
class Hit:
    doc_id: str
    chunk_id: str
    start: int
    end: int
    text: str
    score: float


def _point_id(chunk_id: str) -> str:
    # Deterministic UUIDs make re-indexing idempotent.
    return str(uuid.uuid5(_NAMESPACE, chunk_id))


class QdrantStore:
    def __init__(self, dim: int, url: str | None = None, collection: str = COLLECTION):
        self.dim = dim
        self.collection = collection
        self.client = QdrantClient(url=url) if url else QdrantClient(":memory:")

    def create_collection(self) -> None:
        if self.client.collection_exists(self.collection):
            self.client.delete_collection(self.collection)
        self.client.create_collection(
            collection_name=self.collection,
            vectors_config=models.VectorParams(
                size=self.dim, distance=models.Distance.COSINE
            ),
        )

    def upsert(self, chunks: list[Chunk], vectors: np.ndarray) -> None:
        if len(chunks) != len(vectors):
            raise ValueError("chunks and vectors must have the same length")
        points = [
            models.PointStruct(
                id=_point_id(c.chunk_id),
                vector=[float(x) for x in v],
                payload={
                    "doc_id": c.doc_id,
                    "chunk_id": c.chunk_id,
                    "start": c.start,
                    "end": c.end,
                    "text": c.text,
                },
            )
            for c, v in zip(chunks, vectors)
        ]
        self.client.upsert(collection_name=self.collection, points=points)

    def search(self, query_vector: np.ndarray, limit: int = 10) -> list[Hit]:
        results = self.client.query_points(
            collection_name=self.collection,
            query=[float(x) for x in query_vector],
            limit=limit,
            with_payload=True,
        ).points
        return [
            Hit(
                doc_id=r.payload["doc_id"],
                chunk_id=r.payload["chunk_id"],
                start=r.payload["start"],
                end=r.payload["end"],
                text=r.payload["text"],
                score=float(r.score),
            )
            for r in results
        ]

    def count(self) -> int:
        return self.client.count(self.collection).count
