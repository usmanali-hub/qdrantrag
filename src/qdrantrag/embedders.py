"""Embedders.

The default embedder is TF-IDF fitted on the corpus. These are sparse
lexical vectors, not neural embeddings, and the README says so plainly.
They are L2-normalized so cosine similarity is a dot product, which is
what Qdrant's cosine distance computes.

A hashing embedder is included as a stateless alternative (no fitted
vocabulary). It is not used in the headline benchmark.
"""

from __future__ import annotations

import numpy as np
from sklearn.feature_extraction.text import HashingVectorizer, TfidfVectorizer


class TfidfEmbedder:
    """TF-IDF vectors fitted on the indexed corpus, L2-normalized."""

    name = "tfidf"

    def __init__(self, max_features: int | None = None):
        self._vec = TfidfVectorizer(
            lowercase=True,
            token_pattern=r"(?u)\b[a-zA-Z][a-zA-Z0-9]+\b|\b[a-zA-Z]\b",
            sublinear_tf=True,
            max_features=max_features,
            norm="l2",
        )
        self.dim: int | None = None

    def fit(self, texts: list[str]) -> "TfidfEmbedder":
        self._vec.fit(texts)
        self.dim = len(self._vec.vocabulary_)
        return self

    def embed(self, texts: list[str]) -> np.ndarray:
        if self.dim is None:
            raise RuntimeError("TfidfEmbedder.fit must be called before embed")
        return self._vec.transform(texts).toarray().astype(np.float32)

    def embed_one(self, text: str) -> np.ndarray:
        return self.embed([text])[0]


class HashingEmbedder:
    """Stateless hashing vectors (no fitted vocabulary), L2-normalized."""

    name = "hashing"

    def __init__(self, n_features: int = 2048):
        self._vec = HashingVectorizer(
            n_features=n_features, alternate_sign=False, norm="l2", lowercase=True
        )
        self.dim = n_features

    def fit(self, texts: list[str]) -> "HashingEmbedder":
        return self  # stateless

    def embed(self, texts: list[str]) -> np.ndarray:
        return self._vec.transform(texts).toarray().astype(np.float32)

    def embed_one(self, text: str) -> np.ndarray:
        return self.embed([text])[0]
