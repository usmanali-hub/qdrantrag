import numpy as np
import pytest

from qdrantrag.benchmark import build_index
from qdrantrag.chunking import chunk_corpus
from qdrantrag.embedders import HashingEmbedder, TfidfEmbedder
from qdrantrag.store import QdrantStore

DOCS = [
    {"id": "cats", "title": "Cat care", "text": "Cats sleep for long hours and groom themselves. Feed cats twice a day with fresh water nearby."},
    {"id": "dogs", "title": "Dog care", "text": "Dogs need daily walks and training. Feed dogs measured meals and keep water available."},
    {"id": "birds", "title": "Bird care", "text": "Birds need a clean cage and fresh seed. Cover the cage at night so the bird can rest."},
]


@pytest.fixture(scope="module")
def indexed():
    retrievers, stats, chunks, embedder, store = build_index(DOCS, chunk_size=400, overlap=80)
    return retrievers, stats, chunks, embedder, store


def test_store_roundtrip(indexed):
    retrievers, stats, chunks, embedder, store = indexed
    assert store.count() == len(chunks) == stats["points_in_qdrant"]
    hits = store.search(embedder.embed_one("how often should I feed my cat"), limit=3)
    assert hits
    assert hits[0].doc_id == "cats"
    assert hits[0].text  # payload round-tripped
    assert hits[0].end > hits[0].start


def test_qdrant_matches_bruteforce_ranking(indexed):
    retrievers, *_ = indexed
    for query in ["feed my dog meals", "clean cage for a bird", "cat grooming and sleep"]:
        assert retrievers["qdrant"].rank(query) == retrievers["bruteforce"].rank(query)


def test_bm25_finds_keyword_match(indexed):
    retrievers, *_ = indexed
    assert retrievers["bm25"].rank("daily walks and training for dogs")[0] == "dogs"
    assert retrievers["bm25"].rank("seed and cage cleaning")[0] == "birds"


def test_hybrid_returns_all_docs(indexed):
    retrievers, *_ = indexed
    ranking = retrievers["hybrid"].rank("feed cats and dogs")
    assert set(ranking) == {"cats", "dogs", "birds"}


def test_reindex_is_idempotent(indexed):
    retrievers, stats, chunks, embedder, store = indexed
    vectors = embedder.embed([c.text for c in chunks])
    store.upsert(chunks, vectors)  # same deterministic ids
    assert store.count() == len(chunks)


def test_store_rejects_mismatched_lengths():
    chunks = chunk_corpus(DOCS)
    store = QdrantStore(dim=4)
    store.create_collection()
    with pytest.raises(ValueError):
        store.upsert(chunks, np.zeros((1, 4), dtype=np.float32))


def test_embedders_produce_normalized_vectors():
    texts = ["alpha beta gamma", "beta delta epsilon"]
    tfidf = TfidfEmbedder().fit(texts)
    vecs = tfidf.embed(texts)
    assert vecs.shape == (2, tfidf.dim)
    assert np.allclose(np.linalg.norm(vecs, axis=1), 1.0, atol=1e-5)
    hashing = HashingEmbedder(n_features=128).fit(texts)
    hvecs = hashing.embed(texts)
    assert hvecs.shape == (2, 128)
    assert np.allclose(np.linalg.norm(hvecs, axis=1), 1.0, atol=1e-5)


def test_tfidf_embed_before_fit_raises():
    with pytest.raises(RuntimeError):
        TfidfEmbedder().embed(["x"])
