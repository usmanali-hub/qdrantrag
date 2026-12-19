import pytest

from qdrantrag.chunking import chunk_corpus, chunk_document

TEXT = (
    "First sentence about shipping times and carriers. "
    "Second sentence explains express delivery options in detail. "
    "Third sentence covers warehouse cut-off times for same-day dispatch. "
    "Fourth sentence describes Alaska and Hawaii delivery windows. "
    "Fifth sentence explains how the carrier is chosen by weight. "
    "Sixth sentence wraps up with overnight service availability."
)


def test_short_document_is_one_chunk():
    chunks = chunk_document("d1", "Short text.", chunk_size=400, overlap=80)
    assert len(chunks) == 1
    assert chunks[0].chunk_id == "d1#0"
    assert chunks[0].start == 0


def test_offsets_match_source_text():
    chunks = chunk_document("d1", TEXT, chunk_size=120, overlap=30)
    assert len(chunks) > 1
    for c in chunks:
        assert TEXT[c.start : c.end] == c.text
        assert len(c.text) <= 120


def test_chunks_cover_document_and_overlap():
    chunks = chunk_document("d1", TEXT, chunk_size=120, overlap=30)
    assert chunks[0].start == 0
    assert chunks[-1].end == len(TEXT)
    # Consecutive chunks overlap in offset space.
    assert chunks[1].start < chunks[0].end


def test_chunk_ids_are_sequential():
    chunks = chunk_document("d1", TEXT, chunk_size=120, overlap=30)
    assert [c.chunk_id for c in chunks] == [f"d1#{i}" for i in range(len(chunks))]


def test_invalid_parameters_raise():
    with pytest.raises(ValueError):
        chunk_document("d1", TEXT, chunk_size=0)
    with pytest.raises(ValueError):
        chunk_document("d1", TEXT, chunk_size=100, overlap=100)
    with pytest.raises(ValueError):
        chunk_document("d1", TEXT, chunk_size=100, overlap=-1)


def test_empty_text_yields_no_chunks():
    assert chunk_document("d1", "   ") == []


def test_chunk_corpus_includes_title():
    docs = [{"id": "a", "title": "Alpha title", "text": "Body text here."}]
    chunks = chunk_corpus(docs)
    assert len(chunks) == 1
    assert chunks[0].text.startswith("Alpha title. Body text")
