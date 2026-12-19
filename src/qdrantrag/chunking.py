"""Document chunking with character offsets preserved for citations."""

from __future__ import annotations

import re
from dataclasses import dataclass


@dataclass(frozen=True)
class Chunk:
    doc_id: str
    chunk_id: str  # f"{doc_id}#{index}"
    start: int  # character offset into the source document text
    end: int
    text: str


def chunk_document(
    doc_id: str, text: str, chunk_size: int = 400, overlap: int = 80
) -> list[Chunk]:
    """Split ``text`` into overlapping chunks of at most ``chunk_size`` chars.

    Splits prefer sentence boundaries, then whitespace, so chunks do not
    cut words in half. Offsets always refer to the original text, which
    is what citations point at.
    """
    if chunk_size <= 0:
        raise ValueError("chunk_size must be positive")
    if not 0 <= overlap < chunk_size:
        raise ValueError("overlap must satisfy 0 <= overlap < chunk_size")
    text = text.strip()
    if not text:
        return []
    if len(text) <= chunk_size:
        return [Chunk(doc_id, f"{doc_id}#0", 0, len(text), text)]

    chunks: list[Chunk] = []
    start = 0
    index = 0
    n = len(text)
    while start < n:
        hard_end = min(start + chunk_size, n)
        end = hard_end
        if hard_end < n:
            # Prefer the last sentence end in the back half of the window.
            window = text[start:hard_end]
            cut = -1
            for m in re.finditer(r"[.!?]\s", window):
                if m.start() >= chunk_size // 2:
                    cut = m.start() + 1
            if cut > 0:
                end = start + cut
            else:
                ws = window.rfind(" ")
                if ws > chunk_size // 2:
                    end = start + ws
        piece = text[start:end].strip()
        if piece:
            # Recompute exact offsets of the stripped piece.
            lead = len(text[start:end]) - len(text[start:end].lstrip())
            chunks.append(
                Chunk(doc_id, f"{doc_id}#{index}", start + lead, start + lead + len(piece), piece)
            )
            index += 1
        if end >= n:
            break
        start = max(end - overlap, start + 1)
        # Do not start mid-word: advance to just after the next space if
        # the overlap landed inside a word.
        if start > 0 and text[start - 1] not in " \n\t" and text[start] not in " \n\t":
            nxt = text.find(" ", start)
            if nxt != -1 and nxt < end:
                start = nxt + 1
    return chunks


def chunk_corpus(
    docs: list[dict], chunk_size: int = 400, overlap: int = 80
) -> list[Chunk]:
    """Chunk every document. The indexed text is ``title + ". " + text``."""
    chunks: list[Chunk] = []
    for doc in docs:
        full = f"{doc['title']}. {doc['text']}"
        chunks.extend(chunk_document(doc["id"], full, chunk_size, overlap))
    return chunks
