"""Extractive answer composition with citations.

There is no LLM in this repo: no API keys, no generation. The composer
retrieves the top chunks and returns the sentences inside them that best
match the question, each with a citation of the form
``[doc_id:start-end]`` pointing at character offsets in the source
document. Every word in the answer is copied from a retrieved chunk,
so the answer cannot state anything the corpus does not.
"""

from __future__ import annotations

import re
from dataclasses import dataclass

from .retrieval import tokenize
from .store import Hit

STOPWORDS = {
    "a", "an", "the", "is", "are", "do", "does", "i", "my", "me", "to",
    "of", "for", "in", "on", "and", "or", "what", "how", "can", "if",
    "it", "this", "that", "with", "you", "your", "we", "our",
}


@dataclass(frozen=True)
class CitedSentence:
    text: str
    citation: str  # "[doc_id:start-end]"


@dataclass(frozen=True)
class Answer:
    question: str
    sentences: list[CitedSentence]
    hits: list[Hit]

    def render(self) -> str:
        lines = [f"Q: {self.question}", ""]
        if not self.sentences:
            lines.append("No supporting passage found in the corpus.")
        for s in self.sentences:
            lines.append(f"{s.text} {s.citation}")
        lines.append("")
        lines.append("Sources:")
        seen = set()
        for h in self.hits:
            key = (h.doc_id, h.chunk_id)
            if key in seen:
                continue
            seen.add(key)
            lines.append(
                f"- {h.chunk_id} [{h.doc_id}:{h.start}-{h.end}] score {h.score:.3f}"
            )
        return "\n".join(lines)


def _sentences(chunk: Hit) -> list[tuple[str, int, int]]:
    """Split a chunk into (sentence, start_offset, end_offset) in doc coords.

    Boundaries are sentence-final punctuation followed by whitespace and
    a capital letter, so decimals like "6.95" are never split.
    """
    text = chunk.text
    bounds = [0]
    for m in re.finditer(r"[.!?]\s+(?=[A-Z])", text):
        bounds.append(m.end())
    bounds.append(len(text))
    out = []
    for a, b in zip(bounds, bounds[1:]):
        s = text[a:b].strip()
        if s:
            lead = len(text[a:b]) - len(text[a:b].lstrip())
            out.append((s, chunk.start + a + lead, chunk.start + a + lead + len(s)))
    return out


def compose_answer(
    question: str, hits: list[Hit], max_sentences: int = 3
) -> Answer:
    """Pick the best-matching sentences from the retrieved chunks."""
    q_terms = {t for t in tokenize(question) if t not in STOPWORDS}
    scored: list[tuple[float, int, CitedSentence]] = []
    for rank, hit in enumerate(hits):
        for sent, s0, s1 in _sentences(hit):
            overlap = len(q_terms & set(tokenize(sent)))
            # A single shared word ("take", "standard") is not evidence;
            # require at least two query terms in the sentence.
            if overlap < 2:
                continue
            # Prefer query overlap, then chunk rank, then chunk score.
            score = overlap * 10 - rank + hit.score
            scored.append(
                (score, rank, CitedSentence(sent, f"[{hit.doc_id}:{s0}-{s1}]"))
            )
    scored.sort(key=lambda x: -x[0])
    chosen: list[CitedSentence] = []
    used_docs: set[str] = set()
    for _, _, cs in scored:
        doc = cs.citation[1:].split(":")[0]
        if doc in used_docs and len(chosen) >= 1:
            continue  # prefer breadth across documents
        chosen.append(cs)
        used_docs.add(doc)
        if len(chosen) >= max_sentences:
            break
    return Answer(question=question, sentences=chosen, hits=hits)
