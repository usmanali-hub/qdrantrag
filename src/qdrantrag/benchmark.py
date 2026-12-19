"""Benchmark runner: index time, query latency, recall@k, MRR.

Latency is measured per query over repeated calls after a warm-up call;
p50/p95 use the nearest-rank method. Recall and MRR are computed on
document rankings against the labelled gold ids, overall and split by
lexical vs paraphrase questions.
"""

from __future__ import annotations

import json
import math
import time
from pathlib import Path

from .chunking import chunk_corpus
from .embedders import TfidfEmbedder
from .metrics import evaluate, reciprocal_rank
from .retrieval import BM25Retriever, BruteForceRetriever, HybridRetriever, QdrantRetriever
from .store import QdrantStore

DATA_DIR = Path(__file__).resolve().parents[2] / "data"


def load_dataset(data_dir: Path = DATA_DIR) -> tuple[list[dict], list[dict]]:
    docs = json.loads((data_dir / "corpus.json").read_text())
    questions = json.loads((data_dir / "questions.json").read_text())
    return docs, questions


def _percentile(values: list[float], pct: float) -> float:
    if not values:
        return 0.0
    ordered = sorted(values)
    rank = max(1, math.ceil(pct / 100 * len(ordered)))
    return ordered[rank - 1]


def build_index(
    docs: list[dict],
    chunk_size: int = 400,
    overlap: int = 80,
    url: str | None = None,
):
    """Chunk, embed, and index. Returns (retrievers, index_stats)."""
    t0 = time.perf_counter()
    chunks = chunk_corpus(docs, chunk_size=chunk_size, overlap=overlap)
    t_chunk = time.perf_counter()

    embedder = TfidfEmbedder().fit([c.text for c in chunks])
    vectors = embedder.embed([c.text for c in chunks])
    t_embed = time.perf_counter()

    store = QdrantStore(dim=embedder.dim, url=url)
    store.create_collection()
    store.upsert(chunks, vectors)
    t_store = time.perf_counter()

    dense = QdrantRetriever(store, embedder)
    bm25 = BM25Retriever(chunks)
    brute = BruteForceRetriever(chunks, vectors, embedder)
    hybrid = HybridRetriever(dense, bm25)
    retrievers = {"qdrant": dense, "bm25": bm25, "bruteforce": brute, "hybrid": hybrid}
    stats = {
        "n_docs": len(docs),
        "n_chunks": len(chunks),
        "vector_dim": int(embedder.dim),
        "chunk_size": chunk_size,
        "overlap": overlap,
        "chunk_ms": (t_chunk - t0) * 1000,
        "embed_ms": (t_embed - t_chunk) * 1000,
        "qdrant_upsert_ms": (t_store - t_embed) * 1000,
        "index_total_ms": (t_store - t0) * 1000,
        "qdrant_mode": f"server ({url})" if url else "in-memory (:memory:)",
        "points_in_qdrant": store.count(),
    }
    return retrievers, stats, chunks, embedder, store


def run_benchmark(
    data_dir: Path = DATA_DIR,
    chunk_size: int = 400,
    overlap: int = 80,
    url: str | None = None,
    latency_repeats: int = 10,
) -> dict:
    docs, questions = load_dataset(data_dir)
    retrievers, stats, chunks, embedder, store = build_index(
        docs, chunk_size=chunk_size, overlap=overlap, url=url
    )

    results: dict = {"index": stats, "methods": {}, "misses": {}}
    for name, retriever in retrievers.items():
        rankings: list[list[str]] = []
        latencies_ms: list[float] = []
        misses = []
        for q in questions:
            ranking = retriever.rank(q["question"])
            rankings.append(ranking)
            if reciprocal_rank(ranking, q["gold"]) < 1.0:
                rank = next(
                    (i + 1 for i, d in enumerate(ranking) if d in q["gold"]), None
                )
                misses.append(
                    {
                        "qid": q["id"],
                        "kind": q["kind"],
                        "question": q["question"],
                        "gold": q["gold"],
                        "gold_rank": rank,
                        "top3": ranking[:3],
                    }
                )
            # Latency: warm-up, then timed repeats of the same query.
            retriever.rank(q["question"])
            for _ in range(latency_repeats):
                t0 = time.perf_counter()
                retriever.rank(q["question"])
                latencies_ms.append((time.perf_counter() - t0) * 1000)

        golds = [q["gold"] for q in questions]
        overall = evaluate(rankings, golds)
        splits = {}
        for kind in ("lexical", "paraphrase"):
            idx = [i for i, q in enumerate(questions) if q["kind"] == kind]
            splits[kind] = evaluate([rankings[i] for i in idx], [golds[i] for i in idx])
        results["methods"][name] = {
            "overall": overall,
            "splits": splits,
            "latency_ms": {
                "p50": _percentile(latencies_ms, 50),
                "p95": _percentile(latencies_ms, 95),
                "mean": sum(latencies_ms) / len(latencies_ms),
                "n_samples": len(latencies_ms),
            },
        }
        results["misses"][name] = misses
    return results


def format_results_md(results: dict) -> str:
    idx = results["index"]
    lines = [
        "# qdrantrag benchmark results",
        "",
        f"- Corpus: {idx['n_docs']} documents, {idx['n_chunks']} chunks "
        f"(chunk_size={idx['chunk_size']}, overlap={idx['overlap']})",
        f"- Vectors: TF-IDF, dim {idx['vector_dim']}, L2-normalized",
        f"- Qdrant mode: {idx['qdrant_mode']}; points stored: {idx['points_in_qdrant']}",
        f"- Index time: {idx['index_total_ms']:.1f} ms total "
        f"(chunk {idx['chunk_ms']:.1f} ms, embed {idx['embed_ms']:.1f} ms, "
        f"Qdrant upsert {idx['qdrant_upsert_ms']:.1f} ms)",
        "",
        "| Method | recall@1 | recall@3 | recall@5 | MRR | p50 ms | p95 ms |",
        "| --- | --- | --- | --- | --- | --- | --- |",
    ]
    for name, m in results["methods"].items():
        o = m["overall"]
        lat = m["latency_ms"]
        lines.append(
            f"| {name} | {o['recall@1']:.3f} | {o['recall@3']:.3f} | "
            f"{o['recall@5']:.3f} | {o['mrr']:.3f} | {lat['p50']:.3f} | {lat['p95']:.3f} |"
        )
    lines += ["", "## Split by question kind (recall@1 / MRR)", ""]
    lines.append("| Method | Lexical R@1 | Lexical MRR | Paraphrase R@1 | Paraphrase MRR |")
    lines.append("| --- | --- | --- | --- | --- |")
    for name, m in results["methods"].items():
        lex, par = m["splits"]["lexical"], m["splits"]["paraphrase"]
        lines.append(
            f"| {name} | {lex['recall@1']:.3f} | {lex['mrr']:.3f} | "
            f"{par['recall@1']:.3f} | {par['mrr']:.3f} |"
        )
    lines += ["", "## Misses (gold not ranked first)", ""]
    for name, misses in results["misses"].items():
        lines.append(f"### {name} ({len(misses)} misses)")
        lines.append("")
        for miss in misses:
            lines.append(
                f"- {miss['qid']} ({miss['kind']}) \"{miss['question']}\" "
                f"gold {miss['gold']} at rank {miss['gold_rank']}; top3 {miss['top3']}"
            )
        lines.append("")
    return "\n".join(lines)
