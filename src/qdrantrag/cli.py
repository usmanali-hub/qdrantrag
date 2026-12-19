"""Command line interface.

  python -m qdrantrag bench [--url http://localhost:6333] [--chunk-size 400]
  python -m qdrantrag ask "How long do refunds take?" [--url ...]
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from .answer import compose_answer
from .benchmark import build_index, format_results_md, load_dataset, run_benchmark

REPO_ROOT = Path(__file__).resolve().parents[2]


def _bench(args: argparse.Namespace) -> int:
    results = run_benchmark(
        chunk_size=args.chunk_size, overlap=args.overlap, url=args.url
    )
    (REPO_ROOT / "results.json").write_text(json.dumps(results, indent=2))
    md = format_results_md(results)
    (REPO_ROOT / "RESULTS.md").write_text(md)
    print(md)
    print("Wrote results.json and RESULTS.md")
    return 0


def _ask(args: argparse.Namespace) -> int:
    docs, _ = load_dataset()
    retrievers, stats, chunks, embedder, store = build_index(
        docs, chunk_size=args.chunk_size, overlap=args.overlap, url=args.url
    )
    retriever = retrievers[args.method] if args.method != "hybrid" else retrievers["hybrid"]
    hits = retriever.search(args.question, limit=args.top_k)
    answer = compose_answer(args.question, hits)
    print(answer.render())
    print(f"\n(indexed {stats['n_chunks']} chunks from {stats['n_docs']} docs "
          f"in {stats['index_total_ms']:.1f} ms; Qdrant mode: {stats['qdrant_mode']})")
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="qdrantrag")
    sub = parser.add_subparsers(dest="command", required=True)

    p_bench = sub.add_parser("bench", help="run the retrieval benchmark")
    p_bench.add_argument("--url", default=None, help="Qdrant server URL (default: in-memory)")
    p_bench.add_argument("--chunk-size", type=int, default=400)
    p_bench.add_argument("--overlap", type=int, default=80)
    p_bench.set_defaults(func=_bench)

    p_ask = sub.add_parser("ask", help="ask one question, get a cited extractive answer")
    p_ask.add_argument("question")
    p_ask.add_argument("--url", default=None)
    p_ask.add_argument("--method", choices=["qdrant", "bm25", "bruteforce", "hybrid"], default="hybrid")
    p_ask.add_argument("--top-k", type=int, default=5)
    p_ask.add_argument("--chunk-size", type=int, default=400)
    p_ask.add_argument("--overlap", type=int, default=80)
    p_ask.set_defaults(func=_ask)

    args = parser.parse_args(argv)
    return args.func(args)
