import json

from qdrantrag.answer import compose_answer
from qdrantrag.benchmark import load_dataset, run_benchmark
from qdrantrag.cli import main
from qdrantrag.metrics import evaluate, recall_at_k, reciprocal_rank
from qdrantrag.store import Hit


def test_recall_and_mrr_hand_checked():
    ranking = ["a", "b", "c", "d"]
    assert recall_at_k(ranking, ["c"], 1) == 0.0
    assert recall_at_k(ranking, ["c"], 3) == 1.0
    assert recall_at_k(ranking, ["b", "d"], 3) == 0.5
    assert reciprocal_rank(ranking, ["c"]) == 1 / 3
    assert reciprocal_rank(ranking, ["z"]) == 0.0
    out = evaluate([["a", "b"], ["b", "a"]], [["a"], ["a"]])
    assert out["recall@1"] == 0.5
    assert out["mrr"] == 0.75


def test_answer_citations_point_into_chunks():
    hits = [
        Hit("shipping-times", "shipping-times#0", 0, 80,
            "Shipping times. Standard shipping takes 3 to 5 business days.", 0.9),
        Hit("returns-window", "returns-window#0", 0, 70,
            "Returns. You can return unused items within 60 days.", 0.5),
    ]
    answer = compose_answer("How long does standard shipping take?", hits)
    assert answer.sentences
    assert "3 to 5 business days" in answer.sentences[0].text
    assert answer.sentences[0].citation.startswith("[shipping-times:")
    rendered = answer.render()
    assert "Sources:" in rendered


def test_dataset_integrity():
    docs, questions = load_dataset()
    doc_ids = {d["id"] for d in docs}
    assert len(doc_ids) == len(docs)
    assert len(questions) == 40
    assert sum(1 for q in questions if q["kind"] == "lexical") == 20
    assert sum(1 for q in questions if q["kind"] == "paraphrase") == 20
    for q in questions:
        assert q["gold"], q["id"]
        assert all(g in doc_ids for g in q["gold"]), q["id"]


def test_benchmark_end_to_end_small():
    results = run_benchmark(latency_repeats=2)
    assert results["index"]["n_docs"] == 26
    assert results["index"]["points_in_qdrant"] == results["index"]["n_chunks"]
    for name in ("qdrant", "bm25", "bruteforce", "hybrid"):
        m = results["methods"][name]
        assert 0.0 <= m["overall"]["recall@1"] <= 1.0
        assert m["latency_ms"]["p95"] >= m["latency_ms"]["p50"] >= 0
    # Qdrant exact search and brute force over the same vectors must agree.
    assert (results["methods"]["qdrant"]["overall"]["recall@1"]
            == results["methods"]["bruteforce"]["overall"]["recall@1"])


def test_cli_ask_smoke(capsys):
    rc = main(["ask", "How long does standard shipping take?"])
    out = capsys.readouterr().out
    assert rc == 0
    assert "3 to 5 business days" in out
    assert "[shipping-times:" in out
