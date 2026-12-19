# qdrantrag

Production-style RAG on Qdrant, with latency and recall measured against baselines.

qdrantrag is a complete retrieval-augmented generation pipeline — chunking,
embedding, Qdrant indexing, dense retrieval, and cited extractive answers —
built so every stage can be measured. The same corpus and questions are run
through Qdrant dense search, a hand-written BM25, an exact brute-force cosine
search over the same vectors, and an RRF hybrid, so the vector database has to
earn its place against baselines instead of being assumed better.

Two honest labels up front. The embeddings are **TF-IDF vectors fitted on the
corpus**, not neural embeddings; they are sparse lexical vectors stored in
Qdrant as dense arrays. And there is **no LLM in this repo**: no API keys, no
generation. The answer step is extractive — it returns sentences copied from
retrieved chunks with citations — so an answer can never state anything the
corpus does not.

## What it does

- **Chunking** (`chunking.py`): configurable size/overlap (default 400/80
  chars), splits on sentence boundaries where possible, and preserves exact
  character offsets into the source document for citations.
- **Embedding** (`embedders.py`): TF-IDF fitted on the chunks, L2-normalized,
  812 dimensions on this corpus. A stateless hashing embedder is included as
  an alternative.
- **Vector store** (`store.py`): Qdrant via `qdrant-client`. Default is
  in-memory mode (`QdrantClient(":memory:")`) so everything runs with no
  server; `--url http://localhost:6333` switches to a real server with the
  identical code path. Point IDs are deterministic UUIDs, so re-indexing is
  idempotent.
- **Retrieval** (`retrieval.py`): Qdrant dense search, hand-written BM25
  (k1=1.5, b=0.75), brute-force numpy cosine over the same vectors, and a
  reciprocal-rank-fusion hybrid of dense + BM25. Chunk hits aggregate to a
  document ranking by best chunk score.
- **Answers** (`answer.py`): picks the retrieved sentences with the strongest
  query-term overlap (minimum two shared terms) and cites each as
  `[doc_id:start-end]`. If no sentence clears the bar, it says so instead of
  guessing.
- **Benchmark** (`benchmark.py`): index time broken down by stage, per-query
  latency p50/p95, recall@1/3/5 and MRR overall and split by question kind.
  Writes `results.json` and `RESULTS.md`.

## Architecture

```
data/corpus.json (26 docs)
        │  chunk (400 chars, 80 overlap, offsets kept)
        ▼
   52 chunks ──► TF-IDF embedder (fit on chunks, dim 812)
        │              │
        │              ▼
        │        Qdrant collection (cosine, payload = doc/chunk/offsets/text)
        │              │
question ──► embed ────┼──► Qdrant search ──┐
        ├──────────────┼──► brute-force ────┤  chunk hits → doc ranking
        ├──────────────┼──► BM25 ───────────┤        │
        └──────────────┴──► RRF hybrid ─────┘        ▼
                                        extractive answer + citations
```

## Dataset

- **26 documents** (`data/corpus.json`): support and policy pages for a
  fictional outdoor retailer, Northbeam Outdoors — shipping, returns,
  warranty, tent and boot sizing, repairs, rentals, recalls, and similar.
  Each document runs 400–650 characters, so the default chunking yields
  52 chunks (2 per document).
- **40 labelled questions** (`data/questions.json`), each with gold doc ids:
  - **20 lexical** questions share distinctive words with their document
    ("How many business days until my refund reaches my credit card?").
  - **20 paraphrase** questions avoid the document's wording ("The warehouse
    has my returned boots. When will the money be back on my card?").

Honest limits: the corpus is small and author-written, one author wrote both
documents and questions, and 40 questions give wide confidence intervals — one
question is worth 0.025 of recall@1. The numbers are a method-comparison
signal on this set, not a production estimate.

## Results

Measured with `python -m qdrantrag bench` (full output in `RESULTS.md` /
`results.json`). Index build: 31.3 ms total — chunking 0.4 ms, TF-IDF
embedding 10.2 ms, Qdrant upsert 20.7 ms — for 52 chunks.

| Method | recall@1 | recall@3 | recall@5 | MRR | p50 ms | p95 ms |
| --- | --- | --- | --- | --- | --- | --- |
| qdrant | 0.725 | 0.900 | 0.950 | 0.821 | 1.227 | 1.393 |
| bm25 | 0.700 | 0.850 | 0.950 | 0.804 | 0.144 | 0.198 |
| bruteforce | 0.725 | 0.900 | 0.950 | 0.821 | 0.402 | 0.464 |
| hybrid | 0.700 | 0.875 | 0.950 | 0.807 | 1.476 | 2.707 |

Split by question kind, the picture sharpens:

| Method | Lexical R@1 | Lexical MRR | Paraphrase R@1 | Paraphrase MRR |
| --- | --- | --- | --- | --- |
| qdrant | 1.000 | 1.000 | 0.450 | 0.641 |
| bm25 | 0.950 | 0.975 | 0.450 | 0.633 |
| bruteforce | 1.000 | 1.000 | 0.450 | 0.641 |
| hybrid | 1.000 | 1.000 | 0.400 | 0.613 |

What the numbers say, including where things lose:

- **Qdrant and brute-force agree exactly** (identical recall and MRR on every
  split). At 52 vectors Qdrant's search is exact, so this is the expected
  result — and it is the point of the baseline: it proves the Qdrant
  integration (vector order, payload, distance) is wired correctly. Any
  future disagreement at scale would be an indexing approximation to
  investigate, not a mystery.
- **Lexical questions are solved by the vector methods** (recall@1 1.000).
  BM25 misses exactly one: L01 "How long does standard shipping take…"
  ranks boot-sizing first, because "long distances" and "take" outscore the
  shipping page under BM25's term saturation. TF-IDF cosine does not make
  that mistake here.
- **Paraphrase questions cap every method at recall@1 0.450.** TF-IDF and
  BM25 are both lexical; when the question avoids the document's words,
  neither has anything to match. This is the vocabulary gap, measured.
- **The RRF hybrid does not help on this set** (paraphrase recall@1 0.400,
  below either parent method's 0.450). Fusing two lexical rankings cannot
  create semantic signal neither one has; it mostly inherits BM25's L01-style
  errors. Fusion is not free accuracy — here it is a small net negative, and
  the benchmark says so.
- **Latency:** BM25 is fastest (p50 0.144 ms), brute-force numpy next
  (0.402 ms), Qdrant in-memory slowest of the three (1.227 ms) because of
  client and serialization overhead on a tiny collection. At this scale the
  vector database buys nothing in speed; its value (approximate search,
  filtering, persistence) only appears at sizes this corpus does not reach.
  Latency varies a little between runs; recall and MRR do not.

### Example answer

```
$ python -m qdrantrag ask "How long does standard shipping take?"

Standard shipping takes 3 to 5 business days within the continental United
States and costs a flat 6.95 dollars, free on orders over 75 dollars.
[shipping-times:29-173]
Most customers take a half size larger in hiking boots than in running shoes,
because feet swell over long distances and thick socks take room.
[boot-sizing:129-272]
```

The first sentence is correct and cited to exact offsets. The second is a
real failure, kept in this README on purpose: the sentence selector is
lexical, and "long distances… take room" shares two query terms ("long",
"take") with the question. Extractive selection cannot tell a relevant
sentence from a word-overlapping one; that is what a reranker or a generative
model would be for, and neither is in this repo.

## Failure modes

Every miss below is from the benchmark run (full list in `RESULTS.md`); gold
rank in brackets.

- **P13, the worst miss for all methods:** "I live in Toronto. Can you send
  me a tent, and will I owe extra tax when it arrives?" →
  international-shipping ranked 16th–17th. "Toronto" and "send" appear in no
  document; "tent" pulls tent-sizing to rank 1. A trained embedding model
  should connect Toronto → Canada → international shipping. TF-IDF cannot.
  The answer composer at least abstains ("No supporting passage found")
  rather than citing the tent page.
- **P01:** "My parcel has not shown up yet. How many days should delivery
  normally take?" → shipping-times at rank 5–7. "Parcel" and "delivery"
  match order-tracking's vocabulary better than the shipping-times page.
- **P10:** "Do I get anything back for shopping here regularly, like money
  off later orders?" → loyalty-program at rank 4–5; group-orders and
  returns-window win on "orders"/"back". The loyalty page says "points" and
  "dollars off", never "regularly".
- **P02:** "I changed my mind about a jacket I have not worn…" →
  returns-window at rank 4; waterproof-care wins on "jacket". The returns
  page's key phrase "unused item" has no overlap with "have not worn".
- **Near-miss pattern:** 7 of Qdrant's 11 misses have the gold document at
  rank 2 (P03, P11, P16, P17, P18 among them). Recall@5 is 0.950, so the
  right document is almost always retrieved — the failure is ranking, not
  retrieval. That is exactly the gap a cross-encoder reranker is meant to
  close, and it is the next measured step for this repo.
- **Composer failure:** sentence selection by term overlap can attach an
  off-topic sentence that shares two words with the question (the boot-sizing
  sentence above). Citations make the error visible and checkable, which is
  the design trade: wrong-but-auditable over fluent-but-unverifiable.

## Design decisions

- **TF-IDF first, labelled as TF-IDF.** The pipeline (chunk → embed → Qdrant
  → retrieve → cite) is identical for a neural embedder; only the embedder
  class changes. Starting lexical makes the baseline honest: any future
  embedding model must beat 0.450 paraphrase recall@1 on these questions to
  justify its cost.
- **Brute-force as a correctness oracle.** Qdrant results are only trusted
  because exact numpy cosine over the same vectors reproduces them. The test
  suite asserts ranking equality on a fixture.
- **Document-level evaluation.** Questions carry gold document ids, so chunk
  hits aggregate by best chunk score per document. Chunk-level gold labels
  would be more precise but are not available for paraphrases.
- **Offsets everywhere.** Chunks store character offsets into
  `title + ". " + text`, payloads carry them through Qdrant, and citations
  print them. A reader can verify any cited sentence in seconds.
- **Deterministic point IDs** (UUID5 of the chunk id) make re-indexing
  idempotent; the tests upsert twice and assert the count does not change.
- **Latency measured, not estimated:** warm-up call, then 10 timed repeats
  per question (400 samples per method), nearest-rank p50/p95. Absolute
  values are machine-dependent; the ordering between methods is the signal.
- **In-memory by default, server by flag.** The same code runs against
  `QdrantClient(":memory:")` in tests and a real server in production;
  nothing about the pipeline changes.

## How to run

```bash
python -m venv .venv
.venv/bin/pip install -r requirements.txt
.venv/bin/pip install -e .

.venv/bin/python -m qdrantrag bench    # writes results.json + RESULTS.md
.venv/bin/python -m qdrantrag ask "How long do refunds take?"
.venv/bin/python -m pytest             # 20 tests
```

Against a real Qdrant server:

```bash
docker compose up -d                   # Qdrant on localhost:6333
.venv/bin/python -m qdrantrag bench --url http://localhost:6333
.venv/bin/python -m qdrantrag ask "How long do refunds take?" --url http://localhost:6333
```

The server run recreates the `qdrantrag_chunks` collection each time, so it
is safe to re-run. Recall and MRR match the in-memory run; latency includes
HTTP round-trips and will be higher.

## Layout

```
data/corpus.json        26 documents (fictional retailer)
data/questions.json     40 labelled questions (20 lexical, 20 paraphrase)
docker-compose.yml      real Qdrant server
src/qdrantrag/
  chunking.py           offset-preserving chunker
  embedders.py          TF-IDF (default) and hashing embedders
  store.py              Qdrant wrapper (in-memory or server)
  retrieval.py          qdrant / bm25 / bruteforce / RRF hybrid
  answer.py             extractive answers with citations
  metrics.py            recall@k and MRR
  benchmark.py          index stats, latency, report formatting
  cli.py                `bench` and `ask` commands
tests/                  chunking, store roundtrip, ranking equality,
                        metrics hand-checks, dataset integrity, CLI smoke
```

## Limits

- TF-IDF vectors are lexical. Paraphrase recall@1 of 0.450 is the measured
  ceiling of that choice on this set; a neural embedder is the obvious next
  experiment, and this benchmark is how it would be judged.
- 26 documents and 40 questions, all author-written. One question moves
  recall@1 by 0.025. Treat differences under ~0.05 as noise.
- Latency numbers are for 52 vectors on one machine. They say nothing about
  Qdrant at production scale, where approximate indexing changes the picture.
- The answer composer selects sentences; it does not synthesize, reconcile
  contradictions, or answer questions whose answer spans documents.
- No filtering, payload indexes, or hybrid sparse-dense Qdrant features are
  exercised; the store uses plain cosine search.

## License

MIT — see `LICENSE`.
