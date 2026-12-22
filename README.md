# Victorian liquor licensing assistant (RAG with a measured evaluation)

A question-answering assistant over the Liquor Control Victoria guidance pages and the monthly licence register. Every answer cites its
sources or says it cannot find them; counts come from a read-only data tool, not from text; compliance rulings, prompt injection and
out-of-jurisdiction questions are refused by rule. The evaluation is the point: 81 hand-written questions, held-out test split,
ablations, and every failure listed.

## Live demo (browser version)

**[Try it in your browser](https://huggingface.co/spaces/Sanny2005/liquor-law-assistant)**. It runs this project's Python on
your device with keyword (BM25) retrieval and no neural models, so it scores lower than the system evaluated below. Its own
held-out scores are in `results/eval_browser.json` and shown on the page. Build it with `python demo/build.py`.

## An honest scope note

The natural main source is the *Liquor Control Reform Act 1998*. **It is not included.** The Act is published only as PDF/DOCX on
`content.legislation.vic.gov.au`, whose robots.txt disallows crawlers, and AustLII returns 403 to automated clients; no robots.txt
exception was made for it. So the assistant is built on the guidance pages instead, refuses to quote the Act, and nothing was
fabricated to fill the gap ([DECISIONS.md](DECISIONS.md) ADR-001). Likewise **no LLM was evaluated**: the default generator is a local
extractive one (it selects and cites sentences). An Anthropic adapter exists and is unit-tested against a mock, but no key was supplied.

## Results

<!-- results:start -->
| Item | Value |
|---|---|
| Gold set | 81 hand-written questions: 27 dev (used to tune the refusal gate) / 54 held-out test |
| Corpus | 66 pages from Liquor Control Victoria on vic.gov.au; 738 chunks (medium); embedder `BAAI/bge-small-en-v1.5`, reranker `Xenova/ms-marco-MiniLM-L-6-v2` |
| Generator | `extractive-local+ce`: a local extractive generator, not an LLM. No LLM was evaluated (no API key supplied) |
| Test: answer accuracy (factual / multi-hop / data) | 69% / 50% / 100% |
| Test: refusal accuracy on unanswerable / false refusals on answerable | 100% / 2% |
| Test: citation precision | 74% of cited chunks come from an expected page |
| Test: latency (mean / p95) and cost | 593 ms / 1365 ms on a laptop CPU; $0.00 per query (local) |
| Retrieval, hybrid (48 text questions) | evidence recall@5 90%, evidence MRR 0.74; page recall@5 97% |
| Dense vs BM25 vs hybrid (evidence MRR) | 0.73 / 0.70 / 0.74 |
| Chunk size small / medium / large (evidence MRR) | 0.72 / 0.74 / 0.77 |
| Rerank without / with (evidence recall@5, MRR) | 90%, 0.74 / 96%, 0.83 |
| End-to-end test accuracy (factual / multi-hop), BM25 / dense / hybrid / hybrid+rerank | 65%/17% · 65%/33% · 69%/17% · 69%/50% |
| First version (v1, before sentence reranking and extra safety routes), test | factual 69%, multi-hop 17%, refusal 86% |
| Dev vs test (gate tuned on dev only) | refusal 100% vs 100%; factual 71% vs 69% |
| Failures on all 81 questions | 16: F06, F09, F12, F13, F14, F15, F22, F29, F30, F31, F33, F40, M02, M03, M07, M08 (see `results/failures.json`) |
<!-- results:end -->

Generated from `results/eval*.json` by `make docs` (a test fails if the README drifts). ![ablations](figures/ablations.png)

Reading the numbers: retrieval is strong (the right passage is in the top five for about nine in ten questions, and reranking helps),
but extractive answers still pick the wrong sentence for about three in ten factual questions, and multi-hop questions are the weakest
case. Those gaps are why the verification and refusal layers exist, and why an LLM generator would be the next step. With 81 questions,
differences of a few points are noise. The v2 test numbers are not a clean holdout (see ADR-005): v1 results are shown alongside.

## How it works

```mermaid
flowchart LR
  Q[question] --> R{router}
  R -->|injection / compliance / other state / quote the Act| X[refuse with reason]
  R -->|count or ranking| D[data tool: parameterised queries over P01 gold]
  R -->|guidance| H[hybrid retrieval: BM25 + dense, RRF]
  H --> RR[cross-encoder rerank]
  RR --> G[generate with numbered citations]
  G --> V{verify: every sentence supported, numbers present in the cited source}
  V -->|no| X2[not found in sources]
  V -->|yes| A[answer + citations + disclaimer]
```

## Run it

```bash
make setup && make corpus        # fetch (about 3 minutes, polite), parse, chunk
make eval                        # reproduces the table above (10-15 minutes on CPU)
make serve                       # http://127.0.0.1:8000  (UI) and /docs (API)
make test lint typecheck
```
`docker compose up` serves the same app (files provided; Docker is not installed on the development Mac, so the image is built in CI only).

## What is in the repo

| Path | |
|---|---|
| `src/liquorrag/` | fetch, parse, corpus/chunking, index (BM25 + dense + RRF + rerank), generate (extractive, Anthropic adapter, verifier), router, data tool, assistant, API, evaluation |
| `eval/make_gold.py`, `eval/gold.jsonl` | the hand-written gold set (40 factual, 8 multi-hop, 13 data, 20 unanswerable) with independent data answers |
| `results/` | `eval.json` (current), `eval_v1.json` (first version), `failures.json`, threshold trace |
| `web/index.html` | the UI |

## Limitations

- **It can quote the right kind of sentence from the wrong licence type.** For example, asking about Sunday hours for a *general* licence returns the *packaged liquor* hours. The citation shows the page the sentence came from, so check it before relying on an answer.
- No Act text; pages may change after the retrieval date shown with each answer.
- The generator is extractive; answer accuracy is limited by sentence selection, and multi-hop synthesis is poor without an LLM.
- Gold set of 81 questions written by one person (me) from the same pages: easy to over-fit; no inter-annotator check.
- The data tool covers counts, rankings and capacity on the current register only, by category, suburb, council, postcode and the after-11 pm flag.
- English only; not legal advice.

## Next

Evaluate an LLM generator with the same harness (the adapter and verifier are ready), add the Act when it can be obtained lawfully, and re-crawl on a schedule with change detection.

Code: MIT. Content: © State Government of Victoria, CC BY 4.0 (see [DATA_SOURCES.md](DATA_SOURCES.md)).
