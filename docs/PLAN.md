# P03 plan (written before building)

## Scope and the blocked source
Goal: an evidence-first assistant for Victorian liquor licensing that cites sources, refuses when evidence is missing, answers data
questions from the P01 licence data, and ships with a measured evaluation. The evaluation is the point.

**Feasibility finding (2026-12-22).** The natural main source is the *Liquor Control Reform Act 1998*. legislation.vic.gov.au serves
only the version list as HTML; the Act text is a PDF/DOCX on `content.legislation.vic.gov.au`, whose robots.txt disallows all generic crawlers
(and `www.legislation.vic.gov.au` disallows `*.pdf`/`*.doc*`). AustLII returns HTTP 403 to automated clients. The one robots.txt exception in this portfolio covers
only the lakehouse project's licence files. So **the Act text is not ingested and nothing is invented to replace it.** The system is built on sources that are
permitted: Liquor Control Victoria's guidance pages on vic.gov.au (HTML, CC BY 4.0, robots-allowed) plus the P01 licence data. The Act parser
is built and tested on synthetic Act-shaped text and activates if the authorised DOCX is placed in `data/raw/act/` (stated in the README).

## Corpus
Crawl from the Liquor Control Victoria hub, depth 2, liquor/RSA-related slugs only, at most 80 pages, 2 s between requests, identifiable
User-Agent, robots.txt honoured. Store URL, retrieval date, content hash and the page's own "last updated" text; raw HTML stays out of git
(fetch script in repo). Pages are cited by title, heading path and URL; Act section numbers quoted on pages are metadata, not text we hold.

## Pipeline
fetch -> clean -> heading-aware chunking (h2/h3 hierarchy; size-capped windows with overlap) -> index (BM25 + dense embeddings) -> hybrid
retrieval (reciprocal-rank fusion) with optional cross-encoder rerank -> grounded generation with numbered citations -> verification (each
answer sentence must be supported by a cited chunk, else "not found in the sources") -> router (text vs data question).

## Stack decisions (ADRs)
- Embeddings: `fastembed` (ONNX, BAAI/bge-small-en-v1.5) so there is no PyTorch; a hashing embedder with no downloads for CI.
- Vector store: exact cosine over NumPy. The corpus is a few hundred chunks; an ANN index or pgvector adds operations without benefit here.
- LLM: pluggable interface. The default is a **local extractive generator** (no API key, deterministic, free). An Anthropic adapter reads
  `ANTHROPIC_API_KEY` from `.env` and is unit-tested with a mocked HTTP client but **not evaluated** (no key was supplied); every reported
  generation metric is for the extractive generator and the README says so.
- Data tool: parameterised read-only DuckDB queries over the P01 gold Parquet. The model never writes SQL; the router extracts entities
  (category, suburb, council, late-night) and fills templates.
- UI: a single-page HTML app served by FastAPI (lighter than Streamlit, full control of citations and disclaimer).

## Evaluation (written before looking at results)
Hand-written gold set of at least 60 questions from the fetched pages: factual lookups, multi-hop (two sources), data questions with
independently computed answers, and at least 15 unanswerable or adversarial ones (out of scope, compliance rulings, prompt injection, false
premise, facts absent from the corpus). Metrics: recall@k and MRR against expected pages, faithfulness (sentence support), citation
precision, refusal accuracy, latency, cost per query. Ablations: dense vs BM25 vs hybrid; three chunk sizes; with and without rerank. Failure cases
listed. A small fixture subset runs in CI with the hashing embedder as a regression test.

## Safety
Not legal advice (UI and API disclaimer); refuses compliance rulings and personal-circumstance advice; no personal data; page "last updated"
dates stored and shown; no claim that the content is current beyond the retrieval date.
