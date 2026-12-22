# Decisions

## ADR-001: The Act is not in the corpus (2026-12-22)
The natural main source is the Liquor Control Reform Act 1998. legislation.vic.gov.au serves the Act only as PDF/DOCX on `content.legislation.vic.gov.au`
(robots.txt `Disallow: /` for generic crawlers; `www.legislation.vic.gov.au` also disallows `*.pdf`/`*.doc*`), and AustLII returns HTTP 403 to automated clients.
The one robots.txt exception in this portfolio covers only the lakehouse project's licence files, so nothing was fetched from those hosts and no text was invented. The assistant is built on the
Liquor Control Victoria guidance pages (robots-allowed, CC BY 4.0) and refuses to quote the Act (`no_act` route). If the authorised DOCX is supplied,
the section-aware parser path can be added; the architecture does not change.

## ADR-002: Exact cosine search, not a vector database (2026-12-22)
738 chunks. A NumPy matrix product is exact, instant and has no moving parts. A vector store (pgvector, Chroma, LanceDB) would pay off at 10^5+ chunks.

## ADR-003: fastembed (ONNX) instead of PyTorch (2026-12-22)
bge-small-en-v1.5 and a MiniLM cross-encoder run on ONNX Runtime: about 150 MB of models, no PyTorch. A download-free hashing embedder powers CI.

## ADR-004: The generator is extractive, and the report says so (2026-12-22)
No LLM key was supplied and none was invented. The default generator selects and cites sentences from retrieved chunks (v1: dense + overlap score; v2: cross-encoder sentence
scoring with at most two sentences per chunk and a second-page guarantee). Faithfulness of an extractive answer is high by construction, so the headline generation metrics are
answer accuracy (do the key facts appear) and citation precision. The faithfulness verifier (numbers must appear in the cited source; lexical or dense support otherwise) is
tested on fabricated outputs and guards any future LLM. The Anthropic adapter is unit-tested with a mock client only.

## ADR-005: Tune the refusal gate on dev, report on test; disclose the v1 -> v2 change (2026-12-22)
The gate (`min_dense`, `min_cover`) is chosen by grid search on the 27 dev questions only. After the first full run (v1, saved in `results/eval_v1.json`) the failures were reviewed
across all questions and four changes were made: sentence-level cross-encoder scoring, rerank on by default, rule-based routes (other jurisdictions, verbatim Act quotes) and
data-tool scope guards (past tense, years, "Liquor Control Victoria" as a subject). Because that review saw test failures, the v2 test numbers are no longer a clean holdout;
both versions are reported and the gold set is small (81 questions), so differences of a few points are noise.

## ADR-006: Data questions use templates, not model-written SQL (2026-12-22)
The data tool extracts entities (category, suburb, council, postcode) and fills fixed parameterised queries over the P01 gold Parquet (read-only, 15-row limit). A test confirms an
injection attempt in the question text cannot alter the query.

## ADR-007: Named-party enforcement pages excluded (2026-12-22)
The enforcement actions and Commission decisions pages list named businesses and outcomes; they are not needed for guidance questions and are excluded from the corpus.

## ADR-008: Single-page HTML UI instead of Streamlit (2026-12-22)
Smaller runtime, full control over citations and the disclaimer, and it is served by the same FastAPI process.

## ADR-009: Apple-style interface
**Decision.** The dashboard (and the P03 and P05 web UIs) use an Apple-style system: SF system font stack, grouped grey background with white cards and hairlines, a segmented control for pages, a translucent sticky toolbar for filters (solid when the user asks for reduced transparency), tabular numerals, 28 px controls on desktop and 44 px on touch, 2 px focus rings, reduced-motion support, and light/dark from the system setting with no in-app switch. The brand colour is kept to the title mark and the main data series rather than a header band.
**Verification.** Chart colours are CSS variables (no hard-coded hex in `app.js`, tested); every series and text colour is tested for WCAG contrast against the card colour in both appearances (3:1 for graphics, 4.5:1 for text). Not verified: VoiceOver, increased-contrast mode, and real touch devices. The Apple HIG reference pages were not available in this session, so this follows the design skill's summary rules, not the pages themselves.

