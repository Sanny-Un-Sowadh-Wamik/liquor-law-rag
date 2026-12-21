"""Render the README results block and resume bullets from results/*.json (every figure from code)."""

from __future__ import annotations

import json
import re
from pathlib import Path

START, END = "<!-- results:start -->\n", "<!-- results:end -->"


def pc(x: float | None) -> str:
    return "n/a" if x is None else f"{x * 100:.0f}%"


def load() -> tuple[dict, dict, list[dict]]:
    return (
        json.loads(Path("results/eval.json").read_text()),
        json.loads(Path("results/eval_v1.json").read_text()),
        json.loads(Path("results/failures.json").read_text()),
    )


def table(r: dict, v1: dict, fails: list[dict]) -> str:
    t, d, a1 = r["test"], r["dev"], v1["test"]
    abl = r["ablations"]
    rm = abl["retrieval_mode"]
    cs = abl["chunk_size"]
    rr = abl["rerank"]
    e2e = r["end_to_end_test"]
    rows = [
        f"| Gold set | {r['gold']['total']} hand-written questions: {r['gold']['dev']} dev (used to tune the refusal gate) / {r['gold']['test']} held-out test |",
        f"| Corpus | {r['corpus']['pages']} pages from Liquor Control Victoria on vic.gov.au; {r['corpus']['chunks']['medium']} chunks (medium); embedder `{r['embedder']}`, reranker `{r['reranker']}` |",
        f"| Generator | `{r['llm']}`: a local extractive generator, not an LLM. No LLM was evaluated (no API key supplied) |",
        f"| Test: answer accuracy (factual / multi-hop / data) | {pc(t['answer_accuracy']['factual'])} / {pc(t['answer_accuracy']['multihop'])} / {pc(t['answer_accuracy']['data'])} |",
        f"| Test: refusal accuracy on unanswerable / false refusals on answerable | {pc(t['refusal_accuracy'])} / {pc(t['false_refusal_rate'])} |",
        f"| Test: citation precision | {pc(t['citation_precision'])} of cited chunks come from an expected page |",
        f"| Test: latency (mean / p95) and cost | {t['latency_ms_mean']:.0f} ms / {t['latency_ms_p95']:.0f} ms on a laptop CPU; $0.00 per query (local) |",
        f"| Retrieval, hybrid (48 text questions) | evidence recall@5 {pc(rm['hybrid']['evidence_recall@5'])}, evidence MRR {rm['hybrid']['evidence_mrr']:.2f}; page recall@5 {pc(rm['hybrid']['page_recall@5'])} |",
        f"| Dense vs BM25 vs hybrid (evidence MRR) | {rm['dense']['evidence_mrr']:.2f} / {rm['bm25']['evidence_mrr']:.2f} / {rm['hybrid']['evidence_mrr']:.2f} |",
        f"| Chunk size small / medium / large (evidence MRR) | {cs['small']['evidence_mrr']:.2f} / {cs['medium']['evidence_mrr']:.2f} / {cs['large']['evidence_mrr']:.2f} |",
        f"| Rerank without / with (evidence recall@5, MRR) | {pc(rr['without']['evidence_recall@5'])}, {rr['without']['evidence_mrr']:.2f} / {pc(rr['with']['evidence_recall@5'])}, {rr['with']['evidence_mrr']:.2f} |",
        f"| End-to-end test accuracy (factual / multi-hop), BM25 / dense / hybrid / hybrid+rerank | {pc(e2e['bm25']['answer_accuracy']['factual'])}/{pc(e2e['bm25']['answer_accuracy']['multihop'])} · {pc(e2e['dense']['answer_accuracy']['factual'])}/{pc(e2e['dense']['answer_accuracy']['multihop'])} · {pc(e2e['hybrid']['answer_accuracy']['factual'])}/{pc(e2e['hybrid']['answer_accuracy']['multihop'])} · {pc(e2e['hybrid+rerank']['answer_accuracy']['factual'])}/{pc(e2e['hybrid+rerank']['answer_accuracy']['multihop'])} |",
        f"| First version (v1, before sentence reranking and extra safety routes), test | factual {pc(a1['answer_accuracy']['factual'])}, multi-hop {pc(a1['answer_accuracy']['multihop'])}, refusal {pc(a1['refusal_accuracy'])} |",
        f"| Dev vs test (gate tuned on dev only) | refusal {pc(d['refusal_accuracy'])} vs {pc(t['refusal_accuracy'])}; factual {pc(d['answer_accuracy']['factual'])} vs {pc(t['answer_accuracy']['factual'])} |",
        f"| Failures on all {r['gold']['total']} questions | {len(fails)}: "
        + ", ".join(f"{f['id']}" for f in fails)
        + " (see `results/failures.json`) |",
    ]
    return "| Item | Value |\n|---|---|\n" + "\n".join(rows) + "\n"


def bullets(r: dict, v1: dict, fails: list[dict]) -> str:
    t, rm, rr = r["test"], r["ablations"]["retrieval_mode"], r["ablations"]["rerank"]
    return (
        "# Resume bullets (numbers from code)\n\n"
        f"- Built an evidence-first RAG assistant over {r['corpus']['pages']} Victorian regulator pages ({r['corpus']['chunks']['medium']} chunks) with hybrid BM25 + dense retrieval, cross-encoder reranking, citation verification and a refusal policy; {pc(rm['hybrid']['evidence_recall@5'])} evidence recall@5 on a {r['gold']['total']}-question hand-labelled set.\n"
        f"- Measured, not asserted: held-out test refusal accuracy {pc(t['refusal_accuracy'])} on adversarial and unanswerable questions, reranking lifted evidence MRR from {rr['without']['evidence_mrr']:.2f} to {rr['with']['evidence_mrr']:.2f}, with ablations over retrieval mode, chunk size and reranking, and {len(fails)} documented failures.\n"
        "- Added a read-only data tool over a lakehouse gold layer (parameterised queries, no model-written SQL) and a router that sends counts to data and guidance to text; prompt-injection, compliance-ruling and out-of-jurisdiction questions are refused by rule.\n"
        "- Found and reported a blocked primary source (the Act is only available from hosts that disallow crawlers) and built on permitted sources instead of working around it.\n"
        "- FastAPI service and single-page UI with citations, pluggable LLM interface (local extractive default, Anthropic adapter), CI regression eval on a download-free embedder.\n"
    )


def sync() -> None:
    r, v1, f = load()
    Path("docs").mkdir(exist_ok=True)
    Path("docs/RESUME_BULLETS.md").write_text(bullets(r, v1, f), encoding="utf8")
    p = Path("README.md")
    p.write_text(
        re.sub(
            f"({re.escape(START)}).*?({re.escape(END)})",
            lambda m: m.group(1) + table(r, v1, f) + m.group(2),
            p.read_text(encoding="utf8"),
            flags=re.S,
        ),
        encoding="utf8",
    )


if __name__ == "__main__":
    sync()
    print("docs synced")
