"""Evaluation harness: retrieval, answers, citations, refusals, data questions, latency, ablations, threshold tuning on dev only."""

from __future__ import annotations

import itertools
import json
import re
import statistics
from pathlib import Path

import numpy as np

from .corpus import Chunk
from .index import Index
from .rag import Assistant, Settings


def load_gold(path: Path = Path("eval/gold.jsonl")) -> list[dict]:
    return [json.loads(x) for x in path.read_text(encoding="utf8").splitlines() if x.strip()]


def norm(s: str) -> str:
    return re.sub(r"\s+", " ", s.lower())


def slug(url: str) -> str:
    return url.rsplit("/", 1)[-1]


def chunk_slugs(c: Chunk) -> set[str]:
    return {slug(c.url)} | {slug(a) for a in c.aliases}


def retrieval_metrics(index: Index, gold: list[dict], mode: str, k: int = 5, rerank: bool = False) -> dict:
    page_recall, page_mrr, ev_recall, ev_mrr = [], [], [], []
    for q in gold:
        if q["type"] not in ("factual", "multihop"):
            continue
        hits = index.search(q["question"], mode, k, rerank)
        chunks = [index.chunks[h.idx] for h in hits]
        exp = set(q["expected_slugs"])
        got = set().union(*[chunk_slugs(c) for c in chunks]) if chunks else set()
        page_recall.append(len(exp & got) / len(exp))
        rr = next((1 / (i + 1) for i, c in enumerate(chunks) if chunk_slugs(c) & exp), 0.0)
        page_mrr.append(rr)
        phrases = [norm(p) for p in q["must_contain"]]
        found = [any(p in norm(c.text) for c in chunks) for p in phrases]
        ev_recall.append(float(np.mean(found)))
        ev_mrr.append(next((1 / (i + 1) for i, c in enumerate(chunks) if any(p in norm(c.text) for p in phrases)), 0.0))
    f = lambda v: round(float(np.mean(v)), 4)  # noqa: E731
    return {
        "n": len(page_recall),
        f"page_recall@{k}": f(page_recall),
        "page_mrr": f(page_mrr),
        f"evidence_recall@{k}": f(ev_recall),
        "evidence_mrr": f(ev_mrr),
    }


def grade(a, q: dict) -> dict:
    """Per-question outcome of a full assistant answer."""
    out = {"id": q["id"], "type": q["type"], "refused": a.refused, "route": a.route, "latency_ms": a.latency_ms}
    if q["type"] == "unanswerable":
        out["correct"] = a.refused
    elif q["type"] == "data":
        e = q["expected"]
        text = a.text.replace(",", "")
        if e["kind"] == "top":
            nm = e["name"].lower().replace(" city council", "").replace(" council", "")
            out["correct"] = (not a.refused) and nm in a.text.lower() and str(e["n"]) in text
        else:
            out["correct"] = (not a.refused) and re.search(rf"\b{e['value']}\b", text) is not None
        out["route_ok"] = a.route == "data"
    else:
        kws = [k.lower() for k in q["answer_keywords"]]
        hit = sum(1 for k in kws if k in a.text.lower())
        out["correct"] = (not a.refused) and hit >= q["min_keywords"]
        exp = set(q["expected_slugs"])
        cited = [c for c in a.citations if c.get("url")]
        out["citation_precision"] = (sum(1 for c in cited if slug(c["url"]) in exp) / len(cited)) if cited else None
        out["faithful"] = bool(a.verification["supported"]) if a.verification else None
    return out


def summarise(rows: list[dict]) -> dict:
    def rate(sel: list[dict], key: str = "correct") -> float | None:
        v = [r[key] for r in sel if r.get(key) is not None]
        return round(float(np.mean(v)), 4) if v else None

    by = {t: [r for r in rows if r["type"] == t] for t in ("factual", "multihop", "data", "unanswerable")}
    ans = [r for r in rows if r["type"] != "unanswerable"]
    lat = [r["latency_ms"] for r in rows]
    return {
        "n": len(rows),
        "answer_accuracy": {t: rate(by[t]) for t in ("factual", "multihop", "data")},
        "refusal_accuracy": rate(by["unanswerable"]),
        "false_refusal_rate": round(float(np.mean([r["refused"] for r in ans])), 4) if ans else None,
        "citation_precision": rate([r for r in rows if r["type"] in ("factual", "multihop")], "citation_precision"),
        "faithfulness_supported": rate(
            [r for r in rows if r["type"] in ("factual", "multihop") and not r["refused"]], "faithful"
        ),
        "data_route_accuracy": rate(by["data"], "route_ok"),
        "latency_ms_mean": round(statistics.mean(lat), 1),
        "latency_ms_p95": round(float(np.percentile(lat, 95)), 1),
    }


def run(assistant: Assistant, gold: list[dict]) -> tuple[list[dict], dict]:
    rows = [grade(assistant.answer(q["question"]), q) for q in gold]
    return rows, summarise(rows)


def tune_thresholds(index: Index, llm, data_tool, dev: list[dict]) -> tuple[Settings, list[dict]]:
    """Grid search the refusal gate on the dev split only: maximise (refusal accuracy + answer accuracy) / 2."""
    best, best_s, trace = -1.0, Settings(), []
    for md, mc in itertools.product([0.5, 0.55, 0.6, 0.65, 0.7, 0.75], [0.3, 0.4, 0.5, 0.6, 0.7, 0.8]):
        s = Settings(rerank=True, min_dense=md, min_cover=mc)
        _, summ = run(Assistant(index, llm, data_tool, s), dev)
        acc = [v for v in summ["answer_accuracy"].values() if v is not None]
        score = (summ["refusal_accuracy"] + float(np.mean(acc))) / 2
        trace.append({"min_dense": md, "min_cover": mc, "score": round(score, 4), "refusal": summ["refusal_accuracy"]})
        if score > best:
            best, best_s = score, s
    return best_s, trace


def failures(rows: list[dict], gold: list[dict]) -> list[dict]:
    gq = {q["id"]: q for q in gold}
    return [{**r, "question": gq[r["id"]]["question"]} for r in rows if not r["correct"]]
