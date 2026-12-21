"""`make eval`: tune the refusal gate on dev, evaluate on the held-out test split, run ablations, write results/ and figures/."""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from . import corpus as C  # noqa: E402
from .data_tool import DataTool  # noqa: E402
from .embed import FastEmbedder, HashEmbedder  # noqa: E402
from .evaluate import failures, load_gold, retrieval_metrics, run, tune_thresholds  # noqa: E402
from .generate import ExtractiveLLM  # noqa: E402
from .index import CrossEncoder, Index  # noqa: E402
from .rag import Assistant, Settings  # noqa: E402

CACHE = Path("data/cache")


def main(embedder_name: str = os.environ.get("EMBEDDER", "fastembed")) -> dict:
    Path("results").mkdir(exist_ok=True)
    Path("figures").mkdir(exist_ok=True)
    emb = FastEmbedder() if embedder_name == "fastembed" else HashEmbedder()
    gold = load_gold()
    dev, test = [q for q in gold if q["split"] == "dev"], [q for q in gold if q["split"] == "test"]
    ce = CrossEncoder()
    indexes = {name: Index(C.load(Path(f"data/chunks_{name}.jsonl")), emb, CACHE, ce) for name in C.CHUNK_PRESETS}
    idx = indexes["medium"]
    dt = DataTool()
    llm = ExtractiveLLM(emb, scorer=ce)

    settings, trace = tune_thresholds(idx, llm, dt, dev)
    rows_test, summ_test = run(Assistant(idx, llm, dt, settings), test)
    rows_dev, summ_dev = run(Assistant(idx, llm, dt, settings), dev)
    rows_all, summ_all = run(Assistant(idx, llm, dt, settings), gold)

    abl: dict[str, dict] = {"retrieval_mode": {}, "chunk_size": {}, "rerank": {}}
    text_gold = [q for q in gold if q["type"] in ("factual", "multihop")]
    for mode in ("bm25", "dense", "hybrid"):
        abl["retrieval_mode"][mode] = retrieval_metrics(idx, text_gold, mode)
    for name, ix in indexes.items():
        abl["chunk_size"][name] = {**retrieval_metrics(ix, text_gold, "hybrid"), "chunks": len(ix.chunks)}
    for rr in (False, True):
        abl["rerank"]["with" if rr else "without"] = retrieval_metrics(idx, text_gold, "hybrid", rerank=rr)
    # end-to-end answer accuracy for rerank on/off and modes (held-out test split)
    e2e = {}
    g: dict[str, Any] = {"min_dense": settings.min_dense, "min_cover": settings.min_cover}
    variants = {
        "bm25": Settings(mode="bm25", **g),
        "dense": Settings(mode="dense", **g),
        "hybrid": Settings(**g),
        "hybrid+rerank": Settings(rerank=True, **g),
    }
    for label, st in variants.items():
        e2e[label] = run(Assistant(idx, llm, dt, st), test)[1]
    res = {
        "embedder": emb.name,
        "llm": llm.name,
        "reranker": ce.name,
        "corpus": {"pages": len({c.url for c in idx.chunks}), "chunks": {k: len(v.chunks) for k, v in indexes.items()}},
        "gate": {"min_dense": settings.min_dense, "min_cover": settings.min_cover},
        "dev": summ_dev,
        "test": summ_test,
        "all": summ_all,
        "ablations": abl,
        "end_to_end_test": e2e,
        "gold": {"total": len(gold), "dev": len(dev), "test": len(test)},
    }
    Path("results/eval.json").write_text(json.dumps(res, indent=1))
    Path("results/threshold_trace.json").write_text(json.dumps(trace, indent=1))
    fails = failures(rows_all, gold)
    Path("results/failures.json").write_text(json.dumps(fails, indent=1))
    plot(abl)
    return res


def plot(abl: dict) -> None:
    fig, ax = plt.subplots(1, 3, figsize=(11, 3.2), sharey=True)
    for a, (title, d) in zip(
        ax,
        (("Retrieval mode", abl["retrieval_mode"]), ("Chunk size", abl["chunk_size"]), ("Reranking", abl["rerank"])),
        strict=True,
    ):
        names = list(d)
        x = range(len(names))
        a.bar(
            [i - 0.2 for i in x],
            [d[n]["evidence_recall@5"] for n in names],
            0.4,
            color="#7a1f3d",
            label="evidence recall@5",
        )
        a.bar([i + 0.2 for i in x], [d[n]["evidence_mrr"] for n in names], 0.4, color="#0b63a8", label="evidence MRR")
        a.set_xticks(list(x), names)
        a.set_title(title, fontsize=10, fontweight="bold")
        a.spines[["top", "right"]].set_visible(False)
    ax[0].legend(frameon=False, fontsize=8)
    ax[0].set_ylim(0, 1.05)
    fig.savefig("figures/ablations.png", dpi=150, bbox_inches="tight")


if __name__ == "__main__":
    r = main()
    print(json.dumps({k: r[k] for k in ("gate", "test")}, indent=1))
    print(json.dumps(r["ablations"]["retrieval_mode"], indent=1))
