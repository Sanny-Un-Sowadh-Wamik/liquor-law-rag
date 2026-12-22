"""Score the browser configuration with the same protocol as the full system: tune the gate on dev, score test once.

Run: python demo/evaluate_browser.py   (writes results/eval_browser.json)
"""

from __future__ import annotations

import itertools
import json
import statistics
from pathlib import Path

from liquorrag import corpus as C
from liquorrag.data_tool import DataTool
from liquorrag.embed import HashEmbedder
from liquorrag.evaluate import load_gold, run
from liquorrag.generate import ExtractiveLLM
from liquorrag.index import Index
from liquorrag.rag import Assistant, Settings


def main() -> None:
    emb = HashEmbedder()
    index = Index(C.load(Path("data/chunks_medium.jsonl")), emb, Path("data/cache"), None)
    data, llm = DataTool(), ExtractiveLLM(emb)
    gold = load_gold()
    dev, test = [q for q in gold if q["split"] == "dev"], [q for q in gold if q["split"] == "test"]
    best: tuple[float, float, float] = (-1.0, 0.0, 0.0)
    for md, mc in itertools.product([0.0, 0.1, 0.2, 0.3, 0.4], [0.3, 0.4, 0.5, 0.6, 0.7, 0.8]):
        _, s = run(Assistant(index, llm, data, Settings(mode="bm25", min_dense=md, min_cover=mc)), dev)
        score = (s["refusal_accuracy"] + statistics.mean(v for v in s["answer_accuracy"].values() if v is not None)) / 2
        if score > best[0]:
            best = (score, md, mc)
    gate = {"min_dense": best[1], "min_cover": best[2]}
    _, summary = run(Assistant(index, llm, data, Settings(mode="bm25", **gate)), test)
    out = {"retrieval": "bm25", "embedder": emb.name, "gate": gate, "test": summary}
    Path("results/eval_browser.json").write_text(json.dumps(out, indent=1) + "\n")
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
