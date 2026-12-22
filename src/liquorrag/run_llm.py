"""`python -m liquorrag.run_llm`: the held-out test split, same retrieval and refusal gate, extractive vs a hosted LLM.

Needs OPENAI_API_KEY. Writes results/eval_llm.json. The gate is the one tuned on dev for the extractive generator;
nothing is tuned for the LLM, so the comparison isolates the answer generator.
"""

from __future__ import annotations

import json
from pathlib import Path

from . import corpus as C
from .data_tool import DataTool
from .embed import FastEmbedder
from .evaluate import load_gold, run
from .generate import ExtractiveLLM, OpenAILLM
from .index import CrossEncoder, Index
from .rag import Assistant, Settings


def main() -> None:
    gate = json.loads(Path("results/eval.json").read_text())["gate"]
    emb, ce = FastEmbedder(), CrossEncoder()
    idx = Index(C.load(Path("data/chunks_medium.jsonl")), emb, Path("data/cache"), ce)
    settings = Settings(rerank=True, min_dense=float(gate["min_dense"]), min_cover=float(gate["min_cover"]))
    test = [q for q in load_gold() if q["split"] == "test"]
    data = DataTool()
    llm = OpenAILLM()
    out: dict = {"model": llm.model, "questions": len(test), "gate": gate}
    for name, generator in (("extractive", ExtractiveLLM(emb, scorer=ce)), ("llm", llm)):
        rows, summary = run(Assistant(idx, generator, data, settings), test)
        out[name] = {"summary": summary, "rows": rows}
    out["usage"] = llm.usage
    Path("results/eval_llm.json").write_text(json.dumps(out, indent=1, default=str) + "\n")
    print(json.dumps({k: out[k]["summary"] for k in ("extractive", "llm")}, indent=1))
    print(llm.usage)


if __name__ == "__main__":
    main()
