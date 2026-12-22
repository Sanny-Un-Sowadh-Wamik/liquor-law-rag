"""Glue between the web page and the project's own Python code, run inside the browser by Pyodide.

Configuration: BM25 retrieval, a download-free hashed embedder for the refusal gate and answer verification, the
extractive sentence picker, no cross-encoder. The gate values come from results/eval_browser.json (tuned on dev).
"""

from __future__ import annotations

import json
from pathlib import Path

import duckdb

from liquorrag import corpus as C
from liquorrag.data_tool import DataTool
from liquorrag.embed import HashEmbedder
from liquorrag.generate import ExtractiveLLM
from liquorrag.index import Index
from liquorrag.rag import Assistant, Settings


class CsvDataTool(DataTool):
    """The same read-only data tool, loaded from a small CSV export (no names or licence numbers), not Parquet."""

    def __init__(self, csv: Path, month: str):
        self.con = duckdb.connect()
        self.con.execute(
            "create table cur as select * from read_csv(?, header=true, columns={'licence_num':'VARCHAR', "
            "'suburb':'VARCHAR','postcode':'VARCHAR','council':'VARCHAR','max_capacity':'BIGINT', "
            "'trades_after_11pm':'BOOLEAN','category':'VARCHAR'})",
            [str(csv)],
        )
        self.month = month
        self.suburbs = {
            r[0] for r in self.con.execute("select distinct suburb from cur where suburb is not null").fetchall()
        }
        self.councils = {
            r[0]: self._nice(r[0])
            for r in self.con.execute("select distinct council from cur where council is not null").fetchall()
        }


def build(root: Path = Path(".")) -> Assistant:
    cfg = json.loads((root / "config.json").read_text())
    emb = HashEmbedder()
    index = Index(C.load(root / "chunks.jsonl"), emb, None, None)
    data = CsvDataTool(root / "licences.csv", cfg["month"])
    settings = Settings(mode="bm25", min_dense=cfg["gate"]["min_dense"], min_cover=cfg["gate"]["min_cover"])
    return Assistant(index, ExtractiveLLM(emb), data, settings)
