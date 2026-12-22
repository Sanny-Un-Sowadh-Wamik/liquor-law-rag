"""Assemble the static browser demo into demo/site/. Needs the chunk file and the lakehouse gold tables.

Run: python demo/build.py
"""

from __future__ import annotations

import json
import shutil
from importlib.util import find_spec
from pathlib import Path

from liquorrag.data_tool import GOLD, DataTool

ROOT = Path(__file__).resolve().parents[1]
SITE = ROOT / "demo/site"
MODULES = ["__init__", "corpus", "parse", "data_tool", "embed", "router", "generate", "index", "rag"]


def pct(x: float) -> str:
    return f"{x:.0%}"


def main() -> None:
    shutil.rmtree(SITE, ignore_errors=True)
    (SITE / "liquorrag").mkdir(parents=True)
    for m in MODULES:
        shutil.copy(ROOT / f"src/liquorrag/{m}.py", SITE / f"liquorrag/{m}.py")
    bm25 = find_spec("rank_bm25")
    assert bm25 and bm25.origin
    shutil.copy(bm25.origin, SITE / "rank_bm25.py")
    shutil.copy(ROOT / "demo/app.py", SITE / "app.py")
    shutil.copy(ROOT / "data/chunks_medium.jsonl", SITE / "chunks.jsonl")

    tool = DataTool(GOLD)
    tool.con.execute(
        "copy (select '' as licence_num, suburb, postcode, council, max_capacity, trades_after_11pm, category from cur "
        f"order by all) to '{SITE / 'licences.csv'}' (header true)"
    )
    mine = json.loads((ROOT / "results/eval_browser.json").read_text())
    full = json.loads((ROOT / "results/eval.json").read_text())["test"]
    (SITE / "config.json").write_text(json.dumps({"month": tool.month, "gate": mine["gate"]}))

    def line(t: dict) -> str:
        a = t["answer_accuracy"]
        return (f"{pct(a['factual'])} factual, {pct(a['multihop'])} multi-hop, {pct(t['refusal_accuracy'])} correct "
                f"refusals, {pct(t['false_refusal_rate'])} false refusals")  # fmt: skip

    page = (ROOT / "demo/index.template.html").read_text()
    page = (
        page.replace("{{N}}", str(mine["test"]["n"]))
        .replace("{{BROWSER}}", line(mine["test"]))
        .replace("{{FULL}}", line(full))
    )
    assert "{{" not in page
    (SITE / "index.html").write_text(page)
    (SITE / ".nojekyll").write_text("")
    notice = [
        "rank_bm25.py is from the rank-bm25 package (Apache License 2.0, https://github.com/dorianbrown/rank_bm25).",
        "Guidance text: Liquor Control Victoria, vic.gov.au (CC BY 4.0).",
        "Licence register: Liquor Control Victoria (CC BY 4.0).",
    ]
    (SITE / "THIRD_PARTY.txt").write_text("\n".join(notice) + "\n")
    print(SITE, sum(f.stat().st_size for f in SITE.rglob("*") if f.is_file()) // 1024, "KB")


if __name__ == "__main__":
    main()
