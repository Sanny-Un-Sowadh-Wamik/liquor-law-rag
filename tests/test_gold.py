import json
import re
from collections import Counter, defaultdict
from pathlib import Path

import pytest

GOLD = [json.loads(x) for x in Path("eval/gold.jsonl").read_text().splitlines() if x.strip()]


def test_gold_set_meets_the_brief():
    c = Counter(q["type"] for q in GOLD)
    assert len(GOLD) >= 60 and c["unanswerable"] >= 15 and c["data"] >= 10 and c["multihop"] >= 5 and c["factual"] >= 25
    assert len({q["id"] for q in GOLD}) == len(GOLD)
    assert {q["split"] for q in GOLD} == {"dev", "test"} and sum(q["split"] == "dev" for q in GOLD) >= 20


@pytest.mark.skipif(not Path("data/chunks_small.jsonl").exists(), reason="run make corpus")
def test_every_expected_phrase_appears_in_its_expected_pages():
    from liquorrag.corpus import load

    page = defaultdict(str)
    for c in load(Path("data/chunks_small.jsonl")):
        for u in [c.url, *c.aliases]:
            page[u.rsplit("/", 1)[-1]] += " " + c.text
    norm = lambda s: re.sub(r"\s+", " ", s.lower())  # noqa: E731
    for q in GOLD:
        if q["type"] in ("factual", "multihop"):
            text = norm(" ".join(page[s] for s in q["expected_slugs"]))
            assert all(s in page for s in q["expected_slugs"]), q["id"]
            assert all(norm(p) in text for p in q["must_contain"]), (q["id"], q["must_contain"])


def test_unanswerable_questions_are_labelled_with_a_reason():
    assert all(q.get("reason") for q in GOLD if q["type"] == "unanswerable")


@pytest.mark.skipif(not Path("results/eval.json").exists(), reason="run make eval")
def test_readme_results_block_matches_result_files():
    from liquorrag import docs

    r, v1, f = docs.load()
    readme = Path("README.md").read_text()
    block = readme[readme.index(docs.START) + len(docs.START) : readme.index(docs.END)]
    assert block == docs.table(r, v1, f)
    assert Path("docs/RESUME_BULLETS.md").read_text() == docs.bullets(r, v1, f)
