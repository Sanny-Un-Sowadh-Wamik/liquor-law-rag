"""The assistant: route -> retrieve -> gate -> generate -> verify -> cite."""

from __future__ import annotations

import re
import time
from dataclasses import asdict, dataclass, field

from .corpus import Chunk
from .data_tool import DataTool
from .generate import LLM, split_sentences, verify_answer
from .index import Index, tokens
from .router import (
    COMPLIANCE_REPLY,
    DISCLAIMER,
    INJECTION_REPLY,
    JURISDICTION_REPLY,
    NO_ACT_REPLY,
    NOT_FOUND_REPLY,
    route,
)


@dataclass
class Settings:
    mode: str = "hybrid"
    k: int = 4
    rerank: bool = False
    min_dense: float = 0.55  # refuse when the best dense cosine is below this ...
    min_cover: float = 0.45  # ... and the question's content words are poorly covered by the top chunks
    verify: bool = True


@dataclass
class Answer:
    question: str
    route: str
    text: str
    refused: bool
    citations: list[dict] = field(default_factory=list)
    sources: list[int] = field(default_factory=list)
    confidence: dict = field(default_factory=dict)
    verification: dict | None = None
    latency_ms: float = 0.0
    disclaimer: str = DISCLAIMER

    def to_dict(self) -> dict:
        return asdict(self)


class Assistant:
    def __init__(self, index: Index, llm: LLM, data_tool: DataTool | None = None, settings: Settings | None = None):
        self.index, self.llm, self.data, self.s = index, llm, data_tool, settings or Settings()

    def coverage(self, question: str, chunks: list[Chunk]) -> float:
        q = set(tokens(question))
        if not q:
            return 0.0
        ctx = set(tokens(" ".join(c.context for c in chunks)))
        return len(q & ctx) / len(q)

    def answer(self, question: str) -> Answer:
        t0 = time.perf_counter()
        r = route(question)
        if r == "injection":
            return self._done(Answer(question, r, INJECTION_REPLY, True), t0)
        if r == "compliance":
            return self._done(Answer(question, r, COMPLIANCE_REPLY, True), t0)
        if r == "jurisdiction":
            return self._done(Answer(question, r, JURISDICTION_REPLY, True), t0)
        if r == "no_act":
            return self._done(Answer(question, r, NO_ACT_REPLY, True), t0)
        if r == "data" and self.data is not None and self.data.has_scope(question):
            d = self.data.answer(question)
            if d.ok:
                return self._done(
                    Answer(
                        question,
                        "data",
                        d.text,
                        False,
                        [
                            {
                                "n": 1,
                                "title": "Victorian liquor licence register (P01 gold)",
                                "heading": f"as at {self.data.month}",
                                "url": "p01-liquor-lakehouse",
                                "updated": self.data.month,
                            }
                        ],
                        [1],
                        {"sql": d.sql, "filters": d.filters, "value": d.value},
                    ),
                    t0,
                )
            r = "text"
        hits = self.index.search(question, self.s.mode, self.s.k, self.s.rerank)
        chunks = [self.index.chunks[h.idx] for h in hits]
        conf = {
            "top_dense": round(max((h.dense for h in hits), default=0.0), 3),
            "coverage": round(self.coverage(question, chunks), 3),
        }
        if conf["top_dense"] < self.s.min_dense and conf["coverage"] < self.s.min_cover:
            return self._done(Answer(question, "text", NOT_FOUND_REPLY, True, confidence=conf), t0)
        text = self.llm.generate(question, chunks)
        if text.strip() == "NOT_FOUND":
            return self._done(Answer(question, "text", NOT_FOUND_REPLY, True, confidence=conf), t0)
        ver = verify_answer(text, chunks, self.index.embedder) if self.s.verify else None
        if ver is not None and not ver["supported"]:
            return self._done(Answer(question, "text", NOT_FOUND_REPLY, True, confidence=conf, verification=ver), t0)
        used = sorted({int(n) for n in re.findall(r"\[(\d+)\]", text) if 1 <= int(n) <= len(chunks)})
        cites = [
            {
                "n": n,
                "title": chunks[n - 1].title,
                "heading": chunks[n - 1].heading,
                "url": chunks[n - 1].url,
                "updated": chunks[n - 1].updated,
                "retrieved": chunks[n - 1].retrieved,
                "chunk_id": chunks[n - 1].chunk_id,
            }
            for n in used
        ]
        return self._done(Answer(question, "text", text, False, cites, used, conf, ver), t0)

    @staticmethod
    def _done(a: Answer, t0: float) -> Answer:
        a.latency_ms = round((time.perf_counter() - t0) * 1000, 1)
        return a


def sentences(text: str) -> list[str]:
    return split_sentences(text)
