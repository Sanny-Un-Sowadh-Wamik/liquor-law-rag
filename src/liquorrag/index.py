"""Hybrid index: BM25 + dense vectors (exact cosine), reciprocal-rank fusion, optional cross-encoder rerank."""

from __future__ import annotations

import hashlib
import re
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from rank_bm25 import BM25Okapi

from .corpus import Chunk
from .embed import Embedder

STOP = set(
    "a an and are as at be by can do does for from has have how i if in is it its me my of on or our so than that the their then there these they this to was we what when where which who whom why will with would you your".split()
)
TOKEN = re.compile(r"[a-z0-9$%]+")
RRF_K = 60


def tokens(text: str) -> list[str]:
    return [t for t in TOKEN.findall(text.lower()) if t not in STOP]


@dataclass
class Hit:
    idx: int
    score: float
    dense: float
    bm25: float


class Index:
    def __init__(self, chunks: list[Chunk], embedder: Embedder, cache_dir: Path | None = None, reranker=None):
        self.chunks, self.embedder, self.reranker = chunks, embedder, reranker
        self.bm25 = BM25Okapi([tokens(c.context) for c in chunks])
        key = hashlib.sha256((embedder.name + "".join(c.sha for c in chunks)).encode()).hexdigest()[:16]
        f = cache_dir / f"emb_{key}.npy" if cache_dir else None
        if f and f.exists():
            self.vecs = np.load(f)
        else:
            self.vecs = np.vstack(
                [embedder.embed([c.context for c in chunks[i : i + 64]]) for i in range(0, len(chunks), 64)]
            )
            if f:
                cache_dir.mkdir(parents=True, exist_ok=True)  # type: ignore[union-attr]
                np.save(f, self.vecs)

    def search(self, q: str, mode: str = "hybrid", k: int = 5, rerank: bool = False, pool: int = 25) -> list[Hit]:
        qv = self.embedder.embed([q], query=True)[0]
        dense = self.vecs @ qv
        bm = np.asarray(self.bm25.get_scores(tokens(q)), dtype=float)
        d_rank = np.argsort(-dense)
        b_rank = np.argsort(-bm)
        if mode == "dense":
            order = d_rank
            score = dense
        elif mode == "bm25":
            order = b_rank
            score = bm
        else:
            rd, rb = np.empty(len(dense), int), np.empty(len(dense), int)
            rd[d_rank], rb[b_rank] = np.arange(len(dense)), np.arange(len(dense))
            score = 1.0 / (RRF_K + rd + 1) + 1.0 / (RRF_K + rb + 1)
            order = np.argsort(-score)
        cand = order[: max(pool, k)] if rerank else order[:k]
        hits = [Hit(int(i), float(score[i]), float(dense[i]), float(bm[i])) for i in cand]
        if rerank and self.reranker is not None:
            sc = list(self.reranker.rerank(q, [self.chunks[h.idx].context for h in hits]))
            hits = [h for _, h in sorted(zip(sc, hits, strict=True), key=lambda x: -x[0])]
            for s, h in zip(sorted(sc, reverse=True), hits, strict=True):
                h.score = float(s)
        return hits[:k]


class CrossEncoder:
    """fastembed cross-encoder reranker (ONNX)."""

    def __init__(self, model: str = "Xenova/ms-marco-MiniLM-L-6-v2"):
        from fastembed.rerank.cross_encoder import TextCrossEncoder

        self.model = TextCrossEncoder(model_name=model)
        self.name = model

    def rerank(self, query: str, docs: list[str]) -> list[float]:
        return [float(x) for x in self.model.rerank(query, docs)]
