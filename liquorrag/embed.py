"""Embedders. `FastEmbedder` (ONNX, no PyTorch) is the default; `HashEmbedder` needs no download and powers CI tests."""

from __future__ import annotations

import hashlib
import os
import re
from typing import Protocol

import numpy as np

MODEL = os.environ.get("EMBED_MODEL", "BAAI/bge-small-en-v1.5")
TOKEN = re.compile(r"[a-z0-9]+")


class Embedder(Protocol):
    name: str

    def embed(self, texts: list[str], query: bool = False) -> np.ndarray: ...


class HashEmbedder:
    """Deterministic hashed bag-of-words (unigrams + bigrams) projected to 384 dims; lexical, not semantic."""

    name = "hash-384"

    def __init__(self, dim: int = 384):
        self.dim = dim

    def embed(self, texts: list[str], query: bool = False) -> np.ndarray:  # noqa: ARG002
        out = np.zeros((len(texts), self.dim), dtype=np.float32)
        for i, t in enumerate(texts):
            toks = TOKEN.findall(t.lower())
            grams = toks + [f"{a}_{b}" for a, b in zip(toks, toks[1:], strict=False)]
            for g in grams:
                h = int.from_bytes(hashlib.blake2b(g.encode(), digest_size=8).digest(), "little")
                out[i, h % self.dim] += 1.0 if (h >> 63) & 1 else -1.0
        n = np.linalg.norm(out, axis=1, keepdims=True)
        return out / np.clip(n, 1e-9, None)


class FastEmbedder:
    name = MODEL

    def __init__(self, model: str = MODEL):
        from fastembed import TextEmbedding

        self.model = TextEmbedding(model_name=model)
        self.name = model

    def embed(self, texts: list[str], query: bool = False) -> np.ndarray:
        # bge models use an instruction prefix for queries
        if query:
            texts = ["Represent this sentence for searching relevant passages: " + t for t in texts]
        v = np.asarray(list(self.model.embed(texts)), dtype=np.float32)
        return v / np.clip(np.linalg.norm(v, axis=1, keepdims=True), 1e-9, None)
