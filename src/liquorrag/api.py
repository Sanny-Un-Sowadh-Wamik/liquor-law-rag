"""FastAPI service + single-page UI. `uvicorn liquorrag.api:app`. Configuration through environment variables (see .env.example)."""

from __future__ import annotations

import json
import os
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any

from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse
from pydantic import BaseModel, Field

from . import corpus as C
from .data_tool import GOLD, DataTool
from .embed import FastEmbedder, HashEmbedder
from .generate import AnthropicLLM, ExtractiveLLM, OpenAILLM
from .index import CrossEncoder, Index
from .rag import Assistant, Settings
from .router import DISCLAIMER

WEB = Path(__file__).resolve().parents[2] / "web"


class AskRequest(BaseModel):
    question: str = Field(min_length=3, max_length=500)


def build_assistant() -> Assistant:
    emb = HashEmbedder() if os.environ.get("EMBEDDER") == "hash" else FastEmbedder()
    chunks = C.load(Path(os.environ.get("CHUNKS", "data/chunks_medium.jsonl")))
    rerank = os.environ.get("RERANK", "1") == "1"
    ce = CrossEncoder() if rerank else None
    index = Index(chunks, emb, Path("data/cache"), ce)
    provider = os.environ.get("LLM", "")
    remote = {"anthropic": AnthropicLLM, "openai": OpenAILLM}.get(provider)
    llm = remote() if remote else ExtractiveLLM(emb, scorer=ce)
    data = DataTool() if (GOLD / "dim_licence.parquet").exists() else None
    gate = {"min_dense": 0.5, "min_cover": 0.3}
    ev = Path("results/eval.json")
    if ev.exists():
        gate = json.loads(ev.read_text())["gate"]
    return Assistant(
        index,
        llm,
        data,
        Settings(rerank=rerank, min_dense=float(gate["min_dense"]), min_cover=float(gate["min_cover"])),
    )


def create_app(assistant: Assistant | None = None) -> FastAPI:
    state: dict[str, Any] = {"a": assistant}

    @asynccontextmanager
    async def lifespan(_: FastAPI):
        if state["a"] is None:
            state["a"] = build_assistant()
        yield

    app = FastAPI(
        title="Victorian liquor licensing assistant",
        version="0.1.0",
        lifespan=lifespan,
        description=DISCLAIMER + " Answers cite their sources or say they cannot find them.",
    )

    @app.get("/health")
    def health() -> dict:
        a = state["a"]
        return {
            "status": "ok" if a else "loading",
            "chunks": len(a.index.chunks) if a else 0,
            "llm": a.llm.name if a else None,
        }

    @app.post("/ask")
    def ask(req: AskRequest) -> dict:
        if state["a"] is None:
            raise HTTPException(503, "assistant not ready")
        return state["a"].answer(req.question.strip()).to_dict()

    @app.get("/sources")
    def sources() -> list[dict]:
        a = state["a"]
        if a is None:
            raise HTTPException(503, "assistant not ready")
        seen: dict[str, dict] = {}
        for c in a.index.chunks:
            seen.setdefault(c.url, {"url": c.url, "title": c.title, "updated": c.updated, "retrieved": c.retrieved})
        return sorted(seen.values(), key=lambda x: x["title"])

    @app.get("/", include_in_schema=False)
    def ui() -> FileResponse:
        return FileResponse(WEB / "index.html")

    return app


app = create_app()
