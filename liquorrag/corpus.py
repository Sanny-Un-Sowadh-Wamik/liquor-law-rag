"""Corpus build: dedupe alias URLs, exclude named-party enforcement lists, chunk by heading with size-capped windows."""

from __future__ import annotations

import hashlib
import json
import re
from dataclasses import asdict, dataclass
from pathlib import Path

from .parse import Page, load_pages

# Pages listing named businesses and penalties: excluded (not needed for guidance questions; avoids republishing named-party outcomes).
EXCLUDE_PATHS = (
    "/liquor-enforcement-actions",
    "/enforcement-actions-liquor-industry",
    "/liquor-commission-hearings-decisions",
    "/liquor-decisions-and-hearings",
)
CHUNK_PRESETS = {"small": 90, "medium": 180, "large": 360}  # target words per chunk


@dataclass
class Chunk:
    chunk_id: str
    url: str
    title: str
    heading: str
    text: str
    updated: str | None
    retrieved: str
    sha: str
    aliases: list[str]

    @property
    def context(self) -> str:
        """Text used for retrieval: page title and heading are part of what the chunk is about."""
        return f"{self.title} > {self.heading}\n{self.text}"


def dedupe(pages: list[Page]) -> list[tuple[Page, list[str]]]:
    by_hash: dict[str, tuple[Page, list[str]]] = {}
    for p in pages:
        if any(p.url.endswith(x) for x in EXCLUDE_PATHS):
            continue
        h = hashlib.sha256("\n".join(s.text for s in p.sections).encode()).hexdigest()
        if h in by_hash:
            by_hash[h][1].append(p.url)
        else:
            by_hash[h] = (p, [])
    return list(by_hash.values())


def split_words(text: str, size: int, overlap: int) -> list[str]:
    sents = re.split(r"(?<=[.!?:])\s+(?=[A-Z0-9\-•])|\s+-\s+(?=[A-Z])", text)
    out: list[str] = []
    cur: list[str] = []
    n = 0
    for s in sents:
        w = len(s.split())
        if cur and n + w > size:
            out.append(" ".join(cur))
            tail: list[str] = []
            m = 0
            for x in reversed(cur):
                if m + len(x.split()) > overlap:
                    break
                tail.insert(0, x)
                m += len(x.split())
            cur, n = tail, m
        cur.append(s)
        n += w
    if cur:
        out.append(" ".join(cur))
    return out


def build_chunks(pages: list[Page], size: int = CHUNK_PRESETS["medium"], retrieved: str = "2026-12-22") -> list[Chunk]:
    chunks: list[Chunk] = []
    for page, aliases in dedupe(pages):
        slug = page.url.rsplit("/", 1)[-1]
        n = 0
        for sec in page.sections:
            parts = (
                split_words(sec.text, size, overlap=max(10, size // 6))
                if len(sec.text.split()) > size * 1.25
                else [sec.text]
            )
            for part in parts:
                n += 1
                chunks.append(
                    Chunk(
                        chunk_id=f"{slug}#{n}",
                        url=page.url,
                        title=page.title,
                        heading=" > ".join(sec.heading_path[1:]) or page.title,
                        text=part,
                        updated=page.updated,
                        retrieved=retrieved,
                        sha=hashlib.sha256(part.encode()).hexdigest()[:12],
                        aliases=aliases,
                    )
                )
    return chunks


def save(chunks: list[Chunk], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(json.dumps(asdict(c)) for c in chunks), encoding="utf8")


def load(path: Path) -> list[Chunk]:
    return [Chunk(**json.loads(line)) for line in path.read_text(encoding="utf8").splitlines() if line.strip()]


if __name__ == "__main__":
    pages = load_pages()
    for name, size in CHUNK_PRESETS.items():
        ch = build_chunks(pages, size)
        save(ch, Path(f"data/chunks_{name}.jsonl"))
        print(name, len(ch), "chunks", sum(len(c.text.split()) for c in ch) // len(ch), "avg words")
    print(len(dedupe(pages)), "unique pages")
