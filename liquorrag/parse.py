"""Turn saved vic.gov.au HTML into clean, heading-structured sections."""

from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from pathlib import Path

from bs4 import BeautifulSoup, Tag

UPDATED = re.compile(r"(?:last )?updated[:\s]+(\d{1,2}\s+\w+\s+\d{4})", re.I)
DROP = ("nav", "footer", "header", "script", "style", "aside", "form", "noscript", "svg")
NOISE = re.compile(r"^(skip to|was this page helpful|share this page|print this page|back to top|contact us$)", re.I)


@dataclass
class Section:
    heading_path: list[str]
    text: str


@dataclass
class Page:
    url: str
    title: str
    updated: str | None
    sections: list[Section] = field(default_factory=list)

    @property
    def words(self) -> int:
        return sum(len(s.text.split()) for s in self.sections)


def clean(t: str) -> str:
    return re.sub(r"\s+", " ", t.replace("\xa0", " ")).strip()


def parse_html(html: str, url: str) -> Page:
    soup = BeautifulSoup(html, "lxml")
    for t in soup.find_all(DROP):
        t.decompose()
    main = soup.find("main") or soup.select_one("[role=main]") or soup.body or soup
    h1 = main.find("h1") or soup.find("h1")
    title = clean(h1.get_text(" ")) if h1 else clean(soup.title.get_text()) if soup.title else url
    title = re.sub(r"\s*\|\s*vic\.gov\.au$", "", title)
    full = clean(main.get_text(" "))
    m = UPDATED.search(full)
    path: list[str] = [title]
    sections: list[Section] = []
    buf: list[str] = []

    def flush() -> None:
        text = clean(" ".join(buf))
        if len(text.split()) >= 5:
            sections.append(Section(list(path), text))
        buf.clear()

    for el in main.descendants:
        if not isinstance(el, Tag):
            continue
        if el.name in ("h1", "h2", "h3", "h4"):
            flush()
            level = int(el.name[1])
            txt = clean(el.get_text(" "))
            if not txt or NOISE.match(txt):
                continue
            del path[max(1, level - 1) :]
            if level >= 2:
                path.append(txt)
        elif el.name in ("p", "li", "td", "th", "dt", "dd", "summary") and not el.find(["p", "li"]):
            txt = clean(el.get_text(" "))
            if txt and not NOISE.match(txt):
                buf.append(txt if el.name != "li" else "- " + txt)
    flush()
    # drop exact duplicate sections (menus repeated inside <main>)
    seen, uniq = set(), []
    for s in sections:
        k = s.text
        if k not in seen:
            seen.add(k)
            uniq.append(s)
    return Page(url=url, title=title, updated=m.group(1) if m else None, sections=uniq)


def load_pages(raw: Path = Path("data/raw/pages"), manifest: Path = Path("data/raw/manifest.jsonl")) -> list[Page]:
    meta = {json.loads(line)["path"]: json.loads(line) for line in manifest.read_text().splitlines() if line.strip()}
    pages = []
    for p, rec in meta.items():
        f = raw / (p.strip("/").replace("/", "__") + ".html")
        if rec.get("status") == 200 and f.exists():
            pages.append(parse_html(f.read_text(encoding="utf8"), rec["url"]))
    return pages
