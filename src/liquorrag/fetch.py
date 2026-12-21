"""Polite crawler for Liquor Control Victoria guidance pages on vic.gov.au (HTML, CC BY 4.0).

Honours robots.txt, 2 s between requests, identifiable User-Agent, depth 2 from the hub, liquor/RSA slugs only, at most 80 pages.
Raw HTML is stored under data/raw/pages/ (not committed); the manifest records URL, status, retrieval time and SHA-256.
"""

from __future__ import annotations

import hashlib
import json
import re
import time
import urllib.request
import urllib.robotparser
from datetime import UTC, datetime
from pathlib import Path

BASE = "https://www.vic.gov.au"
HUB = "/liquor-control-victoria"
UA = "portfolio-liquor-rag/0.1 (open-data portfolio project; honours robots.txt)"
SLUG = re.compile(r"liquor|rsa|responsible-service|alcohol|licen[cs]e|licensee|packaged|accord|forum", re.I)
MAX_PAGES, DELAY = 80, 2.0
RAW = Path("data/raw/pages")


def slug_of(path: str) -> str:
    return path.strip("/").replace("/", "__") or "home"


def links(html: str) -> list[str]:
    out = []
    for m in re.finditer(r'href="(/[a-z0-9][a-z0-9\-/]*)"', html):
        p = m.group(1).rstrip("/")
        if p and SLUG.search(p) and p not in out:
            out.append(p)
    return out


def get(url: str) -> tuple[int, str]:
    req = urllib.request.Request(url, headers={"User-Agent": UA})
    try:
        with urllib.request.urlopen(req, timeout=60) as r:
            return r.status, r.read().decode("utf8", "replace")
    except urllib.error.HTTPError as e:
        return e.code, ""


def crawl(max_pages: int = MAX_PAGES) -> list[dict]:
    rp = urllib.robotparser.RobotFileParser(f"{BASE}/robots.txt")
    rp.read()
    RAW.mkdir(parents=True, exist_ok=True)
    seen: dict[str, dict] = {}
    frontier = [(HUB, 0)]
    while frontier and len(seen) < max_pages:
        path, depth = frontier.pop(0)
        if path in seen:
            continue
        url = BASE + path
        if not rp.can_fetch(UA, url):
            seen[path] = {"url": url, "status": "blocked_by_robots"}
            continue
        f = RAW / f"{slug_of(path)}.html"
        if f.exists():
            html, status = f.read_text(encoding="utf8"), 200
        else:
            status, html = get(url)
            time.sleep(DELAY)
            if status == 200:
                f.write_text(html, encoding="utf8")
        rec = {"url": url, "path": path, "status": status, "retrieved": datetime.now(UTC).date().isoformat()}
        if status == 200:
            rec["sha256"] = hashlib.sha256(html.encode("utf8")).hexdigest()
            if depth < 2:
                frontier += [(p, depth + 1) for p in links(html) if p not in seen]
        seen[path] = rec
    return list(seen.values())


if __name__ == "__main__":
    recs = crawl()
    Path("data/raw/manifest.jsonl").write_text("\n".join(json.dumps(r) for r in recs), encoding="utf8")
    ok = [r for r in recs if r["status"] == 200]
    print(
        len(recs),
        "urls,",
        len(ok),
        "fetched ok,",
        sum(1 for r in recs if r["status"] == "blocked_by_robots"),
        "blocked by robots",
    )
