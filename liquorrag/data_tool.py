"""Read-only data tool over the P01 gold Parquet. The model never writes SQL: entities are extracted and fill fixed templates."""

from __future__ import annotations

import os
import re
from dataclasses import dataclass
from pathlib import Path

import duckdb

GOLD = Path(os.environ.get("P01_GOLD_DIR", Path.home() / "dev/portfolio/p01-liquor-lakehouse/data/gold"))
ROW_LIMIT = 15

# synonyms -> canonical category names (or a group handled separately)
CATEGORY_SYNONYMS: list[tuple[str, list[str]]] = [
    (r"late[- ]night \(?general\)?", ["Late night (general) Licence"]),
    (r"late[- ]night \(?on[- ]premises\)?", ["Late night (on-premises) Licence"]),
    (r"late[- ]night \(?packaged( liquor)?\)?", ["Late night (packaged liquor) Licence"]),
    (
        r"late[- ]night",
        ["Late night (general) Licence", "Late night (on-premises) Licence", "Late night (packaged liquor) Licence"],
    ),
    (r"packaged liquor|bottle shops?", ["Packaged Liquor Licence"]),
    (r"restaurant and cafe|restaurant|cafe|café", ["Restaurant and cafe Licence"]),
    (r"on[- ]premises", ["On-Premises Licence"]),
    (r"general licen[cs]es?", ["General Licence"]),
    (r"byo", ["BYO Permit"]),
    (r"remote seller", ["Remote Seller's Licence"]),
    (r"producer", ["Producer's Licence"]),
    (r"pre[- ]retail", ["Pre-retail Licence"]),
    (r"full club", ["Full Club Licence"]),
    (r"restricted club", ["Restricted Club Licence"]),
    (r"club licen[cs]es?", ["Full Club Licence", "Restricted Club Licence"]),
    (r"limited licen[cs]es?", ["Limited Licence"]),
]


@dataclass
class DataAnswer:
    ok: bool
    text: str
    value: float | int | list | None = None
    sql: str = ""
    filters: dict | None = None


class DataTool:
    def __init__(self, gold: Path = GOLD):
        self.con = duckdb.connect()
        self.con.sql(f"""create view cur as select d.licence_num, d.suburb, d.postcode, d.council, d.max_capacity, d.trades_after_11pm,
            c.category from '{gold}/dim_licence.parquet' d join '{gold}/dim_category.parquet' c using (category_key) where d.is_current""")
        self.month = self.con.sql(
            f"select strftime(max(snapshot_month),'%B %Y') from '{gold}/fact_licence_snapshot.parquet'"
        ).fetchone()[0]  # type: ignore[index]
        self.suburbs = {
            r[0] for r in self.con.sql("select distinct suburb from cur where suburb is not null").fetchall()
        }
        self.councils = {
            r[0]: self._nice(r[0])
            for r in self.con.sql("select distinct council from cur where council is not null").fetchall()
        }

    @staticmethod
    def _nice(council: str) -> str:
        return (
            re.sub(r" (CITY|SHIRE|RURAL CITY|BOROUGH OF)?\s?COUNCIL$", "", council)
            .replace(" CITY", "")
            .replace(" SHIRE", "")
            .title()
            .strip()
        )

    def extract(self, q: str) -> dict:
        ql = q.lower()
        cats: list[str] = []
        for pat, names in CATEGORY_SYNONYMS:
            if re.search(pat, ql):
                cats = names
                ql = re.sub(pat, " ", ql, count=1)
                break
        suburb = None
        for s in sorted(self.suburbs, key=len, reverse=True):
            if re.search(rf"\b{re.escape(s.lower())}\b", ql) and not re.search(
                rf"\b{re.escape(s.lower())} council\b", ql
            ):
                suburb = s
                break
        council = None
        if suburb is None or "council" in ql:
            for full, nice in sorted(self.councils.items(), key=lambda kv: -len(kv[1])):
                if re.search(rf"\b{re.escape(nice.lower())}\b", ql) and ("council" in ql or suburb is None):
                    council = full
                    break
        pc = re.search(r"\b(3\d{3})\b", ql)
        return {
            "categories": cats,
            "suburb": suburb if council is None else None,
            "council": council,
            "postcode": pc.group(1) if pc else None,
            "late": bool(re.search(r"after 11 ?pm|open after 11|trade[sd]? late", ql)),
        }

    @staticmethod
    def label(cats: list[str]) -> str:
        if not cats:
            return "liquor licences"
        if len(cats) == 3 and all(c.startswith("Late night") for c in cats):
            return "late-night licences"
        if len(cats) == 2 and all("Club" in c for c in cats):
            return "club licences"
        c = cats[0].lower()
        return c.replace("licence", "licences").replace("permit", "permits") if len(cats) == 1 else "licences"

    def _where(self, f: dict) -> tuple[str, list]:
        cond, args = [], []
        if f["categories"]:
            cond.append(f"category in ({','.join('?' * len(f['categories']))})")
            args += f["categories"]
        if f["suburb"]:
            cond.append("suburb = ?")
            args.append(f["suburb"])
        if f["council"]:
            cond.append("council = ?")
            args.append(f["council"])
        if f["postcode"]:
            cond.append("postcode = ?")
            args.append(f["postcode"])
        if f["late"]:
            cond.append("trades_after_11pm")
        return (" where " + " and ".join(cond)) if cond else "", args

    def answer(self, q: str) -> DataAnswer:
        f = self.extract(q)
        ql = q.lower()
        scope = (f["suburb"].title() if f["suburb"] else None) or (
            f["suburb"]
            or (self._nice(f["council"]) if f["council"] else None)
            or (f["postcode"] and f"postcode {f['postcode']}")
            or "Victoria"
        )
        label = self.label(f["categories"])
        if re.search(
            r"which (council|suburb)[^?]*(most|highest|largest|top)|top \d+ (councils|suburbs)|most (liquor )?licen[cs]es",
            ql,
        ):
            col = "council" if "council" in ql else "suburb"
            f2 = {**f, "suburb": None, "council": None, "postcode": None}
            where, args = self._where(f2)
            sql = f"select {col}, count(*) n from cur{where} {'and' if where else 'where'} {col} is not null group by 1 order by 2 desc, 1 asc limit {ROW_LIMIT}"
            rows = self.con.execute(sql, args).fetchall()
            if not rows:
                return DataAnswer(False, "No matching licences found.")
            top = rows[0]
            name = self._nice(top[0]) if col == "council" else top[0].title()
            return DataAnswer(
                True,
                f"As at {self.month}, the {col} with the most {label} is {name} ({top[1]:,}).",
                [(r[0], r[1]) for r in rows[:5]],
                sql,
                f,
            )
        if not (f["categories"] or f["suburb"] or f["council"] or f["postcode"] or f["late"]):
            if not re.search(r"how many|number of|count|total", ql):
                return DataAnswer(False, "I could not tell which licences you mean.")
        where, args = self._where(f)
        if re.search(r"capacity", ql):
            sql = f"select coalesce(sum(max_capacity), 0), count(max_capacity) from cur{where}"
            s, n = self.con.execute(sql, args).fetchone()  # type: ignore[misc]
            return DataAnswer(
                True,
                f"As at {self.month}, current {label} in {scope} have a combined maximum patron capacity of {int(s):,} (from {n:,} licences that report one).",
                int(s),
                sql,
                f,
            )
        sql = f"select count(*) from cur{where}"
        n = self.con.execute(sql, args).fetchone()[0]  # type: ignore[index]
        extra = " that trade after 11 pm" if f["late"] else ""
        return DataAnswer(
            True, f"As at {self.month}, there are {n:,} current {label}{extra} in {scope}.", int(n), sql, f
        )

    def has_scope(self, q: str) -> bool:
        """True when the question names a place or asks a state-wide count or ranking (so the data tool can answer it)."""
        if re.search(
            r"\b(19|20)\d{2}\b|\b(did|were|was|had|cancel\w*|issued|granted|refused|last (year|month)|liquor control victoria|commission)\b",
            q.lower(),
        ):
            return False  # the tool only knows the current register
        f = self.extract(q)
        return bool(
            f["suburb"]
            or f["council"]
            or f["postcode"]
            or re.search(r"\bvictoria\b|statewide|across the state|\bmost\b|\btop \d+", q.lower())
        )
