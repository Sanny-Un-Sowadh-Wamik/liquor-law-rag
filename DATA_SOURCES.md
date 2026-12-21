# Data sources

| Source | URL | Licence / terms | Retrieved | Use |
|---|---|---|---|---|
| Liquor Control Victoria guidance pages (66 unique pages after de-duplicating alias URLs) | https://www.vic.gov.au/liquor-control-victoria and linked pages | CC BY 4.0, © State Government of Victoria (https://www.vic.gov.au/copyright) | 2026-12-22 | RAG corpus |
| Victorian liquor licence register (P01 gold) | https://discover.data.vic.gov.au/dataset/victorian-liquor-licences-by-location | CC BY 4.0, Liquor Control Victoria | 2026-12-21 | data tool |

Not used (blocked by robots.txt or 403 to automated clients; see DECISIONS ADR-001): *Liquor Control Reform Act 1998* PDF/DOCX on `content.legislation.vic.gov.au`; AustLII.

Crawl conduct: robots.txt honoured, 2 s between requests, identifiable User-Agent, depth 2, 76 URLs. Raw HTML stays out of git (`data/` is ignored; `make corpus` re-fetches).
Every chunk stores URL, title, heading path, the page's own "last updated" date, retrieval date and a content hash. The assistant shows both dates and does not claim currency beyond the retrieval date.
