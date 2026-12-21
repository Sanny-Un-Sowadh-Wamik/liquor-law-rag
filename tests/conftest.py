import pytest

from liquorrag.corpus import Chunk
from liquorrag.embed import HashEmbedder
from liquorrag.index import Index

PAGES = {
    "apply-general-liquor-licence": (
        "General liquor licence",
        {
            "Key features": "Sell alcohol for customers to drink at your venue until 1 am. Sell packaged alcohol for customers to take away until 11 pm.",
            "Trading hours": "Monday to Saturday 7 am to 1 am the following morning. Sunday 10 am to 1 am the following morning.",
        },
    ),
    "apply-packaged-liquor-licence": (
        "Packaged liquor licence",
        {
            "Key features": "Sell alcohol in sealed containers for customers to take away. Cannot sell alcohol to drink at your venue.",
            "Application fees": "If your floor space is zero to 750 square metres, the fee is $1,727.00. More than 750 square metres, the fee is $2,849.60.",
        },
    ),
    "demerit-points": (
        "Demerit points",
        {
            "Suspension": "5 points = 24-hour suspension. 10 points = 7-day suspension. 15 points = 28-day suspension.",
        },
    ),
    "apply-byo-liquor-permit": (
        "BYO permit",
        {
            "Key features": "A BYO permit allows customers to bring their own alcohol. Only for restaurants, clubs and commercial party buses.",
        },
    ),
}


def make_chunks() -> list[Chunk]:
    out = []
    for slug, (title, secs) in PAGES.items():
        for i, (h, t) in enumerate(secs.items(), 1):
            out.append(
                Chunk(
                    f"{slug}#{i}",
                    f"https://www.vic.gov.au/{slug}",
                    title,
                    h,
                    t,
                    "1 July 2026",
                    "2026-12-22",
                    f"{slug}{i}"[:12],
                    [],
                )
            )
    return out


@pytest.fixture
def chunks() -> list[Chunk]:
    return make_chunks()


@pytest.fixture
def index(chunks) -> Index:
    return Index(chunks, HashEmbedder())
