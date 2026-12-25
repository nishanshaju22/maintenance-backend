"""Read-only access to data/catalog.json: which makes, models and years the manuals cover."""
import json
from functools import cache
from pathlib import Path

from app.schemas import Vehicle

CATALOG = Path(__file__).resolve().parent.parent / "data" / "catalog.json"

@cache
def vehicles() -> list[Vehicle]:
    """Every distinct make/model/year in the catalog."""
    data = json.loads(CATALOG.read_text(encoding="utf-8"))
    combos = {(d["make"], d["model"], d["year"]) for d in data.values()}
    return [Vehicle(make=mk, model=md, year=y) for mk, md, y in sorted(combos)]


def makes() -> list[str]:
    return sorted({v.make for v in vehicles()})


def models(make: str | None = None) -> list[str]:
    return sorted({v.model for v in vehicles() if make is None or v.make == make})
