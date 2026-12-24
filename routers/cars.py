import json
from pathlib import Path
from functools import cache
from fastapi import APIRouter
from custom_types import Vehicle

router = APIRouter()
CATALOG = Path(__file__).resolve().parent.parent / "catalog.json"


@cache
def _vehicles() -> list[Vehicle]:
    """Every distinct make/model/year we have a manual for, sorted."""
    data = json.loads(CATALOG.read_text(encoding="utf-8"))
    combos = {(d["make"], d["model"], d["year"]) for d in data.values()}
    return [Vehicle(make=mk, model=md, year=y) for mk, md, y in sorted(combos)]


@router.get("/make", response_model=list[str])
def get_make() -> list[str]:
    return sorted({v.make for v in _vehicles()})


@router.get("/vehicles", response_model=list[Vehicle])
def get_vehicles(make: str | None = None, model: str | None = None) -> list[Vehicle]:
    vehicles = []
    for v in _vehicles():
        if (make is None or v.make == make) and (model is None or v.model == model):
            vehicles.append(v)
    return vehicles