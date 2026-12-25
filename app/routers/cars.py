import json
from pathlib import Path
from functools import cache
from fastapi import APIRouter, Depends, HTTPException
from app.schemas import Vehicle, VehicleCreate, VehicleUpdate
from datetime import datetime, timezone
from app.db import get_conn
from uuid import UUID

router = APIRouter()
CATALOG = Path(__file__).resolve().parent.parent.parent / "data" / "catalog.json"


@cache
def _vehicles() -> list[Vehicle]:
    """Every distinct make/model/year we have a manual for, sorted."""
    data = json.loads(CATALOG.read_text(encoding="utf-8"))
    combos = {(d["make"], d["model"], d["year"]) for d in data.values()}
    return [Vehicle(make=mk, model=md, year=y) for mk, md, y in sorted(combos)]


@router.get("/make", response_model=list[str])
def get_make() -> list[str]:
    return sorted({v.make for v in _vehicles()})


@router.get("/vehicles-catalog", response_model=list[Vehicle])
def get_vehicles(make: str | None = None, model: str | None = None) -> list[Vehicle]:
    vehicles = []
    for v in _vehicles():
        if (make is None or v.make == make) and (model is None or v.model == model):
            vehicles.append(v)
    return vehicles

@router.post("/vehicles", status_code=201)
def create_vehicle(body: VehicleCreate, user_id: str = "e148e0e3-1c95-45d0-96d4-c3d0052ea28f", conn=Depends(get_conn)):

    vehicles = _vehicles()
    makes = {v.make for v in vehicles}
    if body.make not in makes:
        raise HTTPException(400, f"unknown make '{body.make}'")

    models = {v.model for v in vehicles if v.make == body.make}
    if body.model not in models:
        raise HTTPException(400, f"'{body.model}' is not a known {body.make} model")
    
    mileage_at = datetime.now(timezone.utc) if body.mileage is not None else None

    row = conn.execute(
        """insert into vehicles (user_id, make, model, year, trim, nickname, vin,
                                mileage, mileage_unit, mileage_updated_at)
        values (%s, %s, %s, %s, %s, %s, %s, %s, %s, %s) returning *""",
        (user_id, body.make, body.model, body.year, body.trim, body.nickname,
        body.vin, body.mileage, body.mileage_unit, mileage_at)).fetchone()
    
    return row

@router.patch("/vehicles/{vehicle_id}")
def update_vehicle(vehicle_id: UUID, body: VehicleUpdate,
                   user_id: str = "e148e0e3-1c95-45d0-96d4-c3d0052ea28f",
                   conn=Depends(get_conn)):
    changes = body.model_dump(exclude_unset=True)
    
    if not changes:
        raise HTTPException(400, "nothing to update")

    if "mileage" in changes:
        changes["mileage_updated_at"] = datetime.now(timezone.utc)

    cols = ", ".join(f"{k} = %s" for k in changes)
    row = conn.execute(
        f"""update vehicles set {cols}
            where id = %s and user_id = %s and deleted_at is null
            returning *""",
        (*changes.values(), vehicle_id, user_id)).fetchone()
    
    if row is None:
        raise HTTPException(404, "vehicle not found")
    
    return row