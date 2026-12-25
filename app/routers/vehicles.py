"""A user's saved cars (the `vehicles` table)."""
from datetime import datetime, timezone
from uuid import UUID

from fastapi import APIRouter, Depends, HTTPException

from app import catalog
from app.db import get_conn
from app.schemas import VehicleCreate, VehicleUpdate

router = APIRouter()

# Placeholder until auth exists: swap this for a dependency that reads the JWT.
DEV_USER_ID = "e148e0e3-1c95-45d0-96d4-c3d0052ea28f"


@router.post("", status_code=201)
def create_vehicle(body: VehicleCreate, user_id: str = DEV_USER_ID, conn=Depends(get_conn)):
    if body.make not in catalog.makes():
        raise HTTPException(400, f"unknown make '{body.make}'")
    if body.model not in catalog.models(body.make):
        raise HTTPException(400, f"'{body.model}' is not a known {body.make} model")

    mileage_at = datetime.now(timezone.utc) if body.mileage is not None else None
    return conn.execute(
        """insert into vehicles (user_id, make, model, year, trim, nickname, vin,
                                 mileage, mileage_unit, mileage_updated_at)
           values (%s, %s, %s, %s, %s, %s, %s, %s, %s, %s) returning *""",
        (user_id, body.make, body.model, body.year, body.trim, body.nickname,
         body.vin, body.mileage, body.mileage_unit, mileage_at)).fetchone()


@router.get("")
def list_vehicles(user_id: str = DEV_USER_ID, conn=Depends(get_conn)):
    return conn.execute(
        """select * from vehicles
           where user_id = %s and deleted_at is null
           order by created_at desc""",
        (user_id,)).fetchall()


@router.get("/{vehicle_id}")
def get_vehicle(vehicle_id: UUID, user_id: str = DEV_USER_ID, conn=Depends(get_conn)):
    row = conn.execute(
        """select * from vehicles
           where id = %s and user_id = %s and deleted_at is null""",
        (vehicle_id, user_id)).fetchone()
    if row is None:
        raise HTTPException(404, "vehicle not found")
    return row


@router.patch("/{vehicle_id}")
def update_vehicle(vehicle_id: UUID, body: VehicleUpdate,
                   user_id: str = DEV_USER_ID, conn=Depends(get_conn)):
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


@router.delete("/{vehicle_id}", status_code=204)
def delete_vehicle(vehicle_id: UUID, user_id: str = DEV_USER_ID, conn=Depends(get_conn)):
    """Soft delete: old chats keep pointing at the car."""
    row = conn.execute(
        """update vehicles set deleted_at = now()
           where id = %s and user_id = %s and deleted_at is null
           returning id""",
        (vehicle_id, user_id)).fetchone()
    if row is None:
        raise HTTPException(404, "vehicle not found")
