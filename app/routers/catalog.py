"""Reference data: what the manuals cover. Read-only, no database."""
from fastapi import APIRouter

from app import catalog
from app.schemas import DetectRequest, DetectResponse, Vehicle
from rag.vehicle import parse_vehicle

router = APIRouter()

@router.get("/makes", response_model=list[str])
def get_makes() -> list[str]:
    return catalog.makes()


@router.get("/models", response_model=list[str])
def get_models(make: str | None = None) -> list[str]:
    return catalog.models(make)


@router.get("/vehicles", response_model=list[Vehicle])
def get_catalog_vehicles(make: str | None = None, model: str | None = None) -> list[Vehicle]:
    return [v for v in catalog.vehicles()
            if (make is None or v.make == make) and (model is None or v.model == model)]


@router.post("/detect", response_model=DetectResponse)
def detect_vehicle(body: DetectRequest) -> DetectResponse:
    v = parse_vehicle(body.question)
    return DetectResponse(**v, found=bool(v["make"] or v["model"]))
