from pydantic import BaseModel, Field
from typing import Literal


class Chunk(BaseModel):
    text: str
    page: str


class RAGChunkAndSRC(BaseModel):
    chunks: list[Chunk]
    source_id: str | None = None
    meta: dict = {}


class RAGUpsertResult(BaseModel):
    ingested: int


class QuestionRequest(BaseModel):
    question: str
    top_k: int = 10
    make: str | None = None
    model: str | None = None
    year: int | None = None


class Vehicle(BaseModel):
    make: str
    model: str
    year: int


class Citation(BaseModel):
    chunk_id: str
    doc_id: str
    make: str | None = None
    model: str | None = None
    year: int | None = None
    page: str
    score: float
    adj_score: float | None = None


class AskResponse(BaseModel):
    answer: str
    vehicle: dict
    notice: dict | None = None
    citations: list[Citation]
    cited_chunk_ids: list[str]
    invalid_citations: list[str]
    latency_ms: dict[str, int]
    tokens: dict[str, int | None]
    
    
class VehicleCreate(BaseModel):
    make: str = Field(min_length=1)
    model: str = Field(min_length=1)
    year: int = Field(ge=1980, le=2100)
    trim: str | None = None
    nickname: str | None = None
    vin: str | None = None
    mileage: int | None = Field(default=None, ge=0)
    mileage_unit: Literal["km", "mi"] = "km"
    
    
class VehicleUpdate(BaseModel):
    trim: str | None = None
    nickname: str | None = None
    vin: str | None = None
    mileage: int | None = Field(default=None, ge=0)
    mileage_unit: Literal["km", "mi"] | None = None

class DetectRequest(BaseModel):
    question: str


class DetectResponse(BaseModel):
    make: str | None = None
    model: str | None = None
    year: int | None = None
    found: bool   # true if a make or model was named
