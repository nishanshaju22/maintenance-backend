from pydantic import BaseModel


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
