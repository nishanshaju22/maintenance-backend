import pydantic


class Chunk(pydantic.BaseModel):
    text: str
    page: str  # string: PDF page labels can be "iv" as well as "12"


class RAGChunkAndSRC(pydantic.BaseModel):
    chunks: list[Chunk]
    source_id: str | None = None
    meta: dict = {}


class RAGUpsertResult(pydantic.BaseModel):
    ingested: int


class RAGSearchResult(pydantic.BaseModel):
    hits: list[dict]  # full payload (+ score) for each retrieved chunk


class RAGQueryResult(pydantic.BaseModel):
    answer: str
    source: list[str]
    num_contexts: int
