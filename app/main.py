import logging
from contextlib import asynccontextmanager
import inngest
import inngest.fast_api
from fastapi import FastAPI
from app.routers.catalog import router as catalog_router
from app.routers.vehicles import router as vehicles_router
from app.schemas import AskResponse, Citation, QuestionRequest, RAGUpsertResult
from rag.ingest import ingest_pdf
from rag.pipeline import PipelineConfig, answer_question
from dotenv import load_dotenv
from app.db import close_pool, open_pool

load_dotenv()

inngest_client = inngest.Inngest(
    app_id="pitwall_backend",
    logger=logging.getLogger("uvicorn"),
    is_production=False,
    serializer=inngest.PydanticSerializer(),
)

@inngest_client.create_function(
    fn_id="RAG Ingest PDF",
    trigger=inngest.TriggerEvent(event="rag/ingest_pdf"),
    concurrency=[inngest.Concurrency(limit=1)],
)
async def rag_ingest_pdf(ctx: inngest.Context):
    def _ingest() -> RAGUpsertResult:
        d = ctx.event.data
        n = ingest_pdf(d["pdf_path"], d["source_id"], d.get("meta", {}))
        return RAGUpsertResult(ingested=n)

    ingested = await ctx.step.run("ingest-pdf", _ingest, output_type=RAGUpsertResult)
    return ingested.model_dump()

@asynccontextmanager
async def lifespan(app: FastAPI):
    open_pool()      
    yield
    close_pool()


app = FastAPI(title="pitwall-backend", lifespan=lifespan)
app.include_router(catalog_router, prefix="/catalog", tags=["catalog"])
app.include_router(vehicles_router, prefix="/vehicles", tags=["vehicles"])

inngest.fast_api.serve(app, inngest_client, [rag_ingest_pdf])


@app.get("/health")
def health():
    return {"message": "Healthy!"}

@app.post("/ask", response_model=AskResponse)
def ask(payload: QuestionRequest):
    vehicle = None
    if payload.make or payload.model or payload.year:
        vehicle = {"make": payload.make, "model": payload.model, "year": payload.year}
    result = answer_question(payload.question, PipelineConfig(top_k=payload.top_k), vehicle=vehicle)
    return AskResponse(
        answer=result["answer"],
        vehicle=result["vehicle"],
        notice=result["notice"],
        citations=[Citation(**{k: h.get(k) for k in Citation.model_fields}) for h in result["hits"]],
        cited_chunk_ids=result["cited_chunk_ids"],
        invalid_citations=result["invalid_citations"],
        latency_ms=result["latency_ms"],
        tokens=result["tokens"],
    )

