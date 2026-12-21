import logging
import uuid
import inngest
import inngest.fast_api
from fastapi import FastAPI
from custom_types import AskResponse, Citation, QuestionRequest, RAGUpsertResult
from data_loader import embed_texts, load_and_chunk_pdf
from pipeline import PipelineConfig, answer_question
from vector_db import QdrantStorage
from dotenv import load_dotenv

load_dotenv()

inngest_client = inngest.Inngest(
    app_id="rag_app",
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
        source_id = d["source_id"]
        meta = d.get("meta", {})

        chunks = load_and_chunk_pdf(d["pdf_path"])
        vecs = embed_texts([c.text for c in chunks])
        if len(vecs) != len(chunks):
            raise RuntimeError(f"Embedding count mismatch: {len(chunks)} chunks, {len(vecs)} vectors")

        ids = [str(uuid.uuid5(uuid.NAMESPACE_URL, f"{source_id}:{i}"))
               for i in range(len(chunks))]
        payloads = [{
            **meta,
            "doc_id": source_id,
            "chunk_id": f"{source_id}:{i:05d}",
            "chunk_index": i,
            "page": c.page,
            "text": c.text,
        } for i, c in enumerate(chunks)]

        store = QdrantStorage()
        for s in range(0, len(ids), 256):
            store.upsert(ids[s:s+256], vecs[s:s+256], payloads[s:s+256])

        return RAGUpsertResult(ingested=len(chunks))

    ingested = await ctx.step.run("ingest-pdf", _ingest, output_type=RAGUpsertResult)
    return ingested.model_dump()

app = FastAPI()

inngest.fast_api.serve(app, inngest_client, [rag_ingest_pdf])


@app.get("/health")
def health():
    return {"message": "Healthy!"}

@app.post("/ask", response_model=AskResponse)
def ask(payload: QuestionRequest):
    result = answer_question(
        payload.question,
        PipelineConfig(top_k=payload.top_k),
        make=payload.make,
        model=payload.model,
    )
    
    return AskResponse(
        answer=result["answer"],
        citations=[Citation(**{k: h.get(k) for k in Citation.model_fields}) for h in result["hits"]],
        cited_chunk_ids=result["cited_chunk_ids"],
        invalid_citations=result["invalid_citations"],
        latency_ms=result["latency_ms"],
        tokens=result["tokens"],
    )
