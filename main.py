import logging
import uuid
import inngest
import inngest.fast_api
import ollama
from dotenv import load_dotenv
from fastapi import FastAPI
from data_loader import load_and_chunk_pdf, embed_texts
from vector_db import QdrantStorage
from custom_types import (
    RAGChunkAndSRC,
    RAGSearchResult,
    RAGUpsertResult
)

load_dotenv()

LLM_MODEL = "qwen3:8b"

inngest_client = inngest.Inngest(
    app_id="rag_app",
    logger=logging.getLogger("uvicorn"),
    is_production=False,
    serializer=inngest.PydanticSerializer(),
)

@inngest_client.create_function(
    fn_id="RAG Ingest PDF",
    trigger=inngest.TriggerEvent(event="rag/ingest_pdf"),
    # one manual at a time: BGE-M3 is heavy on RAM/CPU
    concurrency=[inngest.Concurrency(limit=1)],
)
async def rag_ingest_pdf(ctx: inngest.Context):
    # A single step on purpose: Inngest caps a step's output size (~4 MB), and
    # a 600-page manual's chunk list returned from a "load" step can exceed it.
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
        for s in range(0, len(ids), 256):  # batch so one request stays small
            store.upsert(ids[s:s+256], vecs[s:s+256], payloads[s:s+256])

        return RAGUpsertResult(ingested=len(chunks))

    ingested = await ctx.step.run("ingest-pdf", _ingest, output_type=RAGUpsertResult)
    return ingested.model_dump()

@inngest_client.create_function(
    fn_id="RAG:Query PDF",
    trigger=inngest.TriggerEvent(event="rag/query_pdf_ai")
)
async def rag_query_pdf_ai(ctx: inngest.Context):

    def _search(question: str, top_k: int = 5):

        # Embed the question using BGE-M3
        query_vec = embed_texts([question])[0]

        # Retrieve relevant chunks from Qdrant
        store = QdrantStorage()
        hits = store.search(query_vec, top_k)

        return RAGSearchResult(hits=hits)

    question = ctx.event.data["question"]
    top_k = int(ctx.event.data.get("top_k", 5))

    found = await ctx.step.run(
        "embed-and-search",
        lambda: _search(question=question, top_k=top_k),
        output_type=RAGSearchResult
    )

    # Build context from retrieved chunks
    def _label(h: dict) -> str:
        return f"{h['chunk_id']} | {h.get('year', '')} {h.get('make', '')} {h.get('model', '')} | p.{h['page']}"

    context_block = "\n\n".join(
        f"[{_label(h)}]\n{h['text']}"
        for h in found.hits
    )

    system_prompt = """
You are a document question-answering assistant.

Answer questions using ONLY the provided context.

Rules:
- Do not invent or assume information.
- If the answer is not available in the context, say you don't have enough information.
- Use multiple document chunks when relevant.
- Keep answers clear and concise.
- Do not use outside knowledge.
- Each context block starts with a label in square brackets (chunk id, vehicle, page).
- After each claim, cite the chunk id(s) it came from, e.g. [mb-amg-gt-2020-om:00012].
- The context may cover different models or years; only use a chunk if it matches the vehicle asked about.
"""

    user_content = f"""
Context:

{context_block}

Question:

{question}

Provide your answer based only on the context above.
"""

    # --------------------------------------------------
    # QWEN3 GENERATION THROUGH OLLAMA
    # --------------------------------------------------

    def _generate_answer():

        response = ollama.chat(
            model=LLM_MODEL,
            messages=[
                {
                    "role": "system",
                    "content": system_prompt
                },
                {
                    "role": "user",
                    "content": user_content + "\n/no_think"
                }
            ],
            options={
                "temperature": 0.2,
                "num_ctx": 4096,
                "num_predict": 1024
            }
        )

        return response["message"]["content"].strip()

    answer = await ctx.step.run(
        "llm-answer",
        _generate_answer
    )

    return {
        "answer": answer,
        "citations": [
            {k: h.get(k) for k in ("chunk_id", "doc_id", "make", "model", "year", "page", "score")}
            for h in found.hits
        ],
        "num_contexts": len(found.hits)
    }

app = FastAPI()

inngest.fast_api.serve(app, inngest_client, [rag_ingest_pdf, rag_query_pdf_ai])
