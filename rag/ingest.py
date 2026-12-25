import uuid

from rag.data_loader import embed_hybrid, load_and_chunk_pdf
from rag.vector_db import QdrantStorage


def ingest_pdf(pdf_path: str, source_id: str, meta: dict | None = None) -> int:
    meta = meta or {}
    chunks = load_and_chunk_pdf(pdf_path)
    vecs, sparse = embed_hybrid([c.text for c in chunks])
    if len(vecs) != len(chunks):
        raise RuntimeError(f"Embedding count mismatch: {len(chunks)} chunks, {len(vecs)} vectors")

    ids = [str(uuid.uuid5(uuid.NAMESPACE_URL, f"{source_id}:{i}")) for i in range(len(chunks))]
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
        store.upsert(ids[s:s + 256], vecs[s:s + 256], payloads[s:s + 256], sparse[s:s + 256])
    return len(chunks)
