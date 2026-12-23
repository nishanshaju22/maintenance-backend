import os
import pymupdf
from llama_index.core.node_parser import SentenceSplitter
from FlagEmbedding import BGEM3FlagModel
from custom_types import Chunk

model = BGEM3FlagModel(
    "BAAI/bge-m3",
    use_fp16=False
)

CHUNK_SIZE = 1000
CHUNK_OVERLAP = CHUNK_SIZE // 5
splitter = SentenceSplitter(chunk_size=CHUNK_SIZE, chunk_overlap=CHUNK_OVERLAP)

def _read_pages(path: str) -> list[tuple[str, str]]:
    with pymupdf.open(path) as pdf:
        return [(str(i), p.get_text()) for i, p in enumerate(pdf, start=1)]


def load_and_chunk_pdf(path: str) -> list[Chunk]:
    chunks = []
    for page, text in _read_pages(path):
        if not text or not text.strip():
            continue
        for t in splitter.split_text(text):
            chunks.append(Chunk(text=t, page=page))
    return chunks


def embed_hybrid(texts: list[str]) -> tuple[list[list[float]], list[tuple[list[int], list[float]]]]:
    """BGE-M3 dense vectors plus sparse (lexical) weights from the same forward pass.
    Sparse is returned as (token_ids, weights) pairs ready for a Qdrant sparse vector."""
    if not texts:
        return [], []

    batch_size = 8
    dense: list[list[float]] = []
    sparse: list[tuple[list[int], list[float]]] = []

    for i in range(0, len(texts), batch_size):
        batch = texts[i:i + batch_size]
        out = model.encode(batch, batch_size=batch_size, max_length=8192,
                           return_dense=True, return_sparse=True, return_colbert_vecs=False)
        dense.extend(out["dense_vecs"].tolist())
        for w in out["lexical_weights"]:
            sparse.append(([int(t) for t in w], [float(v) for v in w.values()]))
    return dense, sparse


def embed_texts(texts: list[str]) -> list[list[float]]:
    return embed_hybrid(texts)[0]
