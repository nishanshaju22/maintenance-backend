import pymupdf
from llama_index.readers.file import PDFReader
from llama_index.core.node_parser import SentenceSplitter
from FlagEmbedding import BGEM3FlagModel
from custom_types import Chunk

model = BGEM3FlagModel(
    "BAAI/bge-m3",
    use_fp16=False
)

splitter = SentenceSplitter(chunk_size=1000, chunk_overlap=200)

def _read_pages(path: str) -> list[tuple[str, str]]:
    """Return (page_label, text) per page."""
    try:
        docs = PDFReader().load_data(file=path)
        return [
            (d.metadata.get("page_label") or str(i), d.text)
            for i, d in enumerate(docs, start=1)
        ]
    except Exception:
        with pymupdf.open(path) as pdf:
            return [
                (p.get_label() or str(i), p.get_text())
                for i, p in enumerate(pdf, start=1)
            ]


def load_and_chunk_pdf(path: str) -> list[Chunk]:
    chunks = []
    for page, text in _read_pages(path):
        if not text or not text.strip():
            continue
        for t in splitter.split_text(text):
            chunks.append(Chunk(text=t, page=page))
    return chunks


def embed_texts(texts: list[str]) -> list[list[float]]:
    if not texts:
        return []

    batch_size = 8
    all_embeddings = []

    for i in range(0, len(texts), batch_size):
        batch = texts[i:i + batch_size]

        response = model.encode(
            batch,
            batch_size=batch_size,
            max_length=8192
        )

        embeddings = response["dense_vecs"]

        all_embeddings.extend(embeddings.tolist())

    return all_embeddings
