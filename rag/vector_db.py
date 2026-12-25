import os

from qdrant_client import QdrantClient
from qdrant_client.models import (
    VectorParams,
    SparseVectorParams,
    SparseVector,
    Distance,
    PointStruct,
    PayloadSchemaType,
    Filter,
    FieldCondition,
    HasIdCondition,
    MatchValue,
)

DEFAULT_COLLECTION = os.getenv("RAG_COLLECTION", "docs_hybrid")


class QdrantStorage:
    """Qdrant collection of manual chunks.

    A hybrid collection has two named vectors per chunk: "dense" (BGE-M3 cosine) and
    "sparse" (BGE-M3 lexical weights, good for exact terms like "spark plug gap").
    A legacy collection (single unnamed dense vector) still works for A/B comparison.
    """

    def __init__(self, url="http://localhost:6333", collection=None, dim=1024):
        self.client = QdrantClient(url, timeout=60)
        self.collection = collection or DEFAULT_COLLECTION

        if not self.client.collection_exists(self.collection):
            self.client.create_collection(
                collection_name=self.collection,
                vectors_config={"dense": VectorParams(size=dim, distance=Distance.COSINE)},
                sparse_vectors_config={"sparse": SparseVectorParams()},
            )
            for f in ("make", "model", "generation", "doc_type", "doc_id"):
                self.client.create_payload_index(self.collection, f, PayloadSchemaType.KEYWORD)
            self.client.create_payload_index(self.collection, "year", PayloadSchemaType.INTEGER)

        params = self.client.get_collection(self.collection).config.params
        self.hybrid = bool(params.sparse_vectors)

    def upsert(self, ids, vectors, payloads, sparse=None):
        points = []
        for i in range(len(ids)):
            if self.hybrid:
                if sparse is None:
                    raise ValueError("hybrid collection needs sparse vectors")
                idx, val = sparse[i]
                vec = {"dense": vectors[i], "sparse": SparseVector(indices=idx, values=val)}
            else:
                vec = vectors[i]
            points.append(PointStruct(id=ids[i], vector=vec, payload=payloads[i]))
        self.client.upsert(collection_name=self.collection, points=points)

    @staticmethod
    def _filter(make, model):
        must = [FieldCondition(key=k, match=MatchValue(value=v))
                for k, v in (("make", make), ("model", model)) if v]
        return Filter(must=must) if must else None

    def search(self, query_vector, top_k=5, make=None, model=None,
               sparse_query=None, sparse_weight=0.0):
        """Dense search; with a sparse query on a hybrid collection, blend in keyword scores.

        score = dense_cosine + sparse_weight * (sparse_score / best_sparse_score_in_pool)
        """
        flt = self._filter(make, model)
        if not (self.hybrid and sparse_query is not None and sparse_weight > 0):
            kwargs = {"using": "dense"} if self.hybrid else {}
            res = self.client.query_points(self.collection, query=query_vector, limit=top_k,
                                           query_filter=flt, with_payload=True, **kwargs).points
            return [{"score": r.score, **r.payload} for r in res]

        sq = SparseVector(indices=sparse_query[0], values=sparse_query[1])
        dense_top = self.client.query_points(self.collection, query=query_vector, using="dense",
                                             limit=top_k, query_filter=flt, with_payload=True).points
        sparse_top = self.client.query_points(self.collection, query=sq, using="sparse",
                                              limit=top_k, query_filter=flt, with_payload=True).points
        payloads = {r.id: r.payload for r in (*dense_top, *sparse_top)}
        ids = list(payloads)

        # Exact scores from both vectors for every candidate in the union.
        id_filter = Filter(must=[HasIdCondition(has_id=ids)])
        d = {r.id: r.score for r in self.client.query_points(
            self.collection, query=query_vector, using="dense", limit=len(ids),
            query_filter=id_filter).points}
        s = {r.id: r.score for r in self.client.query_points(
            self.collection, query=sq, using="sparse", limit=len(ids),
            query_filter=id_filter).points}
        best = max(s.values(), default=0.0) or 1.0

        out = [{"score": d.get(i, 0.0) + sparse_weight * s.get(i, 0.0) / best,
                "dense_score": d.get(i, 0.0), "sparse_score": s.get(i, 0.0), **payloads[i]}
               for i in ids]
        out.sort(key=lambda h: -h["score"])
        return out[:top_k]
