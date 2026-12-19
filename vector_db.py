from qdrant_client import QdrantClient
from qdrant_client.models import (
    VectorParams, 
    Distance, 
    PointStruct, 
    PayloadSchemaType, 
    Filter, 
    FieldCondition, 
    MatchValue
)

class QdrantStorage:
    def __init__(self, url="http://localhost:6333", collection="docs", dim=1024):
        self.client = QdrantClient(url, timeout=30)
        self.collection = collection

        if not self.client.collection_exists(self.collection):
            self.client.create_collection(
                collection_name=self.collection,
                vectors_config=VectorParams(
                    size=dim,
                    distance=Distance.COSINE
                ),
            )
            
            for f in ("make", "model", "generation", "doc_type", "doc_id"):
                self.client.create_payload_index(self.collection, f, PayloadSchemaType.KEYWORD)
            self.client.create_payload_index(self.collection, "year", PayloadSchemaType.INTEGER)

    def upsert(self, ids, vectors, payloads):
        points = [
            PointStruct(
                id=ids[i],
                vector=vectors[i],
                payload=payloads[i]
            )
            for i in range(len(ids))
        ]

        self.client.upsert(
            collection_name=self.collection,
            points=points
        )

    def search(self, query_vector, top_k=5, make=None, model=None):
        must = [FieldCondition(key=k, match=MatchValue(value=v))
                for k, v in (("make", make), ("model", model)) if v]
        results = self.client.query_points(
            self.collection, query=query_vector, limit=top_k,
            query_filter=Filter(must=must) if must else None,
            with_payload=True).points
        return [{"score": r.score, **r.payload} for r in results]
