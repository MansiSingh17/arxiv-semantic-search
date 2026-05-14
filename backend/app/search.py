import pickle
from typing import List, Dict, Any

import numpy as np
from qdrant_client import QdrantClient
from rank_bm25 import BM25Okapi

from app.config import settings
from app.embeddings import Embedder
from app.ingest import tokenize


class SearchEngine:
    def __init__(self) -> None:
        self.embedder = Embedder(settings.embedding_model)
        self.client = QdrantClient(url=settings.qdrant_url)
        with open(settings.bm25_path, "rb") as f:
            data = pickle.load(f)
        self.bm25: BM25Okapi = data["bm25"]
        self.docs: List[Dict[str, Any]] = data["docs"]

    def vector_search(self, query: str, k: int = 50) -> List[Dict[str, Any]]:
        qv = self.embedder.embed_query(query)
        result = self.client.query_points(
            collection_name=settings.collection_name,
            query=qv.tolist(),
            limit=k,
            with_payload=True,
        )
        return [{"id": int(h.id), "score": float(h.score), "payload": h.payload} for h in result.points]

    def bm25_search(self, query: str, k: int = 50) -> List[Dict[str, Any]]:
        tokens = tokenize(query)
        if not tokens:
            return []
        scores = self.bm25.get_scores(tokens)
        top = np.argsort(scores)[::-1][:k]
        return [
            {"id": int(i), "score": float(scores[i]), "payload": self.docs[int(i)]}
            for i in top
            if scores[i] > 0
        ]

    def hybrid_search(self, query: str, k: int = 50) -> List[Dict[str, Any]]:
        v = self.vector_search(query, k=k)
        b = self.bm25_search(query, k=k)
        return rrf_merge([v, b], k=k)


def rrf_merge(result_lists: List[List[Dict[str, Any]]], k: int = 50, rrf_k: int = 60) -> List[Dict[str, Any]]:
    """Reciprocal Rank Fusion. Robust to mismatched score scales (vector vs BM25)."""
    fused: Dict[int, float] = {}
    payloads: Dict[int, Dict[str, Any]] = {}
    for results in result_lists:
        for rank, r in enumerate(results):
            doc_id = r["id"]
            fused[doc_id] = fused.get(doc_id, 0.0) + 1.0 / (rrf_k + rank + 1)
            payloads[doc_id] = r["payload"]
    sorted_ids = sorted(fused, key=lambda i: fused[i], reverse=True)[:k]
    return [{"id": i, "score": fused[i], "payload": payloads[i]} for i in sorted_ids]
