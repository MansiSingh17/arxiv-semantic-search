from typing import List, Dict, Any
from sentence_transformers import CrossEncoder


class Reranker:
    def __init__(self, model_name: str = "cross-encoder/ms-marco-MiniLM-L-6-v2"):
        self.model = CrossEncoder(model_name)

    def rerank(self, query: str, hits: List[Dict[str, Any]], top_k: int = 10) -> List[Dict[str, Any]]:
        if not hits:
            return hits
        pairs = [
            [query, f"{h['payload'].get('title', '')}. {h['payload'].get('abstract', '')}"]
            for h in hits
        ]
        scores = self.model.predict(pairs, show_progress_bar=False)
        for h, s in zip(hits, scores):
            h["rerank_score"] = float(s)
        return sorted(hits, key=lambda x: x["rerank_score"], reverse=True)[:top_k]
