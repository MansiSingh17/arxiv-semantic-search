from typing import List
import numpy as np
from sentence_transformers import SentenceTransformer


# BGE retrieval models require a query-side instruction to hit advertised numbers.
# Add new model families here as you swap in different encoders.
QUERY_PREFIXES = {
    "BAAI/bge-small-en-v1.5": "Represent this sentence for searching relevant passages: ",
    "BAAI/bge-base-en-v1.5": "Represent this sentence for searching relevant passages: ",
    "BAAI/bge-large-en-v1.5": "Represent this sentence for searching relevant passages: ",
}


class Embedder:
    def __init__(self, model_name: str = "BAAI/bge-small-en-v1.5"):
        self.model_name = model_name
        self.model = SentenceTransformer(model_name)
        self.dim = self.model.get_sentence_embedding_dimension()
        self.query_prefix = QUERY_PREFIXES.get(model_name, "")

    def embed_documents(self, texts: List[str], batch_size: int = 32) -> np.ndarray:
        return self.model.encode(
            texts,
            normalize_embeddings=True,
            show_progress_bar=True,
            batch_size=batch_size,
            convert_to_numpy=True,
        )

    def embed_query(self, query: str) -> np.ndarray:
        text = f"{self.query_prefix}{query}" if self.query_prefix else query
        vec = self.model.encode(
            [text],
            normalize_embeddings=True,
            show_progress_bar=False,
            convert_to_numpy=True,
        )
        return vec[0]
