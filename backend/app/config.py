from typing import List
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_prefix="APP_",
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    qdrant_url: str = "http://localhost:6333"
    collection_name: str = "arxiv_papers"
    embedding_model: str = "BAAI/bge-small-en-v1.5"
    reranker_model: str = "cross-encoder/ms-marco-MiniLM-L-6-v2"
    bm25_path: str = "./data/bm25.pkl"
    arxiv_categories: List[str] = ["cs.LG", "cs.CL", "cs.AI"]
    arxiv_max_results: int = 2000


settings = Settings()
