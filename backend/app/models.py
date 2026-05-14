from typing import List, Optional, Dict
from pydantic import BaseModel, Field


class SearchRequest(BaseModel):
    query: str = Field(..., min_length=1, max_length=500)
    k: int = Field(10, ge=1, le=50)
    mode: str = Field("hybrid", pattern="^(vector|bm25|hybrid)$")
    rerank: bool = False
    rewrite: bool = False


class SearchHit(BaseModel):
    id: int
    score: float
    rerank_score: Optional[float] = None
    title: str
    abstract: str
    authors: List[str]
    categories: List[str]
    published: str
    url: str


class SearchResponse(BaseModel):
    query: str
    rewrites: List[str] = []
    hits: List[SearchHit]
    timing_ms: Dict[str, float]
