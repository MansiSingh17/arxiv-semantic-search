import time
from contextlib import asynccontextmanager
from typing import Optional

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware

from app.models import SearchRequest, SearchResponse, SearchHit
from app.search import SearchEngine, rrf_merge
from app.reranker import Reranker
from app.llm import rewrite_query


state: dict = {}


@asynccontextmanager
async def lifespan(app: FastAPI):
    state["engine"] = SearchEngine()
    state["reranker"] = Reranker()
    yield
    state.clear()


app = FastAPI(title="arXiv Semantic Search API", lifespan=lifespan)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://localhost:5173", "http://127.0.0.1:5173"],
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.get("/health")
def health():
    engine: Optional[SearchEngine] = state.get("engine")
    return {"status": "ok", "docs": len(engine.docs) if engine else 0}


@app.post("/search", response_model=SearchResponse)
def search(req: SearchRequest):
    engine: Optional[SearchEngine] = state.get("engine")
    reranker: Optional[Reranker] = state.get("reranker")
    if engine is None:
        raise HTTPException(status_code=503, detail="Engine not ready")

    timings: dict = {}

    t0 = time.perf_counter()
    rewrites: list[str] = []
    queries = [req.query]
    if req.rewrite:
        rewrites = rewrite_query(req.query)
        queries = rewrites or [req.query]
    timings["rewrite_ms"] = (time.perf_counter() - t0) * 1000

    t1 = time.perf_counter()
    fetch_k = max(req.k * 5, 50) if req.rerank else max(req.k, 20)
    all_hits = []
    for q in queries:
        if req.mode == "vector":
            all_hits.append(engine.vector_search(q, k=fetch_k))
        elif req.mode == "bm25":
            all_hits.append(engine.bm25_search(q, k=fetch_k))
        else:
            all_hits.append(engine.hybrid_search(q, k=fetch_k))
    hits = rrf_merge(all_hits, k=fetch_k) if len(all_hits) > 1 else all_hits[0]
    timings["retrieve_ms"] = (time.perf_counter() - t1) * 1000

    if req.rerank and reranker is not None:
        t2 = time.perf_counter()
        hits = reranker.rerank(req.query, hits, top_k=req.k)
        timings["rerank_ms"] = (time.perf_counter() - t2) * 1000
    else:
        hits = hits[:req.k]

    return SearchResponse(
        query=req.query,
        rewrites=rewrites,
        hits=[
            SearchHit(
                id=h["id"],
                score=h.get("score", 0.0),
                rerank_score=h.get("rerank_score"),
                title=h["payload"]["title"],
                abstract=h["payload"]["abstract"],
                authors=h["payload"].get("authors", []),
                categories=h["payload"].get("categories", []),
                published=h["payload"].get("published", ""),
                url=h["payload"].get("url", ""),
            )
            for h in hits
        ],
        timing_ms=timings,
    )
