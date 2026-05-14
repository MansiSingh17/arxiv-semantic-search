import pickle
import re
from pathlib import Path
from typing import List, Dict, Any

import arxiv
from qdrant_client import QdrantClient
from qdrant_client.models import Distance, VectorParams, PointStruct
from rank_bm25 import BM25Okapi

from app.config import settings
from app.embeddings import Embedder


_TOKEN_RE = re.compile(r"\b[a-z][a-z0-9]+\b")


def tokenize(text: str) -> List[str]:
    return _TOKEN_RE.findall(text.lower())


def fetch_arxiv(categories: List[str], max_results: int = 1000) -> List[Dict[str, Any]]:
    """Pull recent papers from the given arXiv categories.

    Note: the arXiv API is paginated and rate-limited. The `arxiv` client handles
    both, but be patient at higher max_results values.
    """
    search = arxiv.Search(
        query=" OR ".join(f"cat:{c}" for c in categories),
        max_results=max_results,
        sort_by=arxiv.SortCriterion.SubmittedDate,
    )
    client = arxiv.Client(page_size=100, delay_seconds=3.0, num_retries=5)

    docs: List[Dict[str, Any]] = []
    for r in client.results(search):
        docs.append({
            "arxiv_id": r.entry_id.split("/")[-1],
            "title": r.title.replace("\n", " ").strip(),
            "abstract": r.summary.replace("\n", " ").strip(),
            "authors": [a.name for a in r.authors],
            "categories": list(r.categories),
            "published": r.published.isoformat(),
            "url": r.entry_id,
            "pdf_url": r.pdf_url,
        })
    return docs


def build_index(docs: List[Dict[str, Any]], embedder: Embedder) -> None:
    """Embed docs, push to Qdrant, and write a BM25 sidecar pickle."""
    client = QdrantClient(url=settings.qdrant_url)
    coll = settings.collection_name

    if client.collection_exists(coll):
        client.delete_collection(coll)
    client.create_collection(
        collection_name=coll,
        vectors_config=VectorParams(size=embedder.dim, distance=Distance.COSINE),
    )

    texts = [f"{d['title']}. {d['abstract']}" for d in docs]
    vectors = embedder.embed_documents(texts)

    points = [
        PointStruct(
            id=i,
            vector=vec.tolist(),
            payload={**doc, "text": texts[i]},
        )
        for i, (doc, vec) in enumerate(zip(docs, vectors))
    ]

    # Batched upsert to avoid huge single requests
    batch = 256
    for start in range(0, len(points), batch):
        client.upsert(collection_name=coll, points=points[start:start + batch], wait=True)

    # Build BM25 over the same texts and persist alongside the doc list
    tokenized = [tokenize(t) for t in texts]
    bm25 = BM25Okapi(tokenized)
    out = Path(settings.bm25_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    with open(out, "wb") as f:
        pickle.dump({"bm25": bm25, "docs": docs}, f)
