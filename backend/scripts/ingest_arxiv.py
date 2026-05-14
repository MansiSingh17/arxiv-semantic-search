"""Fetch arXiv papers and build vector + BM25 indices.

Run from the backend directory:
    python -m scripts.ingest_arxiv --categories cs.LG cs.CL --max-results 2000
"""
import argparse
import sys

from app.config import settings
from app.embeddings import Embedder
from app.ingest import fetch_arxiv, build_index


def main() -> int:
    p = argparse.ArgumentParser()
    p.add_argument(
        "--categories",
        nargs="+",
        default=settings.arxiv_categories,
        help="arXiv categories to pull, e.g. cs.LG cs.CL cs.AI",
    )
    p.add_argument(
        "--max-results",
        type=int,
        default=settings.arxiv_max_results,
        help="Total papers to fetch (sorted by submission date, newest first)",
    )
    args = p.parse_args()

    print(f"[1/3] Fetching up to {args.max_results} papers from {args.categories}")
    docs = fetch_arxiv(args.categories, args.max_results)
    if not docs:
        print("No papers returned. Check your categories or try a smaller limit.")
        return 1
    print(f"      Got {len(docs)} papers")

    print(f"[2/3] Loading embedding model {settings.embedding_model}")
    embedder = Embedder(settings.embedding_model)

    print(f"[3/3] Embedding and writing to Qdrant ({settings.qdrant_url})")
    build_index(docs, embedder)
    print(f"Done. BM25 sidecar at {settings.bm25_path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
