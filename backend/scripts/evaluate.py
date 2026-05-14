"""Evaluate retrieval modes on labeled queries.

Eval file (eval/queries.json) is a list of:
    {"query": "...", "judgments": {"<doc_id>": <graded_relevance>, ...}}

Doc IDs are integer indices set during ingest. Graded relevance is typically
0 (irrelevant), 1 (partial), 2 (highly relevant).

Examples:
    python -m scripts.evaluate --mode hybrid
    python -m scripts.evaluate --mode hybrid --rerank
    python -m scripts.evaluate --mode vector --k 20
"""
import argparse
import json
import math
import sys
from pathlib import Path
from typing import Dict, List

from app.search import SearchEngine
from app.reranker import Reranker


def dcg(rels: List[float]) -> float:
    return sum((2 ** r - 1) / math.log2(i + 2) for i, r in enumerate(rels))


def ndcg_at_k(predicted_ids: List[int], judgments: Dict[int, float], k: int) -> float:
    pred_rels = [judgments.get(pid, 0.0) for pid in predicted_ids[:k]]
    ideal = sorted(judgments.values(), reverse=True)[:k]
    idcg = dcg(ideal)
    return dcg(pred_rels) / idcg if idcg > 0 else 0.0


def mrr_at_k(predicted_ids: List[int], judgments: Dict[int, float], k: int) -> float:
    for i, pid in enumerate(predicted_ids[:k]):
        if judgments.get(pid, 0.0) > 0:
            return 1.0 / (i + 1)
    return 0.0


def main() -> int:
    p = argparse.ArgumentParser()
    p.add_argument("--queries", default="eval/queries.json")
    p.add_argument("--mode", default="hybrid", choices=["vector", "bm25", "hybrid"])
    p.add_argument("--rerank", action="store_true")
    p.add_argument("--k", type=int, default=10)
    args = p.parse_args()

    path = Path(args.queries)
    if not path.exists():
        print(f"No eval file at {path}. Create one with at least one labeled query.")
        return 1

    queries = json.loads(path.read_text())
    queries = [q for q in queries if q.get("judgments")]
    if not queries:
        print("Eval file has no queries with non-empty judgments. Label some IDs and try again.")
        return 1

    print(f"Loading engine...")
    engine = SearchEngine()
    reranker = Reranker() if args.rerank else None

    fetch_k = max(args.k * 5, 50) if args.rerank else max(args.k, 20)
    ndcgs: List[float] = []
    mrrs: List[float] = []
    print(f"Mode={args.mode} | Rerank={args.rerank} | k={args.k} | n_queries={len(queries)}")
    print("-" * 70)
    for q in queries:
        qtext = q["query"]
        judgments = {int(k): float(v) for k, v in q["judgments"].items()}
        if args.mode == "vector":
            hits = engine.vector_search(qtext, k=fetch_k)
        elif args.mode == "bm25":
            hits = engine.bm25_search(qtext, k=fetch_k)
        else:
            hits = engine.hybrid_search(qtext, k=fetch_k)
        if reranker:
            hits = reranker.rerank(qtext, hits, top_k=args.k)
        pred_ids = [h["id"] for h in hits[:args.k]]
        n = ndcg_at_k(pred_ids, judgments, args.k)
        m = mrr_at_k(pred_ids, judgments, args.k)
        ndcgs.append(n)
        mrrs.append(m)
        print(f"  ndcg={n:.3f}  mrr={m:.3f}  {qtext[:60]}")

    print("-" * 70)
    print(f"NDCG@{args.k}: {sum(ndcgs) / len(ndcgs):.4f}")
    print(f"MRR@{args.k}:  {sum(mrrs) / len(mrrs):.4f}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
