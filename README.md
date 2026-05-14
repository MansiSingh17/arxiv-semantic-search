# arXiv Semantic Search

Search arXiv papers by meaning, not just keywords. Embeddings plus BM25 with Reciprocal Rank Fusion, optional cross-encoder reranking and LLM query rewriting, served by FastAPI behind a React UI.

## Results

Evaluated on 5 hand-labeled queries (33 graded judgments) over 2,000 recent papers from cs.LG, cs.CL, and cs.AI.

| Mode | NDCG@10 | MRR@10 |
|---|---|---|
| BM25 | 0.652 | 0.767 |
| Vector (BGE-small) | 0.753 | 0.900 |
| **Hybrid (RRF)** | **0.873** | **1.000** |
| Hybrid + Cross-Encoder Rerank | 0.742 | 1.000 |

**Hybrid retrieval via Reciprocal Rank Fusion beat BM25 by +22 NDCG points and dense-only by +12.** The cross-encoder reranker (`ms-marco-MiniLM-L-6-v2`) underperformed hybrid alone on this set. Most likely causes: domain mismatch (trained on MS-MARCO web passages, applied to academic abstracts) and a small judgment pool that doesn't credit the reranker for surfacing relevant papers I didn't label. A domain-trained reranker is the obvious next step.

## Stack

| Layer | Tech |
|---|---|
| Embeddings | `sentence-transformers` with `BAAI/bge-small-en-v1.5` |
| Vector DB | Qdrant (via docker-compose) |
| Keyword | `rank_bm25` sidecar (pickled, no extra service) |
| Fusion | Reciprocal Rank Fusion across vector + BM25 |
| Rerank | `cross-encoder/ms-marco-MiniLM-L-6-v2` (optional) |
| Query rewriting | OpenAI `gpt-4o-mini` (optional, no-ops without key) |
| API | FastAPI |
| UI | React + Vite |
| Eval | NDCG@k, MRR@k on labeled queries |

## How retrieval works

```
   query
     │
     ▼
 [rewrite?] ───── OpenAI, optional, returns paraphrases ──┐
     │                                                    │
     ▼                                                    │
 ┌───────────────┬───────────────┐  ◀── for each variant ─┘
 │ vector search │ BM25 search   │
 │ (Qdrant)      │ (rank-bm25)   │
 └───────┬───────┴───────┬───────┘
         │               │
         └───────┬───────┘
                 ▼
       Reciprocal Rank Fusion
                 │
                 ▼
        [cross-encoder rerank?]
                 │
                 ▼
              top-k
```

Vector search captures meaning ("efficient attention" matches "linear-time transformers"). BM25 keeps exact-keyword recall sane for rare jargon and named entities. RRF combines them without needing to tune score scaling, which is why it generalizes better than weighted score blending.

## Quick start

You need: Docker, Python 3.10+, Node 18+.

**1. Start Qdrant**
```bash
docker compose up -d
```

**2. Set up the backend**
```bash
cd backend
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
cp .env.example .env  # only edit if you want LLM query rewriting
```

**3. Ingest papers** (about 5 min for 2000 papers on CPU)
```bash
python -m scripts.ingest_arxiv --categories cs.LG cs.CL cs.AI --max-results 2000
```

**4. Run the API**
```bash
uvicorn app.main:app --reload --port 8000
```

**5. Run the frontend** (new terminal)
```bash
cd frontend
npm install
npm run dev
```

Open http://localhost:5173.

## Evaluation

Label some queries in `backend/eval/queries.json`:
```json
[
  {
    "query": "efficient attention for long sequences",
    "judgments": {"42": 2, "108": 2, "311": 1, "501": 1}
  }
]
```
Keys are doc IDs (integer indices set during ingest), values are graded relevance (0/1/2).

To peek at top results for picking IDs without the UI:
```bash
curl -s -X POST http://localhost:8000/search \
  -H "Content-Type: application/json" \
  -d '{"query": "your query here", "k": 10, "mode": "hybrid"}' \
  | python -c "import json,sys; d=json.load(sys.stdin); [print(f'{h[\"id\"]:>4}  {h[\"title\"][:90]}') for h in d['hits']]"
```

Then sweep configs:
```bash
python -m scripts.evaluate --mode bm25
python -m scripts.evaluate --mode vector
python -m scripts.evaluate --mode hybrid
python -m scripts.evaluate --mode hybrid --rerank
```

## Swapping the corpus

The pipeline is corpus-agnostic. Replace `fetch_arxiv` in `backend/app/ingest.py` with any function returning a list of dicts with at least `id`, `title`, and `abstract`. The rest of the system (embedding, indexing, search, eval, UI) doesn't change.

Drop-in ideas: GitHub issues via PyGithub, recipes from a CSV, legal opinions from CourtListener bulk data, internal docs walked from a directory.

## Layout

```
.
├── README.md
├── docker-compose.yml
├── backend/
│   ├── requirements.txt
│   ├── .env.example
│   ├── app/
│   │   ├── config.py        # pydantic settings
│   │   ├── models.py        # request/response schemas
│   │   ├── embeddings.py    # sentence-transformers wrapper
│   │   ├── ingest.py        # arXiv fetch + Qdrant + BM25 build
│   │   ├── search.py        # vector / BM25 / hybrid (RRF)
│   │   ├── reranker.py      # cross-encoder
│   │   ├── llm.py           # OpenAI query rewriting
│   │   └── main.py          # FastAPI app
│   ├── scripts/
│   │   ├── ingest_arxiv.py
│   │   └── evaluate.py
│   └── eval/
│       └── queries.json
└── frontend/
    └── src/
        ├── App.jsx
        ├── styles.css
        └── components/
            ├── SearchBar.jsx
            └── ResultCard.jsx
```

## What I'd add next

- Domain-trained cross-encoder (fine-tune MiniLM on arXiv title/abstract pairs) to fix the rerank regression
- Facet filters in the UI (author, category, date range)
- Per-section embeddings for longer papers, not just title + abstract
- Async ingest worker for ongoing arXiv updates
- Click-feedback logging to train a learning-to-rank head over time
- ColBERT late-interaction as an alternative reranker
