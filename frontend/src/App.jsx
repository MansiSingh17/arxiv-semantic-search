import { useState, useEffect } from 'react'
import SearchBar from './components/SearchBar.jsx'
import ResultCard from './components/ResultCard.jsx'

const EXAMPLES = [
  'efficient attention for long sequences',
  'mechanistic interpretability of transformer circuits',
  'retrieval augmented generation evaluation benchmarks',
  'low-rank adaptation for instruction tuning',
]

export default function App() {
  const [results, setResults] = useState([])
  const [query, setQuery] = useState('')
  const [loading, setLoading] = useState(false)
  const [error, setError] = useState(null)
  const [timing, setTiming] = useState(null)
  const [mode, setMode] = useState('hybrid')
  const [rerank, setRerank] = useState(false)
  const [rewrite, setRewrite] = useState(false)
  const [rewrites, setRewrites] = useState([])
  const [docCount, setDocCount] = useState(null)

  useEffect(() => {
    fetch('/api/health')
      .then((r) => r.json())
      .then((d) => setDocCount(d.docs))
      .catch(() => {})
  }, [])

  async function runSearch(q) {
    if (!q.trim()) return
    setLoading(true)
    setError(null)
    setQuery(q)
    try {
      const r = await fetch('/api/search', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ query: q, k: 20, mode, rerank, rewrite }),
      })
      if (!r.ok) {
        const detail = await r.text()
        throw new Error(`${r.status}: ${detail}`)
      }
      const data = await r.json()
      setResults(data.hits)
      setTiming(data.timing_ms)
      setRewrites(data.rewrites || [])
    } catch (e) {
      setError(e.message)
      setResults([])
    } finally {
      setLoading(false)
    }
  }

  return (
    <div className="page">
      <div className="paper">
        <header className="masthead">
          <div className="masthead-row">
            <span className="masthead-label">Vol. 1 · No. 1</span>
            <span className="masthead-label">Established 2026</span>
          </div>
          <h1 className="title">
            <span className="title-arxiv">arXiv</span>
            <span className="title-sep"> / </span>
            <span className="title-search">Semantic Search</span>
          </h1>
          <p className="dek">
            A reading-room for machine learning research. Type a question, an idea, or
            a fragment of jargon. The index responds in kind.
          </p>
          <div className="masthead-row meta-row">
            <span className="masthead-label">
              Corpus: {docCount != null ? `${docCount.toLocaleString()} papers` : 'connecting…'}
            </span>
            <span className="masthead-label">cs.LG · cs.CL · cs.AI</span>
          </div>
        </header>

        <SearchBar onSearch={runSearch} loading={loading} />

        <div className="controls">
          <label className="control">
            <span className="control-label">Retrieval</span>
            <select value={mode} onChange={(e) => setMode(e.target.value)}>
              <option value="hybrid">Hybrid · vector + BM25</option>
              <option value="vector">Vector only</option>
              <option value="bm25">BM25 only</option>
            </select>
          </label>
          <label className="control toggle">
            <input
              type="checkbox"
              checked={rerank}
              onChange={(e) => setRerank(e.target.checked)}
            />
            <span>Cross-encoder rerank</span>
          </label>
          <label className="control toggle">
            <input
              type="checkbox"
              checked={rewrite}
              onChange={(e) => setRewrite(e.target.checked)}
            />
            <span>LLM query rewrite</span>
          </label>
        </div>

        {!query && !loading && (
          <div className="examples">
            <span className="examples-label">Try</span>
            {EXAMPLES.map((ex) => (
              <button
                key={ex}
                type="button"
                className="example-chip"
                onClick={() => runSearch(ex)}
              >
                {ex}
              </button>
            ))}
          </div>
        )}

        {error && <div className="error">Error · {error}</div>}

        {timing && (
          <div className="timing">
            {Object.entries(timing).map(([k, v]) => (
              <span key={k}>
                <span className="timing-key">{k.replace('_ms', '')}</span>
                <span className="timing-val">{v.toFixed(1)}ms</span>
              </span>
            ))}
          </div>
        )}

        {rewrites.length > 1 && (
          <div className="rewrites">
            <span className="rewrites-label">Searched as</span>
            <div className="rewrites-list">
              {rewrites.map((r, i) => (
                <span key={i} className="chip">{r}</span>
              ))}
            </div>
          </div>
        )}

        <div className="results">
          {results.map((hit, idx) => (
            <ResultCard key={hit.id} hit={hit} rank={idx + 1} />
          ))}
          {!loading && results.length === 0 && query && !error && (
            <p className="empty">Nothing matched.</p>
          )}
        </div>

        <footer className="colophon">
          <span>FastAPI · Qdrant · BGE-small · MS-MARCO MiniLM</span>
        </footer>
      </div>
    </div>
  )
}
