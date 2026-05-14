export default function ResultCard({ hit, rank }) {
  const date = hit.published ? new Date(hit.published).toLocaleDateString('en-US', {
    year: 'numeric',
    month: 'short',
    day: 'numeric',
  }) : ''
  const authorsShort = hit.authors.slice(0, 4).join(', ')
  const authorsRest = hit.authors.length > 4 ? `, +${hit.authors.length - 4}` : ''

  return (
    <article className="result">
      <div className="result-rank">{String(rank).padStart(2, '0')}</div>
      <div className="result-body">
        <h3 className="result-title">
          <a href={hit.url} target="_blank" rel="noopener noreferrer">
            {hit.title}
          </a>
        </h3>
        <div className="result-meta">
          <span className="authors">{authorsShort}{authorsRest}</span>
          <span className="sep">·</span>
          <span>{date}</span>
          <span className="sep">·</span>
          <span className="cats">{hit.categories.slice(0, 3).join(' · ')}</span>
        </div>
        <p className="result-abstract">{hit.abstract}</p>
        <div className="result-scores">
          <span>score {hit.score.toFixed(3)}</span>
          {hit.rerank_score != null && (
            <>
              <span className="sep">·</span>
              <span>rerank {hit.rerank_score.toFixed(3)}</span>
            </>
          )}
        </div>
      </div>
    </article>
  )
}
