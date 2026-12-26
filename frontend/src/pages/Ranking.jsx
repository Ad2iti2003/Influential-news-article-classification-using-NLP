import React, { useEffect, useState } from 'react';
import { Download, ExternalLink, Search } from 'lucide-react';
import { api, getCategoryEmoji, getInfluenceColor, getInfluenceEmoji } from '../api.js';

const MEDALS = { 1: '🥇', 2: '🥈', 3: '🥉' };

export default function Ranking() {
  const [categories, setCategories] = useState([]);
  const [selectedCat, setSelectedCat] = useState('All Categories');
  const [selectedInf, setSelectedInf] = useState('All');
  const [topN, setTopN] = useState(10);
  const [search, setSearch] = useState('');
  const [articles, setArticles] = useState([]);
  const [total, setTotal] = useState(0);
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState('');

  useEffect(() => {
    api
      .categories()
      .then((res) => setCategories(res.categories || []))
      .catch(() => {});
  }, []);

  useEffect(() => {
    let active = true;
    const timer = setTimeout(() => {
      setLoading(true);
      setError('');
      api
        .articles({
          category: selectedCat,
          influence: selectedInf,
          search,
          limit: topN,
        })
        .then((res) => {
          if (!active) return;
          setArticles(res.articles || []);
          setTotal(res.total || 0);
        })
        .catch((err) => {
          if (active) setError(err.message || 'Could not load articles.');
        })
        .finally(() => {
          if (active) setLoading(false);
        });
    }, 150);

    return () => {
      active = false;
      clearTimeout(timer);
    };
  }, [selectedCat, selectedInf, topN, search]);

  const exportHref = api.exportUrl({
    category: selectedCat,
    influence: selectedInf,
    search,
    limit: topN,
  });

  return (
    <div>
      <div className="page-header">
        <div className="page-kicker">Ranked Feed</div>
        <h1 className="page-title">🏆 Top Influential Articles</h1>
        <p className="page-subtitle">
          Most influential news articles ranked by weighted influence score.
        </p>
      </div>

      {/* Filters */}
      <div className="filter-bar">
        <div>
          <label className="field-label" htmlFor="ranking-search">
            Search
          </label>
          <div style={{ position: 'relative' }}>
            <Search
              size={14}
              style={{
                position: 'absolute',
                left: 11,
                top: '50%',
                transform: 'translateY(-50%)',
                color: 'var(--text-muted)',
              }}
            />
            <input
              id="ranking-search"
              className="input"
              style={{ paddingLeft: '2.1rem', fontFamily: 'var(--font-mono)', fontSize: '0.8rem' }}
              placeholder="Headline, keyword, source…"
              value={search}
              onChange={(e) => setSearch(e.target.value)}
            />
          </div>
        </div>

        <div>
          <label className="field-label" htmlFor="ranking-cat">
            Category
          </label>
          <select
            id="ranking-cat"
            className="select"
            value={selectedCat}
            onChange={(e) => setSelectedCat(e.target.value)}
          >
            <option value="All Categories">All Categories</option>
            {categories.map((c) => (
              <option key={c} value={c}>
                {c}
              </option>
            ))}
          </select>
        </div>

        <div>
          <label className="field-label" htmlFor="ranking-inf">
            Influence Level
          </label>
          <select
            id="ranking-inf"
            className="select"
            value={selectedInf}
            onChange={(e) => setSelectedInf(e.target.value)}
          >
            <option value="All">All</option>
            <option value="High">High</option>
            <option value="Medium">Medium</option>
            <option value="Low">Low</option>
          </select>
        </div>

        <div>
          <label className="field-label" htmlFor="ranking-limit">
            Show Top
          </label>
          <select
            id="ranking-limit"
            className="select"
            value={topN}
            onChange={(e) => setTopN(Number(e.target.value))}
          >
            <option value={10}>10</option>
            <option value={20}>20</option>
            <option value={50}>50</option>
          </select>
        </div>
      </div>

      {/* Summary + Export */}
      <div
        style={{
          display: 'flex',
          flexWrap: 'wrap',
          justifyContent: 'space-between',
          alignItems: 'center',
          gap: '0.75rem',
          marginBottom: '1.25rem',
        }}
      >
        <div className="mono-label">
          SHOWING {articles.length} OF {total} MATCHING ARTICLES
          {selectedCat !== 'All Categories' ? ` IN ${selectedCat.toUpperCase()}` : ''}
          {selectedInf !== 'All' ? ` · ${selectedInf.toUpperCase()} INFLUENCE` : ''}
        </div>
        <a href={exportHref} className="btn-secondary" download>
          <Download size={14} />
          Download CSV
        </a>
      </div>

      {error && <div className="banner banner-error">{error}</div>}

      {loading ? (
        <div className="loading-state">
          <div className="spinner-light" />
          <span>Loading ranked articles…</span>
        </div>
      ) : articles.length === 0 ? (
        <div className="banner banner-info">No articles match the selected filters.</div>
      ) : (
        <div>
          {articles.map((art, i) => {
            const rank = i + 1;
            const medal = MEDALS[rank] || `#${rank}`;
            const infColor = getInfluenceColor(art.influence_label);
            const pct = Math.min(100, Math.round(art.influence_score * 100));
            const excerpt =
              art.content.length > 190
                ? `${art.content.slice(0, 190).trim()}…`
                : art.content;

            return (
              <article key={art.id} className="news-card">
                <div style={{ flex: 1, minWidth: 0 }}>
                  <div style={{ display: 'flex', flexWrap: 'wrap', alignItems: 'center', gap: '0.55rem' }}>
                    <span style={{ fontFamily: 'var(--font-mono)', fontSize: '1.05rem', fontWeight: 600 }}>
                      {medal}
                    </span>
                    <span className="cat-tag">
                      {getCategoryEmoji(art.category)} {art.category}
                    </span>
                    <span className={`badge badge-${art.influence_label.toLowerCase()}`}>
                      {getInfluenceEmoji(art.influence_label)} {art.influence_label}
                    </span>
                  </div>

                  <h3 className="news-card-title">{art.title}</h3>
                  {excerpt && <p className="news-card-excerpt">{excerpt}</p>}

                  <div className="news-card-meta">
                    <span>{art.source || 'Unknown'}</span>
                    {art.published && <span>· {art.published.slice(0, 16)}</span>}
                    <span>· {art.word_count} words</span>
                    {art.url && (
                      <a
                        href={art.url}
                        target="_blank"
                        rel="noreferrer"
                        style={{ display: 'inline-flex', alignItems: 'center', gap: 4 }}
                      >
                        Read source <ExternalLink size={11} />
                      </a>
                    )}
                  </div>
                </div>

                <div className="news-card-score">
                  <div
                    style={{
                      fontFamily: 'var(--font-mono)',
                      fontSize: '1.55rem',
                      fontWeight: 600,
                      color: infColor,
                      lineHeight: 1.1,
                    }}
                  >
                    {art.influence_score.toFixed(3)}
                  </div>
                  <div
                    style={{
                      fontFamily: 'var(--font-mono)',
                      fontSize: '0.62rem',
                      color: '#666',
                      letterSpacing: '0.1em',
                      margin: '0.2rem 0 0.5rem',
                    }}
                  >
                    SCORE
                  </div>
                  <div className="score-bar-wrap" style={{ width: 76, margin: '0 auto' }}>
                    <div className="score-bar" style={{ width: `${pct}%` }} />
                  </div>
                </div>
              </article>
            );
          })}
        </div>
      )}
    </div>
  );
}
