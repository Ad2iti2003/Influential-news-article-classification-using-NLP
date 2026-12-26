import React, { useEffect, useState } from 'react';
import { api } from '../api.js';

const PHASES = [
  ['Phase 1', 'Data Collection', 'Google News scraping (last 6 months) + GDELT engagement signals across 14 categories.', '#e8c547'],
  ['Phase 2', 'Preprocessing & Feature Engineering', 'Text cleaning, lemmatization (spaCy), TF-IDF extraction, sentiment scoring (TextBlob), label encoding.', '#ff6b35'],
  ['Phase 3', 'Model Training', 'Baseline: Logistic Regression, Random Forest, XGBoost. Advanced: BERT fine-tuning. Influence: XGBoost scorer.', '#4ade80'],
  ['Phase 4', 'React + Node.js Application', 'Modern React + Vite frontend paired with an Express REST API and persistent Python ML inference bridge.', '#60a5fa'],
];

const TECH = [
  ['Frontend', 'React 18, Vite, Recharts, Lucide Icons'],
  ['Backend', 'Node.js, Express, csv-parse, REST API'],
  ['ML Bridge', 'Persistent Python worker (warm BERT + XGBoost)'],
  ['Data', 'GNews, GDELT API, BeautifulSoup'],
  ['NLP / ML', 'spaCy, NLTK, TextBlob, scikit-learn, XGBoost'],
  ['DL Model', 'PyTorch, HuggingFace Transformers (bert-base-uncased)'],
];

export default function About({ health }) {
  const [results, setResults] = useState(null);

  useEffect(() => {
    api
      .modelResults()
      .then((res) => setResults(res))
      .catch(() => setResults(null));
  }, []);

  return (
    <div>
      <div className="page-header">
        <div className="page-kicker">Documentation</div>
        <h1 className="page-title">ℹ️ About This Project</h1>
        <p className="page-subtitle">
          Final Year Project — NLP, Deep Learning &amp; Full-Stack Web Engineering
        </p>
      </div>

      {/* Overview */}
      <div className="card" style={{ borderTop: '3px solid var(--accent)', marginBottom: '2rem', padding: '1.75rem' }}>
        <h2 className="section-heading" style={{ marginBottom: '0.6rem' }}>
          Influential News Classification &amp; Ranking System
        </h2>
        <p style={{ color: 'var(--text-secondary)', fontSize: '0.98rem', lineHeight: 1.75, margin: 0 }}>
          This system automatically classifies news articles by category and predicts their{' '}
          <strong style={{ color: 'var(--accent)' }}>influence level</strong> using state-of-the-art NLP
          techniques. Now upgraded with a <strong style={{ color: 'var(--text)' }}>React frontend</strong>{' '}
          and <strong style={{ color: 'var(--text)' }}>Node.js / Express backend</strong> that bridges
          directly to the trained BERT and XGBoost models via a warm Python inference worker.
        </p>
      </div>

      {/* Project Phases */}
      <section style={{ marginBottom: '2rem' }}>
        <h2 className="section-heading">Project Phases</h2>
        {PHASES.map(([phase, title, desc, color]) => (
          <div
            key={phase}
            style={{
              display: 'flex',
              gap: '1.5rem',
              padding: '1rem 0',
              borderBottom: '1px solid var(--border-subtle)',
            }}
          >
            <div
              style={{
                minWidth: 88,
                fontFamily: 'var(--font-mono)',
                fontSize: '0.75rem',
                color,
                fontWeight: 600,
                paddingTop: 3,
              }}
            >
              {phase}
            </div>
            <div>
              <div style={{ fontFamily: 'var(--font-display)', fontWeight: 700, fontSize: '1.05rem', marginBottom: 4 }}>
                {title}
              </div>
              <div style={{ color: 'var(--text-muted)', fontSize: '0.9rem', lineHeight: 1.6 }}>
                {desc}
              </div>
            </div>
          </div>
        ))}
      </section>

      {/* Tech Stack + Model Results */}
      <div className="grid-2" style={{ marginBottom: '2rem' }}>
        <div className="card">
          <h2 className="section-heading" style={{ fontSize: '1.25rem' }}>
            🛠️ Tech Stack
          </h2>
          {TECH.map(([category, tools]) => (
            <div
              key={category}
              style={{
                display: 'flex',
                gap: '0.85rem',
                padding: '0.62rem 0',
                borderBottom: '1px solid var(--border-subtle)',
              }}
            >
              <div
                style={{
                  fontFamily: 'var(--font-mono)',
                  fontSize: '0.74rem',
                  color: 'var(--accent)',
                  minWidth: 92,
                }}
              >
                {category}
              </div>
              <div style={{ fontSize: '0.9rem', color: 'var(--text-secondary)' }}>{tools}</div>
            </div>
          ))}
        </div>

        <div className="card">
          <h2 className="section-heading" style={{ fontSize: '1.25rem' }}>
            📊 Model Results
          </h2>
          {results?.models ? (
            <div style={{ display: 'flex', flexDirection: 'column', gap: '0.65rem' }}>
              {Object.entries(results.models).map(([name, metrics]) => {
                const isBest = name === results.best_model;
                return (
                  <div
                    key={name}
                    style={{
                      background: 'var(--surface2)',
                      border: `1px solid ${isBest ? 'var(--accent)' : 'var(--border)'}`,
                      borderRadius: 6,
                      padding: '0.75rem 1rem',
                    }}
                  >
                    <div
                      style={{
                        fontFamily: 'var(--font-mono)',
                        fontSize: '0.78rem',
                        color: 'var(--accent)',
                        marginBottom: 4,
                      }}
                    >
                      {name} {isBest ? '🏆 BEST' : ''}
                    </div>
                    <div
                      style={{
                        display: 'flex',
                        gap: '1.25rem',
                        fontFamily: 'var(--font-mono)',
                        fontSize: '0.8rem',
                        color: 'var(--text-secondary)',
                      }}
                    >
                      <span>
                        ACC: <strong style={{ color: 'var(--text)' }}>{Number(metrics.accuracy || 0).toFixed(4)}</strong>
                      </span>
                      <span>
                        F1: <strong style={{ color: 'var(--text)' }}>{Number(metrics.f1_score || 0).toFixed(4)}</strong>
                      </span>
                    </div>
                  </div>
                );
              })}
              {results.trained_at && (
                <div className="mono-label" style={{ marginTop: 4 }}>
                  {results.num_classes} classes · Trained {results.trained_at}
                </div>
              )}
            </div>
          ) : (
            <div className="banner banner-info">Model results will appear here once loaded from the API.</div>
          )}

          {health?.ml && (
            <div className="mono-label" style={{ marginTop: '1rem' }}>
              LIVE WORKER: <span style={{ color: health.ml.ready ? 'var(--high)' : 'var(--medium)' }}>
                {health.ml.status.toUpperCase()}
              </span>
              {health.ml.available_models?.length > 0 && ` (${health.ml.available_models.join(', ')})`}
            </div>
          )}
        </div>
      </div>

      {/* Influence Formula */}
      <div className="card">
        <h2 className="section-heading" style={{ fontSize: '1.25rem' }}>
          📐 Influence Score Formula
        </h2>
        <div
          style={{
            background: 'var(--surface2)',
            border: '1px solid var(--border)',
            borderRadius: 6,
            padding: '1.35rem 1.5rem',
            fontFamily: 'var(--font-mono)',
          }}
        >
          <div style={{ fontSize: '1.08rem', color: 'var(--accent)', textAlign: 'center', marginBottom: '1rem' }}>
            Score = 0.4×S + 0.3×C + 0.2×L + 0.1×R
          </div>
          <div style={{ fontSize: '0.8rem', color: 'var(--text-muted)', lineHeight: 2 }}>
            <strong style={{ color: 'var(--text)' }}>S</strong> = Shares / Engagement signal (GDELT hits, normalized 0–1)
            <br />
            <strong style={{ color: 'var(--text)' }}>C</strong> = Content tone strength (|sentiment| normalized 0–1)
            <br />
            <strong style={{ color: 'var(--text)' }}>L</strong> = Length score (word count normalized 0–1)
            <br />
            <strong style={{ color: 'var(--text)' }}>R</strong> = Recency score (1.0 = today, 0.0 = 6 months ago)
            <br />
            <br />
            <span style={{ color: 'var(--high)' }}>High</span> = Score &gt; 0.66 &nbsp;|&nbsp;{' '}
            <span style={{ color: 'var(--medium)' }}>Medium</span> = 0.33–0.66 &nbsp;|&nbsp;{' '}
            <span style={{ color: 'var(--low)' }}>Low</span> = &lt; 0.33
          </div>
        </div>
      </div>
    </div>
  );
}
