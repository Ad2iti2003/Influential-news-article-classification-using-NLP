import React, { useState } from 'react';
import {
  ResponsiveContainer,
  BarChart,
  Bar,
  XAxis,
  YAxis,
  Tooltip,
  Cell,
} from 'recharts';
import { AlertCircle, CheckCircle2, Trash2, Zap } from 'lucide-react';
import { api, getCategoryEmoji, getInfluenceColor, getInfluenceEmoji } from '../api.js';
import InfluenceGauge from '../components/InfluenceGauge.jsx';

const SAMPLES = [
  {
    label: '🏀 Sports',
    title: 'NBA Finals: Record-Breaking Performance Stuns Crowd',
    content:
      'In a historic NBA Finals game, star player delivered a record-breaking 67-point performance, leading his team to a dramatic comeback victory. The game drew over 40 million viewers, making it the most-watched NBA game in a decade. Social media erupted with over 5 million posts within hours of the final buzzer.',
  },
  {
    label: '💻 Technology',
    title: 'Apple Unveils Next-Generation AI Chip That Outperforms All Competitors',
    content:
      'Apple has announced a breakthrough AI chip that delivers 3x the performance of current competitors at half the power consumption. The chip will power the next iPhone and MacBook lineup. Industry analysts predict this could shift the smartphone market significantly, with Apple stocks rising 8% following the announcement.',
  },
  {
    label: '💼 Business',
    title: 'Global Markets Surge as Fed Signals Rate Cut Ahead',
    content:
      'Global financial markets surged on Wednesday after the Federal Reserve signaled it may cut interest rates in the upcoming quarter. The S&P 500 gained 2.3%, its biggest single-day gain this year. Investors reacted positively to comments from Fed Chairman indicating that inflation has cooled sufficiently to justify easing monetary policy.',
  },
  {
    label: '🏥 Health',
    title: "Scientists Discover Breakthrough Treatment for Alzheimer's Disease",
    content:
      "Researchers at MIT have discovered a new treatment approach that successfully reversed Alzheimer's symptoms in clinical trials. The treatment, using targeted gene therapy, showed 78% effectiveness in early-stage patients. The discovery is being hailed as the most significant advance in Alzheimer's research in 30 years.",
  },
];

const MODEL_OPTIONS = [
  { value: 'auto', label: 'Auto (Best Available)' },
  { value: 'bert', label: 'BERT (bert-base-uncased)' },
  { value: 'logistic_regression', label: 'Logistic Regression (TF-IDF)' },
  { value: 'random_forest', label: 'Random Forest (TF-IDF)' },
  { value: 'xgboost', label: 'XGBoost (TF-IDF)' },
];

function ProbTooltip({ active, payload }) {
  if (!active || !payload?.length) return null;
  const item = payload[0].payload;
  return (
    <div className="chart-tooltip">
      <div style={{ color: 'var(--accent)', fontWeight: 600 }}>{item.category}</div>
      <div>{(item.probability).toFixed(2)}%</div>
    </div>
  );
}

export default function Classify({ health }) {
  const [title, setTitle] = useState('');
  const [content, setContent] = useState('');
  const [model, setModel] = useState('auto');
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState('');
  const [result, setResult] = useState(null);

  const available = health?.ml?.available_models || [];

  const handleClassify = async (e) => {
    e.preventDefault();
    if (!title.trim() && !content.trim()) {
      setError('Please enter an article title or content to classify.');
      return;
    }
    setError('');
    setLoading(true);
    try {
      const data = await api.classify({ title, content, model });
      setResult(data);
    } catch (err) {
      setError(err.message || 'Failed to classify article.');
    } finally {
      setLoading(false);
    }
  };

  const handleClear = () => {
    setTitle('');
    setContent('');
    setResult(null);
    setError('');
  };

  const probData = result?.all_probs
    ? Object.entries(result.all_probs)
        .slice(0, 8)
        .map(([category, prob]) => ({
          category,
          probability: Number((prob * 100).toFixed(2)),
        }))
    : [];

  const maxProb = probData.length ? Math.max(...probData.map((d) => d.probability)) : 0;

  const signals = result
    ? [
        { name: 'Sentiment Strength', value: Math.abs(result.sentiment_pol || 0) },
        { name: 'Subjectivity', value: result.sentiment_subj || 0 },
        { name: 'Length Score', value: Math.min((result.word_count || 0) / 1000, 1) },
        { name: 'Influence Score', value: result.influence_score || 0 },
      ]
    : [];

  const sentimentLabel = result
    ? result.sentiment_pol > 0.05
      ? 'Positive'
      : result.sentiment_pol < -0.05
        ? 'Negative'
        : 'Neutral'
    : '';

  return (
    <div>
      <div className="page-header">
        <div className="page-kicker">Real-Time Inference</div>
        <h1 className="page-title">🔍 Classify Article</h1>
        <p className="page-subtitle">
          Paste any news headline and article body to predict its category, sentiment, and influence level.
        </p>
      </div>

      {/* Model status bar */}
      <div
        style={{
          display: 'flex',
          flexWrap: 'wrap',
          alignItems: 'center',
          justifyContent: 'space-between',
          gap: '1rem',
          marginBottom: '1.35rem',
        }}
      >
        <div className="mono-label" style={{ color: 'var(--accent)', display: 'flex', alignItems: 'center', gap: '0.45rem' }}>
          <CheckCircle2 size={14} />
          {health?.ml?.status === 'ready'
            ? `LOADED: ${available.join(' · ').toUpperCase()}`
            : health?.ml?.status === 'loading'
              ? 'ML WORKER WARMING UP (INSTANT FALLBACK ACTIVE)'
              : 'HEURISTIC FALLBACK MODE'}
        </div>

        <div style={{ minWidth: 240 }}>
          <select
            className="select"
            value={model}
            onChange={(e) => setModel(e.target.value)}
            aria-label="Select classification model"
          >
            {MODEL_OPTIONS.map((opt) => (
              <option
                key={opt.value}
                value={opt.value}
                disabled={opt.value !== 'auto' && available.length > 0 && !available.includes(opt.value)}
              >
                {opt.label}
              </option>
            ))}
          </select>
        </div>
      </div>

      {/* Sample articles */}
      <div style={{ marginBottom: '1.25rem' }}>
        <div className="mono-label" style={{ marginBottom: '0.55rem' }}>
          Try a sample article
        </div>
        <div className="sample-grid">
          {SAMPLES.map((s) => (
            <button
              key={s.label}
              type="button"
              className="btn-secondary"
              onClick={() => {
                setTitle(s.title);
                setContent(s.content);
                setError('');
              }}
            >
              {s.label}
            </button>
          ))}
        </div>
      </div>

      {/* Form */}
      <form onSubmit={handleClassify} className="card">
        <div style={{ marginBottom: '1rem' }}>
          <label className="field-label" htmlFor="article-title">
            Article Title
          </label>
          <input
            id="article-title"
            className="input"
            value={title}
            onChange={(e) => setTitle(e.target.value)}
            placeholder="Enter the news article headline…"
          />
        </div>

        <div style={{ marginBottom: '1.25rem' }}>
          <label className="field-label" htmlFor="article-content">
            Article Content
          </label>
          <textarea
            id="article-content"
            className="textarea"
            value={content}
            onChange={(e) => setContent(e.target.value)}
            placeholder="Paste the full article text here…"
          />
        </div>

        {error && (
          <div className="banner banner-warn" style={{ marginBottom: '1rem' }}>
            <AlertCircle size={16} />
            <span>{error}</span>
          </div>
        )}

        <div style={{ display: 'flex', flexWrap: 'wrap', gap: '0.75rem' }}>
          <button type="submit" className="btn-primary" disabled={loading}>
            {loading ? <span className="spinner" /> : <Zap size={15} />}
            {loading ? 'Analyzing…' : 'Classify Now'}
          </button>
          <button type="button" className="btn-secondary" onClick={handleClear}>
            <Trash2 size={14} />
            Clear
          </button>
        </div>
      </form>

      {/* Results */}
      {result && (
        <section style={{ marginTop: '2rem' }}>
          <hr className="divider" />
          <div
            style={{
              display: 'flex',
              flexWrap: 'wrap',
              justifyContent: 'space-between',
              alignItems: 'center',
              gap: '0.5rem',
              marginBottom: '1.25rem',
            }}
          >
            <h2 className="section-heading" style={{ margin: 0 }}>
              📊 Classification Results
            </h2>
            <div className="mono-label">
              MODEL: <span style={{ color: 'var(--accent)' }}>{String(result.model_used || '').toUpperCase()}</span>
              {result.latency_ms !== undefined && ` · ${result.latency_ms}ms`}
            </div>
          </div>

          {result.note && (
            <div className="banner banner-info" style={{ marginBottom: '1.1rem' }}>
              <AlertCircle size={15} />
              <span>{result.note}</span>
            </div>
          )}

          {/* Top 3 KPI cards */}
          <div className="grid-3" style={{ marginBottom: '1.25rem' }}>
            <div className="metric-card">
              <div className="metric-label">Category</div>
              <div className="metric-value" style={{ fontSize: '1.45rem' }}>
                {getCategoryEmoji(result.category)}{' '}
                {result.category.charAt(0).toUpperCase() + result.category.slice(1)}
              </div>
              <div className="metric-delta">
                Confidence: {(result.category_conf * 100).toFixed(1)}%
              </div>
            </div>

            <div className="metric-card">
              <div className="metric-label">Influence Label</div>
              <div
                className="metric-value"
                style={{ fontSize: '1.45rem', color: getInfluenceColor(result.influence_label) }}
              >
                {getInfluenceEmoji(result.influence_label)} {result.influence_label}
              </div>
              <div className="metric-delta">
                Score: {Number(result.influence_score).toFixed(4)}
              </div>
            </div>

            <div className="metric-card">
              <div className="metric-label">Word Count</div>
              <div className="metric-value" style={{ fontSize: '1.45rem' }}>
                {Number(result.word_count || 0).toLocaleString()}
              </div>
              <div className="metric-delta">
                Sentiment: {result.sentiment_pol >= 0 ? '+' : ''}
                {Number(result.sentiment_pol).toFixed(3)} ({sentimentLabel})
              </div>
            </div>
          </div>

          {/* Gauge + Probabilities */}
          <div className="grid-2">
            <div className="card">
              <div className="mono-label" style={{ marginBottom: '0.75rem' }}>
                Influence Gauge
              </div>
              <InfluenceGauge score={result.influence_score} label={result.influence_label} />

              <div className="mono-label" style={{ margin: '1.25rem 0 0.75rem' }}>
                Article Signals
              </div>
              <div style={{ display: 'flex', flexDirection: 'column', gap: '0.75rem' }}>
                {signals.map((sig) => {
                  const pct = Math.round(Math.max(0, Math.min(1, sig.value)) * 100);
                  return (
                    <div key={sig.name}>
                      <div
                        style={{
                          display: 'flex',
                          justifyContent: 'space-between',
                          fontFamily: 'var(--font-mono)',
                          fontSize: '0.74rem',
                          color: 'var(--text-secondary)',
                          marginBottom: 4,
                        }}
                      >
                        <span>{sig.name}</span>
                        <span>{pct}%</span>
                      </div>
                      <div className="score-bar-wrap">
                        <div className="score-bar" style={{ width: `${pct}%` }} />
                      </div>
                    </div>
                  );
                })}
              </div>
            </div>

            <div className="card" style={{ display: 'flex', flexDirection: 'column' }}>
              <div className="mono-label" style={{ marginBottom: '0.75rem' }}>
                Top Category Probabilities
              </div>
              {probData.length > 0 ? (
                <div style={{ width: '100%', height: Math.max(220, probData.length * 34) }}>
                  <ResponsiveContainer width="100%" height="100%">
                    <BarChart
                      data={probData}
                      layout="vertical"
                      margin={{ top: 4, right: 24, left: 10, bottom: 4 }}
                    >
                      <XAxis type="number" domain={[0, 100]} hide />
                      <YAxis
                        type="category"
                        dataKey="category"
                        width={108}
                        tick={{ fill: '#d4d4d4', fontSize: 11, fontFamily: 'IBM Plex Mono' }}
                        axisLine={false}
                        tickLine={false}
                      />
                      <Tooltip content={<ProbTooltip />} cursor={{ fill: 'rgba(255,255,255,0.03)' }} />
                      <Bar dataKey="probability" radius={[0, 4, 4, 0]}>
                        {probData.map((entry) => (
                          <Cell
                            key={entry.category}
                            fill={entry.probability === maxProb ? '#e8c547' : '#2e2e2e'}
                          />
                        ))}
                      </Bar>
                    </BarChart>
                  </ResponsiveContainer>
                </div>
              ) : (
                <div className="mono-label">No probability breakdown returned.</div>
              )}

              <div
                style={{
                  marginTop: 'auto',
                  background: 'var(--surface2)',
                  border: '1px solid var(--border)',
                  borderLeft: '3px solid var(--accent)',
                  borderRadius: 6,
                  padding: '1.1rem 1.25rem',
                }}
              >
                <div className="mono-label" style={{ marginBottom: '0.5rem' }}>
                  Analysis Summary
                </div>
                <div style={{ fontSize: '0.94rem', lineHeight: 1.7, color: 'var(--text)' }}>
                  This article is classified as{' '}
                  <strong style={{ color: 'var(--accent)' }}>
                    {result.category.toUpperCase()}
                  </strong>{' '}
                  with <strong>{(result.category_conf * 100).toFixed(1)}%</strong> confidence.
                  <br />
                  It carries{' '}
                  <strong style={{ color: getInfluenceColor(result.influence_label) }}>
                    {result.influence_label.toUpperCase()} influence
                  </strong>{' '}
                  (score: <strong>{Number(result.influence_score).toFixed(4)}</strong>).
                  <br />
                  Sentiment is <strong>{sentimentLabel}</strong> (
                  {result.sentiment_pol >= 0 ? '+' : ''}
                  {Number(result.sentiment_pol).toFixed(3)}).
                </div>
              </div>
            </div>
          </div>
        </section>
      )}
    </div>
  );
}
