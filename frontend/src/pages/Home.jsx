import React, { useEffect, useState } from 'react';
import { ArrowRight, Flame, FolderKanban, Newspaper, Sparkles } from 'lucide-react';
import { api } from '../api.js';

const FEATURES = [
  {
    id: 'classify',
    icon: '🔍',
    title: 'Classify Article',
    desc: 'Paste any news article to predict its category, sentiment polarity, and influence score using BERT or classical ML models.',
    accent: '#e8c547',
    cta: 'Open classifier',
  },
  {
    id: 'ranking',
    icon: '🏆',
    title: 'Top Articles',
    desc: 'Search, filter, and browse the most influential articles ranked by score across categories, with instant CSV export.',
    accent: '#ff6b35',
    cta: 'Browse rankings',
  },
  {
    id: 'analytics',
    icon: '📊',
    title: 'Analytics',
    desc: 'Explore interactive charts covering category distributions, sentiment scatter plots, influence heatmaps, and word counts.',
    accent: '#4ade80',
    cta: 'View dashboard',
  },
];

const PIPELINE = [
  ['01', 'Data Collection', 'Google News scraping + GDELT engagement and influence signals (6 months)'],
  ['02', 'Preprocessing', 'Text cleaning, lemmatization, TF-IDF vectorization, and TextBlob sentiment scoring'],
  ['03', 'BERT Classification', 'Fine-tuned bert-base-uncased served through Node.js + Python ML worker bridge'],
  ['04', 'Influence Scoring', 'XGBoost scorer predicts High / Medium / Low influence levels from 7 article signals'],
  ['05', 'Ranking & Dashboard', 'Real-time React interface backed by Express REST APIs for ranking and analytics'],
];

export default function Home({ onNavigate, health }) {
  const [stats, setStats] = useState(null);

  useEffect(() => {
    let active = true;
    api
      .stats()
      .then((data) => active && setStats(data))
      .catch(() => active && setStats(null));
    return () => {
      active = false;
    };
  }, []);

  const activeModel = health?.ml?.bert_ok
    ? 'BERT'
    : health?.ml?.available_models?.length
      ? health.ml.available_models[0].replace('_', ' ').toUpperCase()
      : 'XGBoost';

  return (
    <div>
      {/* Hero */}
      <section style={{ padding: '1.75rem 0 2.25rem' }}>
        <div className="page-kicker">NLP · Deep Learning · React + Node.js</div>
        <h1 className="hero-title">
          Influential News
          <br />
          <span style={{ color: 'var(--accent)' }}>Classification</span> &amp;{' '}
          <span style={{ color: 'var(--accent2)' }}>Ranking</span>
        </h1>
        <p className="page-subtitle" style={{ marginTop: '1.1rem', fontSize: '1.12rem' }}>
          Paste any news article and instantly discover its category, influence level,
          and how it ranks among the most impactful news of the past six months.
        </p>
        <div style={{ display: 'flex', flexWrap: 'wrap', gap: '0.85rem', marginTop: '1.75rem' }}>
          <button className="btn-primary" onClick={() => onNavigate('classify')}>
            <Sparkles size={16} />
            Classify an Article
          </button>
          <button className="btn-secondary" onClick={() => onNavigate('ranking')}>
            Explore Top Articles
            <ArrowRight size={15} />
          </button>
        </div>
      </section>

      {/* Stats Row */}
      <section className="grid-kpi-4">
        <div className="metric-card">
          <div className="metric-label">
            <Newspaper size={14} /> Articles
          </div>
          <div className="metric-value">
            {stats ? stats.total_articles.toLocaleString() : '—'}
          </div>
        </div>
        <div className="metric-card">
          <div className="metric-label">
            <FolderKanban size={14} /> Categories
          </div>
          <div className="metric-value">
            {stats ? stats.num_categories : '—'}
          </div>
        </div>
        <div className="metric-card">
          <div className="metric-label">
            <Flame size={14} /> High Influence
          </div>
          <div className="metric-value" style={{ color: 'var(--high)' }}>
            {stats ? stats.high_influence.toLocaleString() : '—'}
          </div>
        </div>
        <div className="metric-card">
          <div className="metric-label">
            <Sparkles size={14} /> Active Model
          </div>
          <div className="metric-value" style={{ fontSize: '1.35rem', paddingTop: '0.25rem' }}>
            {activeModel}
          </div>
        </div>
      </section>

      <hr className="divider" />

      {/* Feature Cards */}
      <section>
        <h2 className="section-heading">What Can You Do?</h2>
        <div className="grid-3">
          {FEATURES.map((f) => (
            <button
              key={f.id}
              className="feature-card"
              style={{ '--card-accent': f.accent }}
              onClick={() => onNavigate(f.id)}
            >
              <div style={{ fontSize: '1.85rem' }}>{f.icon}</div>
              <div className="feature-card-title">{f.title}</div>
              <div className="feature-card-desc">{f.desc}</div>
              <div className="feature-card-cta">
                {f.cta} <ArrowRight size={13} />
              </div>
            </button>
          ))}
        </div>
      </section>

      <hr className="divider" />

      {/* Pipeline Overview */}
      <section>
        <h2 className="section-heading">How It Works</h2>
        <div>
          {PIPELINE.map(([num, title, desc]) => (
            <div key={num} className="pipeline-row">
              <div className="pipeline-num">{num}</div>
              <div>
                <div className="pipeline-title">{title}</div>
                <div className="pipeline-desc">{desc}</div>
              </div>
            </div>
          ))}
        </div>
      </section>
    </div>
  );
}
