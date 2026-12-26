import React, { useEffect, useState } from 'react';
import {
  ResponsiveContainer,
  BarChart,
  Bar,
  XAxis,
  YAxis,
  CartesianGrid,
  Tooltip,
  PieChart,
  Pie,
  Cell,
  ScatterChart,
  Scatter,
  ZAxis,
  ReferenceLine,
  Legend,
} from 'recharts';
import { ChevronDown, ChevronUp } from 'lucide-react';
import { api, getInfluenceColor } from '../api.js';

function DarkTooltip({ active, payload, label }) {
  if (!active || !payload?.length) return null;
  return (
    <div className="chart-tooltip">
      {label !== undefined && label !== '' && (
        <div style={{ color: 'var(--accent)', marginBottom: 4, fontWeight: 600 }}>{label}</div>
      )}
      {payload.map((entry, idx) => (
        <div key={idx} style={{ color: entry.color || '#eaeaea' }}>
          {entry.name}: <strong>{typeof entry.value === 'number' ? entry.value.toFixed(entry.value % 1 === 0 ? 0 : 4) : entry.value}</strong>
        </div>
      ))}
    </div>
  );
}

function ScatterTooltip({ active, payload }) {
  if (!active || !payload?.length) return null;
  const d = payload[0].payload;
  return (
    <div className="chart-tooltip" style={{ maxWidth: 260 }}>
      <div style={{ color: getInfluenceColor(d.influence_label), fontWeight: 600, marginBottom: 3 }}>
        {d.influence_label} · {d.category}
      </div>
      <div style={{ color: '#ccc', marginBottom: 4, lineHeight: 1.35 }}>{d.title}</div>
      <div>Polarity: {d.sentiment_polarity}</div>
      <div>Score: {d.influence_score}</div>
    </div>
  );
}

function heatBg(val, maxVal) {
  if (!maxVal || val === 0) return 'rgba(255,255,255,0.02)';
  const ratio = val / maxVal;
  return `rgba(232, 197, 71, ${(0.12 + ratio * 0.65).toFixed(2)})`;
}

export default function Analytics() {
  const [data, setData] = useState(null);
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState('');
  const [showRaw, setShowRaw] = useState(false);

  useEffect(() => {
    let active = true;
    api
      .analytics()
      .then((res) => active && setData(res))
      .catch((err) => active && setError(err.message || 'Failed to load analytics.'))
      .finally(() => active && setLoading(false));
    return () => {
      active = false;
    };
  }, []);

  if (loading) {
    return (
      <div className="loading-state">
        <div className="spinner-light" />
        <span>Computing analytics dashboard…</span>
      </div>
    );
  }

  if (error || !data) {
    return <div className="banner banner-error">{error || 'Dataset not available.'}</div>;
  }

  const {
    kpis,
    categoryDistribution,
    influenceDistribution,
    scoreHistogram,
    avgInfluenceByCategory,
    sentimentScatter,
    wordCountByInfluence,
    heatmap,
    sampleRows,
  } = data;

  const highScatter = sentimentScatter.filter((d) => d.influence_label === 'High');
  const medScatter = sentimentScatter.filter((d) => d.influence_label === 'Medium');
  const lowScatter = sentimentScatter.filter((d) => d.influence_label === 'Low');
  const maxHeat = Math.max(
    1,
    ...heatmap.flatMap((r) => [r.High, r.Medium, r.Low]),
  );

  return (
    <div>
      <div className="page-header">
        <div className="page-kicker">Exploratory Insights</div>
        <h1 className="page-title">📊 Analytics Dashboard</h1>
        <p className="page-subtitle">
          Explore patterns in influence scores, sentiment polarity, word counts, and category distribution.
        </p>
      </div>

      {/* KPI Row */}
      <div className="grid-kpi-5">
        <div className="metric-card">
          <div className="metric-label">Total Articles</div>
          <div className="metric-value">{kpis.total_articles.toLocaleString()}</div>
        </div>
        <div className="metric-card">
          <div className="metric-label">Categories</div>
          <div className="metric-value">{kpis.num_categories}</div>
        </div>
        <div className="metric-card">
          <div className="metric-label">Avg Influence</div>
          <div className="metric-value">{kpis.avg_influence.toFixed(3)}</div>
        </div>
        <div className="metric-card">
          <div className="metric-label">High Influence</div>
          <div className="metric-value" style={{ color: 'var(--high)' }}>
            {kpis.high_influence.toLocaleString()}
          </div>
        </div>
        <div className="metric-card">
          <div className="metric-label">Avg Word Count</div>
          <div className="metric-value">{kpis.avg_word_count.toLocaleString()}</div>
        </div>
      </div>

      <hr className="divider" />

      {/* Row 1 */}
      <div className="grid-2" style={{ marginBottom: '1.25rem' }}>
        <div className="card">
          <div className="mono-label" style={{ marginBottom: '0.9rem' }}>
            Articles by Category
          </div>
          <div style={{ width: '100%', height: 320 }}>
            <ResponsiveContainer width="100%" height="100%">
              <BarChart data={categoryDistribution} margin={{ top: 8, right: 12, left: -12, bottom: 48 }}>
                <CartesianGrid stroke="#1e1e1e" strokeDasharray="3 3" />
                <XAxis
                  dataKey="category"
                  angle={-35}
                  textAnchor="end"
                  interval={0}
                  tick={{ fill: '#aaa', fontSize: 10, fontFamily: 'IBM Plex Mono' }}
                />
                <YAxis tick={{ fill: '#888', fontSize: 11, fontFamily: 'IBM Plex Mono' }} />
                <Tooltip content={<DarkTooltip />} cursor={{ fill: 'rgba(255,255,255,0.03)' }} />
                <Bar dataKey="count" name="Articles" fill="#e8c547" radius={[4, 4, 0, 0]} />
              </BarChart>
            </ResponsiveContainer>
          </div>
        </div>

        <div className="card">
          <div className="mono-label" style={{ marginBottom: '0.9rem' }}>
            Influence Label Distribution
          </div>
          <div style={{ width: '100%', height: 320 }}>
            <ResponsiveContainer width="100%" height="100%">
              <PieChart>
                <Pie
                  data={influenceDistribution}
                  dataKey="count"
                  nameKey="label"
                  cx="50%"
                  cy="50%"
                  innerRadius={70}
                  outerRadius={112}
                  paddingAngle={2}
                  stroke="#0d0d0d"
                  strokeWidth={2}
                >
                  {influenceDistribution.map((entry) => (
                    <Cell key={entry.label} fill={entry.color} />
                  ))}
                </Pie>
                <Tooltip content={<DarkTooltip />} />
                <Legend
                  wrapperStyle={{ fontFamily: 'IBM Plex Mono', fontSize: 12 }}
                />
              </PieChart>
            </ResponsiveContainer>
          </div>
        </div>
      </div>

      {/* Row 2 */}
      <div className="grid-2" style={{ marginBottom: '1.25rem' }}>
        <div className="card">
          <div className="mono-label" style={{ marginBottom: '0.9rem' }}>
            Influence Score Distribution
          </div>
          <div style={{ width: '100%', height: 320 }}>
            <ResponsiveContainer width="100%" height="100%">
              <BarChart data={scoreHistogram} margin={{ top: 8, right: 12, left: -12, bottom: 20 }}>
                <CartesianGrid stroke="#1e1e1e" strokeDasharray="3 3" />
                <XAxis
                  dataKey="range"
                  tick={{ fill: '#888', fontSize: 10, fontFamily: 'IBM Plex Mono' }}
                />
                <YAxis tick={{ fill: '#888', fontSize: 11, fontFamily: 'IBM Plex Mono' }} />
                <Tooltip content={<DarkTooltip />} cursor={{ fill: 'rgba(255,255,255,0.03)' }} />
                <Bar dataKey="count" name="Articles" fill="#ff6b35" radius={[3, 3, 0, 0]} />
              </BarChart>
            </ResponsiveContainer>
          </div>
        </div>

        <div className="card">
          <div className="mono-label" style={{ marginBottom: '0.9rem' }}>
            Avg Influence Score by Category
          </div>
          <div style={{ width: '100%', height: 320 }}>
            <ResponsiveContainer width="100%" height="100%">
              <BarChart
                data={avgInfluenceByCategory}
                layout="vertical"
                margin={{ top: 4, right: 20, left: 10, bottom: 4 }}
              >
                <CartesianGrid stroke="#1e1e1e" strokeDasharray="3 3" horizontal={false} />
                <XAxis type="number" tick={{ fill: '#888', fontSize: 10, fontFamily: 'IBM Plex Mono' }} />
                <YAxis
                  type="category"
                  dataKey="category"
                  width={102}
                  tick={{ fill: '#ccc', fontSize: 10, fontFamily: 'IBM Plex Mono' }}
                />
                <Tooltip content={<DarkTooltip />} cursor={{ fill: 'rgba(255,255,255,0.03)' }} />
                <Bar dataKey="avg_score" name="Avg Score" fill="#e8c547" radius={[0, 4, 4, 0]} />
              </BarChart>
            </ResponsiveContainer>
          </div>
        </div>
      </div>

      {/* Row 3 */}
      <div className="grid-2" style={{ marginBottom: '1.25rem' }}>
        <div className="card">
          <div className="mono-label" style={{ marginBottom: '0.9rem' }}>
            Sentiment Polarity vs Influence Score
          </div>
          <div style={{ width: '100%', height: 320 }}>
            <ResponsiveContainer width="100%" height="100%">
              <ScatterChart margin={{ top: 10, right: 16, left: -12, bottom: 10 }}>
                <CartesianGrid stroke="#1e1e1e" strokeDasharray="3 3" />
                <XAxis
                  type="number"
                  dataKey="sentiment_polarity"
                  name="Sentiment"
                  domain={[-1, 1]}
                  tick={{ fill: '#888', fontSize: 10, fontFamily: 'IBM Plex Mono' }}
                />
                <YAxis
                  type="number"
                  dataKey="influence_score"
                  name="Influence"
                  tick={{ fill: '#888', fontSize: 10, fontFamily: 'IBM Plex Mono' }}
                />
                <ZAxis range={[28, 28]} />
                <ReferenceLine x={0} stroke="#444" strokeDasharray="3 3" />
                <Tooltip content={<ScatterTooltip />} />
                <Legend wrapperStyle={{ fontFamily: 'IBM Plex Mono', fontSize: 11 }} />
                <Scatter name="High" data={highScatter} fill="#4ade80" fillOpacity={0.75} />
                <Scatter name="Medium" data={medScatter} fill="#facc15" fillOpacity={0.65} />
                <Scatter name="Low" data={lowScatter} fill="#f87171" fillOpacity={0.6} />
              </ScatterChart>
            </ResponsiveContainer>
          </div>
        </div>

        <div className="card">
          <div className="mono-label" style={{ marginBottom: '0.9rem' }}>
            Word Count Summary by Influence
          </div>
          <div style={{ width: '100%', height: 220 }}>
            <ResponsiveContainer width="100%" height="100%">
              <BarChart data={wordCountByInfluence} margin={{ top: 8, right: 12, left: -10, bottom: 4 }}>
                <CartesianGrid stroke="#1e1e1e" strokeDasharray="3 3" />
                <XAxis dataKey="label" tick={{ fill: '#ccc', fontSize: 11, fontFamily: 'IBM Plex Mono' }} />
                <YAxis tick={{ fill: '#888', fontSize: 11, fontFamily: 'IBM Plex Mono' }} />
                <Tooltip content={<DarkTooltip />} cursor={{ fill: 'rgba(255,255,255,0.03)' }} />
                <Legend wrapperStyle={{ fontFamily: 'IBM Plex Mono', fontSize: 11 }} />
                <Bar dataKey="q1" name="Q1" fill="#60a5fa" radius={[3, 3, 0, 0]} />
                <Bar dataKey="median" name="Median" fill="#e8c547" radius={[3, 3, 0, 0]} />
                <Bar dataKey="mean" name="Mean" fill="#ff6b35" radius={[3, 3, 0, 0]} />
                <Bar dataKey="q3" name="Q3" fill="#4ade80" radius={[3, 3, 0, 0]} />
              </BarChart>
            </ResponsiveContainer>
          </div>
          <div className="table-wrap" style={{ marginTop: '0.85rem' }}>
            <table className="data-table">
              <thead>
                <tr>
                  <th>Level</th>
                  <th>Min</th>
                  <th>Median</th>
                  <th>Mean</th>
                  <th>Max</th>
                </tr>
              </thead>
              <tbody>
                {wordCountByInfluence.map((r) => (
                  <tr key={r.label}>
                    <td style={{ color: getInfluenceColor(r.label), fontWeight: 600 }}>{r.label}</td>
                    <td>{r.min}</td>
                    <td>{r.median}</td>
                    <td>{r.mean}</td>
                    <td>{r.max}</td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        </div>
      </div>

      {/* Heatmap Matrix */}
      <div className="card" style={{ marginBottom: '1.5rem' }}>
        <div className="mono-label" style={{ marginBottom: '0.9rem' }}>
          Influence Level × Category Heatmap
        </div>
        <div className="table-wrap">
          <table className="data-table">
            <thead>
              <tr>
                <th>Category</th>
                <th style={{ textAlign: 'center', color: 'var(--high)' }}>High</th>
                <th style={{ textAlign: 'center', color: 'var(--medium)' }}>Medium</th>
                <th style={{ textAlign: 'center', color: 'var(--low)' }}>Low</th>
                <th style={{ textAlign: 'center' }}>Total</th>
              </tr>
            </thead>
            <tbody>
              {heatmap.map((row) => (
                <tr key={row.category}>
                  <td style={{ color: 'var(--text)', fontWeight: 500 }}>{row.category}</td>
                  <td className="heat-cell" style={{ background: heatBg(row.High, maxHeat) }}>
                    {row.High}
                  </td>
                  <td className="heat-cell" style={{ background: heatBg(row.Medium, maxHeat) }}>
                    {row.Medium}
                  </td>
                  <td className="heat-cell" style={{ background: heatBg(row.Low, maxHeat) }}>
                    {row.Low}
                  </td>
                  <td style={{ textAlign: 'center', color: 'var(--accent)', fontWeight: 600 }}>
                    {row.total}
                  </td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      </div>

      {/* Raw sample expandable table */}
      <div className="card">
        <button
          type="button"
          className="btn-secondary"
          onClick={() => setShowRaw((v) => !v)}
          style={{ width: '100%', justifyContent: 'space-between' }}
        >
          <span>📋 View Raw Data Sample (Top 50 rows)</span>
          {showRaw ? <ChevronUp size={16} /> : <ChevronDown size={16} />}
        </button>

        {showRaw && (
          <div className="table-wrap" style={{ marginTop: '1rem', maxHeight: 400, overflowY: 'auto' }}>
            <table className="data-table">
              <thead>
                <tr>
                  <th>Title</th>
                  <th>Category</th>
                  <th>Influence</th>
                  <th>Score</th>
                  <th>Polarity</th>
                  <th>Words</th>
                  <th>Source</th>
                </tr>
              </thead>
              <tbody>
                {sampleRows.map((row) => (
                  <tr key={row.id}>
                    <td style={{ maxWidth: 320, color: 'var(--text)' }}>{row.title}</td>
                    <td>{row.category}</td>
                    <td style={{ color: getInfluenceColor(row.influence_label) }}>
                      {row.influence_label}
                    </td>
                    <td>{Number(row.influence_score).toFixed(4)}</td>
                    <td>{Number(row.sentiment_polarity).toFixed(3)}</td>
                    <td>{row.word_count}</td>
                    <td>{row.source}</td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        )}
      </div>
    </div>
  );
}
