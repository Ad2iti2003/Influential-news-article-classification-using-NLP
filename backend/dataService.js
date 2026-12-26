import fs from 'node:fs';
import path from 'node:path';
import { fileURLToPath } from 'node:url';
import { parse } from 'csv-parse/sync';

const __filename = fileURLToPath(import.meta.url);
const __dirname = path.dirname(__filename);
const PROJECT_ROOT = path.dirname(__dirname);

const DATA_PATH =
  process.env.DATA_PATH ||
  path.join(PROJECT_ROOT, 'streamlit_app', 'data', 'processed', 'articles_cleaned.csv');

const RESULTS_PATH =
  process.env.RESULTS_PATH ||
  path.join(PROJECT_ROOT, 'streamlit_app', 'models', 'results', 'model_results.json');

let cachedArticles = null;
let cachedResults = null;

function toNum(v, fallback = 0) {
  const n = Number(v);
  return Number.isFinite(n) ? n : fallback;
}

export function loadArticles() {
  if (cachedArticles) return cachedArticles;
  if (!fs.existsSync(DATA_PATH)) {
    console.warn(`[dataService] Dataset not found at ${DATA_PATH}`);
    cachedArticles = [];
    return cachedArticles;
  }

  const raw = fs.readFileSync(DATA_PATH, 'utf-8');
  const records = parse(raw, {
    columns: true,
    skip_empty_lines: true,
    relax_quotes: true,
    relax_column_count: true,
  });

  cachedArticles = records.map((row, idx) => ({
    id: idx + 1,
    title: String(row.title || 'Untitled').trim(),
    content: String(row.content || '').trim(),
    category: String(row.category || 'unknown').trim(),
    source: String(row.source || 'Unknown').trim(),
    url: String(row.url || '').trim(),
    published: String(row.published || '').trim(),
    scraped_at: String(row.scraped_at || '').trim(),
    influence_score: toNum(row.influence_score, 0),
    influence_label: String(row.influence_label || 'Low').trim(),
    sentiment_polarity: toNum(row.sentiment_polarity, 0),
    sentiment_subjectivity: toNum(row.sentiment_subjectivity, 0),
    sentiment_strength: toNum(row.sentiment_strength, 0),
    word_count: Math.round(toNum(row.word_count, 0)),
    title_length: Math.round(toNum(row.title_length, 0)),
    content_length: Math.round(toNum(row.content_length, 0)),
    gdelt_tone: toNum(row.gdelt_tone, 0),
    gdelt_hits: Math.round(toNum(row.gdelt_hits, 0)),
    recency_score: toNum(row.recency_score, 0),
  }));

  console.log(`[dataService] Loaded ${cachedArticles.length} articles from CSV`);
  return cachedArticles;
}

export function loadModelResults() {
  if (cachedResults) return cachedResults;
  if (!fs.existsSync(RESULTS_PATH)) {
    return null;
  }
  try {
    cachedResults = JSON.parse(fs.readFileSync(RESULTS_PATH, 'utf-8'));
    return cachedResults;
  } catch (err) {
    console.error('[dataService] Failed to parse model_results.json:', err.message);
    return null;
  }
}

export function getCategories() {
  const articles = loadArticles();
  return [...new Set(articles.map((a) => a.category))].sort((a, b) => a.localeCompare(b));
}

export function getStats() {
  const articles = loadArticles();
  const total = articles.length;
  const categories = getCategories();
  const highCount = articles.filter((a) => a.influence_label === 'High').length;
  const mediumCount = articles.filter((a) => a.influence_label === 'Medium').length;
  const lowCount = articles.filter((a) => a.influence_label === 'Low').length;
  const avgInfluence = total
    ? Number((articles.reduce((s, a) => s + a.influence_score, 0) / total).toFixed(4))
    : 0;
  const avgWordCount = total
    ? Math.round(articles.reduce((s, a) => s + a.word_count, 0) / total)
    : 0;
  const avgSentiment = total
    ? Number((articles.reduce((s, a) => s + a.sentiment_polarity, 0) / total).toFixed(4))
    : 0;

  return {
    total_articles: total,
    num_categories: categories.length,
    categories,
    high_influence: highCount,
    medium_influence: mediumCount,
    low_influence: lowCount,
    avg_influence: avgInfluence,
    avg_word_count: avgWordCount,
    avg_sentiment: avgSentiment,
  };
}

export function queryArticles({ category, influence, search, limit = 10, offset = 0 } = {}) {
  let rows = loadArticles();

  if (category && category !== 'All Categories' && category !== 'all') {
    rows = rows.filter((a) => a.category.toLowerCase() === category.toLowerCase());
  }
  if (influence && influence !== 'All' && influence !== 'all') {
    rows = rows.filter((a) => a.influence_label.toLowerCase() === influence.toLowerCase());
  }
  if (search && search.trim()) {
    const q = search.trim().toLowerCase();
    rows = rows.filter(
      (a) =>
        a.title.toLowerCase().includes(q) ||
        a.content.toLowerCase().includes(q) ||
        a.source.toLowerCase().includes(q),
    );
  }

  rows = [...rows].sort((a, b) => b.influence_score - a.influence_score);
  const total = rows.length;
  const safeLimit = Math.min(Math.max(Number(limit) || 10, 1), 200);
  const safeOffset = Math.max(Number(offset) || 0, 0);

  return {
    total,
    articles: rows.slice(safeOffset, safeOffset + safeLimit),
  };
}

function escapeCsvCell(val) {
  const s = String(val ?? '');
  if (s.includes('"') || s.includes(',') || s.includes('\n') || s.includes('\r')) {
    return `"${s.replace(/"/g, '""')}"`;
  }
  return s;
}

export function articlesToCsv(articles) {
  const headers = ['title', 'category', 'influence_label', 'influence_score', 'sentiment_polarity', 'word_count', 'source', 'published', 'url'];
  const lines = [headers.join(',')];
  for (const a of articles) {
    lines.push(headers.map((h) => escapeCsvCell(a[h])).join(','));
  }
  return lines.join('\r\n');
}

function quantile(sorted, q) {
  if (!sorted.length) return 0;
  const pos = (sorted.length - 1) * q;
  const base = Math.floor(pos);
  const rest = pos - base;
  if (sorted[base + 1] !== undefined) {
    return sorted[base] + rest * (sorted[base + 1] - sorted[base]);
  }
  return sorted[base];
}

export function getAnalytics() {
  const articles = loadArticles();
  const stats = getStats();

  // 1. Category counts & average influence per category
  const catMap = new Map();
  for (const a of articles) {
    if (!catMap.has(a.category)) {
      catMap.set(a.category, { category: a.category, count: 0, scoreSum: 0, High: 0, Medium: 0, Low: 0 });
    }
    const entry = catMap.get(a.category);
    entry.count += 1;
    entry.scoreSum += a.influence_score;
    if (a.influence_label === 'High' || a.influence_label === 'Medium' || a.influence_label === 'Low') {
      entry[a.influence_label] += 1;
    }
  }

  const categoryDistribution = [...catMap.values()]
    .map((e) => ({ category: e.category, count: e.count }))
    .sort((a, b) => b.count - a.count);

  const avgInfluenceByCategory = [...catMap.values()]
    .map((e) => ({
      category: e.category,
      avg_score: Number((e.scoreSum / e.count).toFixed(4)),
      count: e.count,
    }))
    .sort((a, b) => b.avg_score - a.avg_score);

  const heatmap = [...catMap.values()]
    .map((e) => ({
      category: e.category,
      High: e.High,
      Medium: e.Medium,
      Low: e.Low,
      total: e.count,
    }))
    .sort((a, b) => b.total - a.total);

  // 2. Influence label distribution
  const influenceDistribution = [
    { label: 'High', count: stats.high_influence, color: '#4ade80' },
    { label: 'Medium', count: stats.medium_influence, color: '#facc15' },
    { label: 'Low', count: stats.low_influence, color: '#f87171' },
  ];

  // 3. Influence score histogram (20 bins from 0..max)
  const scores = articles.map((a) => a.influence_score);
  const maxScore = Math.max(0.5, ...scores);
  const binCount = 20;
  const binSize = maxScore / binCount;
  const bins = Array.from({ length: binCount }, (_, i) => ({
    range: `${(i * binSize).toFixed(2)}`,
    min: Number((i * binSize).toFixed(3)),
    max: Number(((i + 1) * binSize).toFixed(3)),
    count: 0,
  }));
  for (const s of scores) {
    const idx = Math.min(binCount - 1, Math.max(0, Math.floor(s / binSize)));
    bins[idx].count += 1;
  }

  // 4. Sentiment polarity vs influence scatter (up to 400 evenly sampled points)
  const step = Math.max(1, Math.floor(articles.length / 400));
  const sentimentScatter = [];
  for (let i = 0; i < articles.length; i += step) {
    const a = articles[i];
    sentimentScatter.push({
      title: a.title.slice(0, 70),
      category: a.category,
      sentiment_polarity: Number(a.sentiment_polarity.toFixed(4)),
      influence_score: Number(a.influence_score.toFixed(4)),
      influence_label: a.influence_label,
    });
  }

  // 5. Word count summary stats by influence label
  const wordCountByInfluence = ['High', 'Medium', 'Low'].map((label) => {
    const vals = articles
      .filter((a) => a.influence_label === label)
      .map((a) => Math.min(a.word_count, 2000))
      .sort((a, b) => a - b);
    const mean = vals.length ? vals.reduce((s, v) => s + v, 0) / vals.length : 0;
    return {
      label,
      min: vals[0] || 0,
      q1: Math.round(quantile(vals, 0.25)),
      median: Math.round(quantile(vals, 0.5)),
      mean: Math.round(mean),
      q3: Math.round(quantile(vals, 0.75)),
      max: vals[vals.length - 1] || 0,
      count: vals.length,
    };
  });

  // 6. Top 50 raw sample rows
  const sampleRows = articles.slice(0, 50).map((a) => ({
    id: a.id,
    title: a.title,
    category: a.category,
    influence_label: a.influence_label,
    influence_score: a.influence_score,
    sentiment_polarity: a.sentiment_polarity,
    word_count: a.word_count,
    source: a.source,
    published: a.published,
  }));

  return {
    kpis: stats,
    categoryDistribution,
    influenceDistribution,
    scoreHistogram: bins,
    avgInfluenceByCategory,
    sentimentScatter,
    wordCountByInfluence,
    heatmap,
    sampleRows,
  };
}
