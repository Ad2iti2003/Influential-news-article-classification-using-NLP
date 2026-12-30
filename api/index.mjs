import articles from './_data/articles.mjs';
import modelResults from './_data/model_results.mjs';

const KEYWORD_CATEGORIES = {
  sports: ['game', 'nba', 'nfl', 'playoff', 'match', 'score', 'team', 'player', 'goal', 'victory', 'championship', 'coach', 'tournament', 'finals', 'win'],
  technology: ['ai', 'chip', 'apple', 'google', 'software', 'tech', 'app', 'computer', 'cloud', 'model', 'startup', 'cyber', 'smartphone', 'macbook', 'robot'],
  business: ['market', 'stock', 'fed', 'rate', 'company', 'revenue', 'investor', 'bank', 'earnings', 'profit', 'ceo', 'ipo', 'trade', 'dollar'],
  Economy: ['inflation', 'gdp', 'recession', 'economy', 'economic', 'interest', 'fiscal', 'jobs', 'unemployment', 'tariff', 'monetary'],
  health: ['health', 'disease', 'clinical', 'patient', 'doctor', 'hospital', 'vaccine', 'treatment', 'cancer', 'alzheimer', 'medical', 'therapy', 'drug'],
  science: ['research', 'scientist', 'study', 'discovery', 'physics', 'biology', 'quantum', 'lab', 'experiment', 'university'],
  space: ['nasa', 'mars', 'moon', 'space', 'rocket', 'orbit', 'satellite', 'telescope', 'astronaut', 'spacex'],
  Politics: ['senate', 'president', 'election', 'government', 'vote', 'congress', 'bill', 'policy', 'minister', 'parliament'],
  entertainment: ['movie', 'film', 'actor', 'music', 'album', 'concert', 'netflix', 'show', 'series', 'award', 'celebrity'],
  environment: ['climate', 'carbon', 'emissions', 'solar', 'wildfire', 'ocean', 'forest', 'weather', 'renewable'],
  Education: ['school', 'college', 'student', 'teacher', 'curriculum', 'exam', 'education'],
  travel: ['flight', 'airline', 'hotel', 'tourism', 'travel', 'airport', 'destination', 'visa'],
  Food: ['restaurant', 'chef', 'recipe', 'food', 'cuisine', 'coffee', 'dining', 'diet'],
  world: ['global', 'international', 'nation', 'treaty', 'summit', 'border', 'diplomatic', 'foreign'],
};

const POS_WORDS = new Set(['surge', 'breakthrough', 'win', 'victory', 'gain', 'growth', 'record', 'success', 'positive', 'advance', 'outperform', 'boost', 'best', 'rally', 'improve', 'effective']);
const NEG_WORDS = new Set(['crash', 'loss', 'crisis', 'collapse', 'decline', 'drop', 'fall', 'attack', 'war', 'risk', 'fear', 'threat', 'fail', 'scandal', 'dead', 'warning']);

function getCategories() {
  return [...new Set(articles.map((a) => a.category))].sort((a, b) => a.localeCompare(b));
}

function getMlStatus() {
  return {
    status: 'fallback',
    ready: false,
    available_models: ['heuristic'],
    bert_ok: false,
    influence_scorer_ok: false,
    categories: getCategories(),
    models_dir: null,
    load_errors: {},
  };
}

function getStats() {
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

function queryArticles({ category, influence, search, limit = 10, offset = 0 } = {}) {
  let rows = articles;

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

function articlesToCsv(rows) {
  const headers = ['title', 'category', 'influence_label', 'influence_score', 'sentiment_polarity', 'word_count', 'source', 'published', 'url'];
  const lines = [headers.join(',')];
  for (const a of rows) {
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

function getAnalytics() {
  const stats = getStats();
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

  const influenceDistribution = [
    { label: 'High', count: stats.high_influence, color: '#4ade80' },
    { label: 'Medium', count: stats.medium_influence, color: '#facc15' },
    { label: 'Low', count: stats.low_influence, color: '#f87171' },
  ];

  const scores = articles.map((a) => a.influence_score);
  const maxScore = Math.max(0.5, ...scores);
  const binCount = 20;
  const binSize = maxScore / binCount;
  const scoreHistogram = Array.from({ length: binCount }, (_, i) => ({
    range: `${(i * binSize).toFixed(2)}`,
    min: Number((i * binSize).toFixed(3)),
    max: Number(((i + 1) * binSize).toFixed(3)),
    count: 0,
  }));
  for (const s of scores) {
    const idx = Math.min(binCount - 1, Math.max(0, Math.floor(s / binSize)));
    scoreHistogram[idx].count += 1;
  }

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
    scoreHistogram,
    avgInfluenceByCategory,
    sentimentScatter,
    wordCountByInfluence,
    heatmap,
    sampleRows,
  };
}

function classifyArticle(title, content) {
  const full = `${title} ${content}`.toLowerCase();
  const tokens = full.replace(/[^a-z\s]/g, ' ').split(/\s+/).filter((w) => w.length > 2);
  const scores = {};
  let total = 0;

  for (const [cat, words] of Object.entries(KEYWORD_CATEGORIES)) {
    let hits = 0.05;
    for (const t of tokens) {
      if (words.includes(t)) hits += 1;
    }
    scores[cat] = hits;
    total += hits;
  }

  const allProbs = Object.fromEntries(
    Object.entries(scores)
      .map(([k, v]) => [k, Number((v / total).toFixed(6))])
      .sort((a, b) => b[1] - a[1]),
  );
  const [category, categoryConf] = Object.entries(allProbs)[0];

  let pos = 0;
  let neg = 0;
  for (const t of tokens) {
    if (POS_WORDS.has(t)) pos += 1;
    if (NEG_WORDS.has(t)) neg += 1;
  }
  const pol = tokens.length ? Number(((pos - neg) / Math.max(pos + neg, 4)).toFixed(4)) : 0;
  const subj = Number(Math.min((pos + neg) / Math.max(tokens.length * 0.15, 1), 0.9).toFixed(4));
  const infScore = Number(Math.min(Math.abs(pol) * 0.35 + subj * 0.25 + Math.min(tokens.length / 400, 0.4), 1).toFixed(4));
  const infLabel = infScore >= 0.66 ? 'High' : infScore >= 0.33 ? 'Medium' : 'Low';

  return {
    category,
    category_conf: categoryConf,
    all_probs: allProbs,
    influence_score: infScore,
    influence_label: infLabel,
    sentiment_pol: pol,
    sentiment_subj: subj,
    word_count: tokens.length,
    model_used: 'heuristic',
    influence_model: 'heuristic',
    note: 'Serverless JS classifier active on Vercel. Run locally with npm start for full PyTorch BERT + XGBoost inference.',
  };
}

function sendJson(res, status, data) {
  res.statusCode = status;
  res.setHeader('Content-Type', 'application/json; charset=utf-8');
  res.end(JSON.stringify(data));
}

async function readJsonBody(req) {
  if (req.body && typeof req.body === 'object') return req.body;
  if (typeof req.body === 'string') return JSON.parse(req.body || '{}');
  return new Promise((resolve, reject) => {
    let raw = '';
    req.on('data', (chunk) => { raw += chunk; });
    req.on('end', () => {
      try {
        resolve(raw ? JSON.parse(raw) : {});
      } catch (err) {
        reject(err);
      }
    });
    req.on('error', reject);
  });
}

export default async function handler(req, res) {
  const url = new URL(req.url || '/', `http://${req.headers?.host || 'localhost'}`);
  const pathname = url.pathname;
  const sp = url.searchParams;

  if (req.method === 'GET' && pathname === '/api/health') {
    return sendJson(res, 200, {
      ok: true,
      timestamp: new Date().toISOString(),
      ml: getMlStatus(),
      dataset_count: articles.length,
    });
  }

  if (req.method === 'GET' && pathname === '/api/stats') {
    return sendJson(res, 200, { ...getStats(), ml: getMlStatus() });
  }

  if (req.method === 'GET' && pathname === '/api/categories') {
    return sendJson(res, 200, { categories: getCategories() });
  }

  if (req.method === 'GET' && pathname === '/api/articles') {
    return sendJson(
      res,
      200,
      queryArticles({
        category: sp.get('category') || undefined,
        influence: sp.get('influence') || undefined,
        search: sp.get('search') || undefined,
        limit: sp.get('limit') ? Number(sp.get('limit')) : 10,
        offset: sp.get('offset') ? Number(sp.get('offset')) : 0,
      }),
    );
  }

  if (req.method === 'GET' && pathname === '/api/articles/export') {
    const category = sp.get('category') || undefined;
    const { articles: rows } = queryArticles({
      category,
      influence: sp.get('influence') || undefined,
      search: sp.get('search') || undefined,
      limit: sp.get('limit') ? Number(sp.get('limit')) : 50,
      offset: 0,
    });
    const safeName = (category || 'All_Categories').replace(/[^a-z0-9_-]/gi, '_');
    res.statusCode = 200;
    res.setHeader('Content-Type', 'text/csv; charset=utf-8');
    res.setHeader('Content-Disposition', `attachment; filename="top_articles_${safeName}.csv"`);
    res.end(articlesToCsv(rows));
    return;
  }

  if (req.method === 'GET' && pathname === '/api/analytics') {
    return sendJson(res, 200, getAnalytics());
  }

  if (req.method === 'GET' && pathname === '/api/model-results') {
    if (!modelResults) {
      return sendJson(res, 404, { error: 'model_results.json not found' });
    }
    return sendJson(res, 200, modelResults);
  }

  if (req.method === 'POST' && pathname === '/api/classify') {
    let body = {};
    try {
      body = await readJsonBody(req);
    } catch {
      return sendJson(res, 400, { error: 'Invalid JSON request body.' });
    }
    const title = String(body?.title || '').trim();
    const content = String(body?.content || '').trim();
    if (!title && !content) {
      return sendJson(res, 400, { error: 'Please provide an article title or content.' });
    }
    const start = Date.now();
    const result = classifyArticle(title, content);
    return sendJson(res, 200, { ...result, latency_ms: Date.now() - start });
  }

  return sendJson(res, 404, { error: 'API endpoint not found' });
}
