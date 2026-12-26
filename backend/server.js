import express from 'express';
import cors from 'cors';
import fs from 'node:fs';
import path from 'node:path';
import { fileURLToPath } from 'node:url';
import {
  loadArticles,
  loadModelResults,
  getStats,
  getCategories,
  queryArticles,
  articlesToCsv,
  getAnalytics,
} from './dataService.js';
import { mlBridge } from './mlBridge.js';

const __filename = fileURLToPath(import.meta.url);
const __dirname = path.dirname(__filename);
const FRONTEND_DIST = path.join(path.dirname(__dirname), 'frontend', 'dist');

const PORT = Number(process.env.PORT) || 3001;
const app = express();

app.use(cors());
app.use(express.json({ limit: '2mb' }));

// Warm up dataset and Python ML worker on boot
loadArticles();
mlBridge.start();

// ── API ROUTES ───────────────────────────────────────────────────────────

app.get('/api/health', (_req, res) => {
  res.json({
    ok: true,
    timestamp: new Date().toISOString(),
    ml: mlBridge.getStatus(),
    dataset_count: loadArticles().length,
  });
});

app.get('/api/stats', (_req, res) => {
  res.json({
    ...getStats(),
    ml: mlBridge.getStatus(),
  });
});

app.get('/api/categories', (_req, res) => {
  res.json({ categories: getCategories() });
});

app.get('/api/articles', (req, res) => {
  const { category, influence, search, limit, offset } = req.query;
  res.json(
    queryArticles({
      category: category ? String(category) : undefined,
      influence: influence ? String(influence) : undefined,
      search: search ? String(search) : undefined,
      limit: limit ? Number(limit) : 10,
      offset: offset ? Number(offset) : 0,
    }),
  );
});

app.get('/api/articles/export', (req, res) => {
  const { category, influence, search, limit } = req.query;
  const { articles } = queryArticles({
    category: category ? String(category) : undefined,
    influence: influence ? String(influence) : undefined,
    search: search ? String(search) : undefined,
    limit: limit ? Number(limit) : 50,
    offset: 0,
  });
  const safeName = (category ? String(category) : 'All_Categories').replace(/[^a-z0-9_-]/gi, '_');
  res.setHeader('Content-Type', 'text/csv; charset=utf-8');
  res.setHeader('Content-Disposition', `attachment; filename="top_articles_${safeName}.csv"`);
  res.send(articlesToCsv(articles));
});

app.get('/api/analytics', (_req, res) => {
  res.json(getAnalytics());
});

app.get('/api/model-results', (_req, res) => {
  const results = loadModelResults();
  if (!results) {
    return res.status(404).json({ error: 'model_results.json not found' });
  }
  return res.json(results);
});

app.post('/api/classify', async (req, res) => {
  const title = String(req.body?.title || '').trim();
  const content = String(req.body?.content || '').trim();
  const model = String(req.body?.model || 'auto').trim();

  if (!title && !content) {
    return res.status(400).json({ error: 'Please provide an article title or content.' });
  }

  try {
    const start = Date.now();
    const result = await mlBridge.predict(title, content, model);
    return res.json({
      ...result,
      latency_ms: Date.now() - start,
    });
  } catch (err) {
    console.error('[server] /api/classify error:', err);
    return res.status(500).json({ error: err.message || 'Classification failed' });
  }
});

// ── STATIC FRONTEND (production build) ───────────────────────────────────
if (fs.existsSync(FRONTEND_DIST)) {
  app.use(express.static(FRONTEND_DIST));
  app.get('*', (req, res) => {
    if (req.path.startsWith('/api/')) {
      return res.status(404).json({ error: 'API endpoint not found' });
    }
    return res.sendFile(path.join(FRONTEND_DIST, 'index.html'));
  });
}

// Graceful shutdown
function shutdown() {
  mlBridge.stop();
  process.exit(0);
}
process.on('SIGINT', shutdown);
process.on('SIGTERM', shutdown);

app.listen(PORT, () => {
  console.log(`[server] NewsIQ Node.js API listening on http://localhost:${PORT}`);
});
