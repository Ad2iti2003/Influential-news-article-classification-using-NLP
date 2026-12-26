import { spawn } from 'node:child_process';
import fs from 'node:fs';
import path from 'node:path';
import readline from 'node:readline';
import { fileURLToPath } from 'node:url';

const __filename = fileURLToPath(import.meta.url);
const __dirname = path.dirname(__filename);
const PROJECT_ROOT = path.dirname(__dirname);

function findPythonBin() {
  if (process.env.PYTHON_BIN) return process.env.PYTHON_BIN;
  const winVenv = path.join(PROJECT_ROOT, '.venv', 'Scripts', 'python.exe');
  if (fs.existsSync(winVenv)) return winVenv;
  const posixVenv = path.join(PROJECT_ROOT, '.venv', 'bin', 'python');
  if (fs.existsSync(posixVenv)) return posixVenv;
  return process.platform === 'win32' ? 'python' : 'python3';
}

const KEYWORD_CATEGORIES = {
  sports: ['game', 'nba', 'nfl', 'playoff', 'match', 'score', 'team', 'player', 'goal', 'victory', 'championship', 'coach', 'tournament', 'finals', 'win'],
  technology: ['ai', 'chip', 'apple', 'google', 'software', 'tech', 'app', 'computer', 'cloud', 'model', 'startup', 'cyber', 'smartphone', 'macbook', 'robot'],
  business: ['market', 'stock', 'fed', 'rate', 'company', 'revenue', 'investor', 'bank', 'earnings', 'profit', 'startup', 'ceo', 'ipo', 'trade', 'dollar'],
  Economy: ['inflation', 'gdp', 'recession', 'economy', 'economic', 'interest', 'fiscal', 'jobs', 'unemployment', 'tariff', 'monetary'],
  health: ['health', 'disease', 'clinical', 'patient', 'doctor', 'hospital', 'vaccine', 'treatment', 'cancer', 'alzheimer', 'medical', 'therapy', 'drug'],
  science: ['research', 'scientist', 'study', 'discovery', 'physics', 'biology', 'quantum', 'lab', 'experiment', 'university'],
  space: ['nasa', 'mars', 'moon', 'space', 'rocket', 'orbit', 'satellite', 'telescope', 'astronaut', 'spacex'],
  Politics: ['senate', 'president', 'election', 'government', 'vote', 'congress', 'bill', 'policy', 'minister', 'parliament'],
  entertainment: ['movie', 'film', 'actor', 'music', 'album', 'concert', 'netflix', 'show', 'series', 'award', 'celebrity'],
  environment: ['climate', 'carbon', 'emissions', 'solar', 'wildfire', 'ocean', 'forest', 'weather', 'renewable'],
  Education: ['school', 'college', 'student', 'teacher', 'university', 'curriculum', 'exam', 'education'],
  travel: ['flight', 'airline', 'hotel', 'tourism', 'travel', 'airport', 'destination', 'visa'],
  Food: ['restaurant', 'chef', 'recipe', 'food', 'cuisine', 'coffee', 'dining', 'diet'],
  world: ['global', 'international', 'nation', 'treaty', 'summit', 'border', 'diplomatic', 'foreign'],
};

const POS_WORDS = new Set(['surge', 'breakthrough', 'win', 'victory', 'gain', 'growth', 'record', 'success', 'positive', 'advance', 'outperform', 'boost', 'best', 'rally', 'improve', 'effective']);
const NEG_WORDS = new Set(['crash', 'loss', 'crisis', 'collapse', 'decline', 'drop', 'fall', 'attack', 'war', 'risk', 'fear', 'threat', 'fail', 'scandal', 'dead', 'warning']);

function heuristicPredict(title, content) {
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
  };
}

class MLBridge {
  constructor() {
    this.proc = null;
    this.ready = false;
    this.status = 'starting';
    this.meta = {
      available_models: [],
      bert_ok: false,
      influence_scorer_ok: false,
      categories: [],
      models_dir: null,
      load_errors: {},
    };
    this.pending = new Map();
    this.nextId = 1;
  }

  start() {
    if (this.proc) return;
    const pythonBin = findPythonBin();
    const workerScript = path.join(__dirname, 'ml_worker.py');

    console.log(`[mlBridge] Starting Python ML worker: ${pythonBin}`);
    this.status = 'loading';

    this.proc = spawn(pythonBin, [workerScript], {
      cwd: PROJECT_ROOT,
      env: { ...process.env, PYTHONUNBUFFERED: '1' },
      stdio: ['pipe', 'pipe', 'pipe'],
    });

    const rl = readline.createInterface({ input: this.proc.stdout });

    rl.on('line', (line) => {
      const trimmed = line.trim();
      if (!trimmed) return;
      try {
        const msg = JSON.parse(trimmed);
        if (msg.type === 'ready') {
          this.ready = true;
          this.status = 'ready';
          this.meta = {
            available_models: msg.available_models || [],
            bert_ok: Boolean(msg.bert_ok),
            influence_scorer_ok: Boolean(msg.influence_scorer_ok),
            categories: msg.categories || [],
            models_dir: msg.models_dir || null,
            load_errors: msg.load_errors || {},
          };
          console.log('[mlBridge] ML worker ready:', this.meta.available_models);
          return;
        }
        if (msg.id && this.pending.has(msg.id)) {
          const { resolve, reject, timer } = this.pending.get(msg.id);
          clearTimeout(timer);
          this.pending.delete(msg.id);
          if (msg.ok) resolve(msg.result);
          else reject(new Error(msg.error || 'ML worker error'));
        }
      } catch (err) {
        console.warn('[mlBridge] Non-JSON stdout:', trimmed);
      }
    });

    this.proc.stderr.on('data', (chunk) => {
      process.stderr.write(chunk);
    });

    this.proc.on('error', (err) => {
      console.error('[mlBridge] Failed to spawn Python worker:', err.message);
      this.ready = false;
      this.status = 'fallback';
      this.proc = null;
      this.flushPending(err);
    });

    this.proc.on('close', (code) => {
      console.warn(`[mlBridge] Python worker exited with code ${code}`);
      this.ready = false;
      if (this.status !== 'stopping') this.status = 'fallback';
      this.proc = null;
      this.flushPending(new Error(`ML worker exited (${code})`));
    });
  }

  flushPending(err) {
    for (const [, p] of this.pending.entries()) {
      clearTimeout(p.timer);
      p.reject(err);
    }
    this.pending.clear();
  }

  stop() {
    this.status = 'stopping';
    if (this.proc) {
      this.proc.kill();
      this.proc = null;
    }
  }

  getStatus() {
    return {
      status: this.status,
      ready: this.ready,
      ...this.meta,
    };
  }

  async predict(title, content, model = 'auto') {
    if (!this.ready || !this.proc) {
      return {
        ...heuristicPredict(title, content),
        note: this.status === 'loading'
          ? 'ML models are still warming up — returned instant JS heuristic preview.'
          : 'Python ML worker unavailable — returned JS heuristic classification.',
      };
    }

    const id = this.nextId++;
    return new Promise((resolve, reject) => {
      const timer = setTimeout(() => {
        this.pending.delete(id);
        reject(new Error('Prediction timed out after 30s'));
      }, 30000);

      this.pending.set(id, { resolve, reject, timer });
      this.proc.stdin.write(`${JSON.stringify({ id, action: 'predict', title, content, model })}\n`);
    }).catch((err) => {
      console.warn('[mlBridge] Falling back to heuristic:', err.message);
      return {
        ...heuristicPredict(title, content),
        note: `Fallback used: ${err.message}`,
      };
    });
  }
}

export const mlBridge = new MLBridge();
