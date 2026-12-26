const BASE = '/api';

async function request(path, options = {}) {
  const res = await fetch(`${BASE}${path}`, {
    headers: { 'Content-Type': 'application/json', ...(options.headers || {}) },
    ...options,
  });
  if (!res.ok) {
    let message = `Request failed (${res.status})`;
    try {
      const body = await res.json();
      if (body?.error) message = body.error;
    } catch {
      // ignore non-JSON error bodies
    }
    throw new Error(message);
  }
  return res.json();
}

export const api = {
  health: () => request('/health'),
  stats: () => request('/stats'),
  categories: () => request('/categories'),
  articles: (params = {}) => {
    const qs = new URLSearchParams();
    Object.entries(params).forEach(([k, v]) => {
      if (v !== undefined && v !== null && v !== '') qs.set(k, String(v));
    });
    return request(`/articles?${qs.toString()}`);
  },
  exportUrl: (params = {}) => {
    const qs = new URLSearchParams();
    Object.entries(params).forEach(([k, v]) => {
      if (v !== undefined && v !== null && v !== '') qs.set(k, String(v));
    });
    return `${BASE}/articles/export?${qs.toString()}`;
  },
  analytics: () => request('/analytics'),
  modelResults: () => request('/model-results'),
  classify: (payload) =>
    request('/classify', {
      method: 'POST',
      body: JSON.stringify(payload),
    }),
};

export const CATEGORY_EMOJI = {
  sports: '⚽',
  technology: '💻',
  business: '💼',
  economy: '📈',
  education: '🎓',
  entertainment: '🎬',
  environment: '🌿',
  food: '🍽️',
  health: '🏥',
  politics: '🏛️',
  science: '🔬',
  space: '🚀',
  travel: '✈️',
  world: '🌍',
};

export function getCategoryEmoji(cat) {
  return CATEGORY_EMOJI[String(cat || '').toLowerCase()] || '📰';
}

export function getInfluenceColor(label) {
  if (label === 'High') return '#4ade80';
  if (label === 'Medium') return '#facc15';
  return '#f87171';
}

export function getInfluenceEmoji(label) {
  if (label === 'High') return '🔥';
  if (label === 'Medium') return '⚡';
  return '💤';
}
