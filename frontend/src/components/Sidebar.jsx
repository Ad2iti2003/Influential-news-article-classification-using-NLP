import React from 'react';
import { Home, Search, Trophy, BarChart3, Info, Cpu, Zap, Database, Menu, X } from 'lucide-react';

const NAV_ITEMS = [
  { id: 'home', label: 'Home', icon: Home },
  { id: 'classify', label: 'Classify Article', icon: Search },
  { id: 'ranking', label: 'Top Articles', icon: Trophy },
  { id: 'analytics', label: 'Analytics', icon: BarChart3 },
  { id: 'about', label: 'About', icon: Info },
];

export default function Sidebar({ activePage, onNavigate, health, isOpen, onToggle }) {
  const ml = health?.ml;
  const statusClass = !health
    ? 'offline'
    : ml?.status === 'ready'
      ? 'ready'
      : ml?.status === 'loading'
        ? 'loading'
        : 'fallback';

  const statusText = !health
    ? 'API offline'
    : ml?.status === 'ready'
      ? ml.bert_ok
        ? 'BERT + XGBoost ready'
        : `${ml.available_models?.length || 0} ML models ready`
      : ml?.status === 'loading'
        ? 'Warming up ML models…'
        : 'Heuristic fallback mode';

  return (
    <>
      <div className="mobile-topbar">
        <span style={{ fontFamily: 'var(--font-display)', fontWeight: 900, fontSize: '1.1rem' }}>
          News<span style={{ color: 'var(--accent)' }}>IQ</span>
        </span>
        <button
          className="btn-secondary"
          style={{ padding: '0.4rem 0.6rem' }}
          onClick={onToggle}
          aria-label="Toggle navigation"
        >
          {isOpen ? <X size={18} /> : <Menu size={18} />}
        </button>
      </div>

      {isOpen && <div className="sidebar-backdrop" onClick={onToggle} />}

      <aside className={`sidebar ${isOpen ? 'open' : ''}`}>
        <div className="sidebar-brand">
          <div className="sidebar-kicker">NewsIQ · v2.0</div>
          <h1 className="sidebar-title">
            Influential News<br />
            Classifier &amp; Ranking
          </h1>
          <div className="sidebar-authors">
            made by Aditi
          </div>
        </div>

        <nav className="sidebar-nav" aria-label="Primary navigation">
          {NAV_ITEMS.map(({ id, label, icon: Icon }) => (
            <button
              key={id}
              className={`nav-item ${activePage === id ? 'active' : ''}`}
              onClick={() => {
                onNavigate(id);
                if (isOpen) onToggle();
              }}
            >
              <Icon size={16} />
              <span>{label}</span>
            </button>
          ))}
        </nav>

        <div className="sidebar-footer">
          <div className="sidebar-footer-title">POWERED BY</div>
          <div className="sidebar-stack-item">
            <Cpu size={13} color="#e8c547" />
            <span>React + Node.js / Express</span>
          </div>
          <div className="sidebar-stack-item">
            <Zap size={13} color="#ff6b35" />
            <span>BERT &amp; XGBoost Scorer</span>
          </div>
          <div className="sidebar-stack-item">
            <Database size={13} color="#4ade80" />
            <span>Google News + GDELT</span>
          </div>

          <div className="status-pill" title="Live ML worker status">
            <span className={`status-dot ${statusClass}`} />
            <span style={{ overflow: 'hidden', textOverflow: 'ellipsis', whiteSpace: 'nowrap' }}>
              {statusText}
            </span>
          </div>
        </div>
      </aside>
    </>
  );
}
