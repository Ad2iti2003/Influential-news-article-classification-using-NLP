import React, { useEffect, useState } from 'react';
import { api } from './api.js';
import Sidebar from './components/Sidebar.jsx';
import Home from './pages/Home.jsx';
import Classify from './pages/Classify.jsx';
import Ranking from './pages/Ranking.jsx';
import Analytics from './pages/Analytics.jsx';
import About from './pages/About.jsx';

export default function App() {
  const [page, setPage] = useState('home');
  const [health, setHealth] = useState(null);
  const [mobileMenuOpen, setMobileMenuOpen] = useState(false);

  useEffect(() => {
    let active = true;
    const poll = async () => {
      try {
        const data = await api.health();
        if (active) setHealth(data);
      } catch {
        if (active) setHealth(null);
      }
    };
    poll();
    // Poll while ML worker is warming up so sidebar indicator turns green automatically
    const timer = setInterval(poll, 5000);
    return () => {
      active = false;
      clearInterval(timer);
    };
  }, []);

  const renderPage = () => {
    switch (page) {
      case 'classify':
        return <Classify health={health} />;
      case 'ranking':
        return <Ranking />;
      case 'analytics':
        return <Analytics />;
      case 'about':
        return <About health={health} />;
      case 'home':
      default:
        return <Home onNavigate={setPage} health={health} />;
    }
  };

  return (
    <div className="app-shell">
      <Sidebar
        activePage={page}
        onNavigate={setPage}
        health={health}
        isOpen={mobileMenuOpen}
        onToggle={() => setMobileMenuOpen((v) => !v)}
      />
      <main className="main-content">{renderPage()}</main>
    </div>
  );
}
