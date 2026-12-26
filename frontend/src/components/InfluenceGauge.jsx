import React from 'react';
import { getInfluenceColor } from '../api.js';

export default function InfluenceGauge({ score = 0, label = 'Low' }) {
  const pct = Math.max(0, Math.min(100, score * 100));
  const color = getInfluenceColor(label);

  const radius = 84;
  const cx = 110;
  const cy = 104;
  const circumference = Math.PI * radius;
  const dashOffset = circumference * (1 - pct / 100);

  return (
    <div style={{ display: 'flex', flexDirection: 'column', alignItems: 'center' }}>
      <svg viewBox="0 0 220 128" style={{ width: '100%', maxWidth: 280, overflow: 'visible' }}>
        {/* Background track */}
        <path
          d={`M ${cx - radius} ${cy} A ${radius} ${radius} 0 0 1 ${cx + radius} ${cy}`}
          fill="none"
          stroke="#222"
          strokeWidth="16"
          strokeLinecap="round"
        />
        {/* Active arc */}
        <path
          d={`M ${cx - radius} ${cy} A ${radius} ${radius} 0 0 1 ${cx + radius} ${cy}`}
          fill="none"
          stroke={color}
          strokeWidth="16"
          strokeLinecap="round"
          strokeDasharray={circumference}
          strokeDashoffset={dashOffset}
          style={{ transition: 'stroke-dashoffset 0.7s cubic-bezier(0.22, 1, 0.36, 1), stroke 0.3s ease' }}
        />
        {/* Numeric score */}
        <text
          x={cx}
          y={cy - 18}
          textAnchor="middle"
          fill={color}
          fontFamily="IBM Plex Mono, monospace"
          fontSize="30"
          fontWeight="600"
        >
          {pct.toFixed(1)}%
        </text>
        <text
          x={cx}
          y={cy + 4}
          textAnchor="middle"
          fill="#7a7a7a"
          fontFamily="IBM Plex Mono, monospace"
          fontSize="10"
          letterSpacing="1.6"
        >
          INFLUENCE SCORE
        </text>
        {/* Min/max ticks */}
        <text x={cx - radius} y={cy + 20} textAnchor="middle" fill="#555" fontFamily="IBM Plex Mono, monospace" fontSize="9">
          0
        </text>
        <text x={cx} y={cy - radius - 8} textAnchor="middle" fill="#555" fontFamily="IBM Plex Mono, monospace" fontSize="9">
          50
        </text>
        <text x={cx + radius} y={cy + 20} textAnchor="middle" fill="#555" fontFamily="IBM Plex Mono, monospace" fontSize="9">
          100
        </text>
      </svg>
    </div>
  );
}
