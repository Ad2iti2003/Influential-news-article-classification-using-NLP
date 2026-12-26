# Influential News Article Classification & Ranking System

Full-stack NLP application powered by **React (Vite)** in the frontend, **Node.js (Express)** in the backend, and a persistent **Python ML worker** serving the trained **BERT (`bert-base-uncased`)**, **XGBoost**, **Logistic Regression**, **Random Forest**, and **XGBoost Influence Scorer** models.

## Project Structure

```text
├── frontend/               # React 18 + Vite + Recharts UI
│   └── src/
│       ├── api.js
│       ├── components/     # Sidebar, animated SVG InfluenceGauge
│       └── pages/          # Home, Classify, Ranking, Analytics, About
├── backend/                # Node.js + Express REST API
│   ├── server.js           # API routes + serves frontend/dist in production
│   ├── dataService.js      # CSV dataset loading, filtering, export, analytics
│   ├── mlBridge.js         # Persistent stdin/stdout JSON bridge (+ JS fallback)
│   └── ml_worker.py        # Warm Python worker loading BERT & scikit-learn/XGBoost models
├── streamlit_app/          # Legacy Streamlit app (houses trained models/ & data/)
└── package.json            # Convenience root scripts
```

## API Endpoints

| Method | Path | Description |
|--------|------|-------------|
| `GET` | `/api/health` | Server health & live ML worker status |
| `GET` | `/api/stats` | Dataset & model KPI summary |
| `GET` | `/api/categories` | Sorted list of dataset categories |
| `GET` | `/api/articles` | Search, filter (`category`, `influence`), sort, and paginate ranked articles |
| `GET` | `/api/articles/export` | Download filtered rankings as CSV |
| `GET` | `/api/analytics` | Pre-aggregated chart data, sentiment scatter, word count stats, heatmap |
| `GET` | `/api/model-results` | Saved model evaluation metrics (`model_results.json`) |
| `POST` | `/api/classify` | Classify `{ title, content, model }` (`auto`, `bert`, `logistic_regression`, `random_forest`, `xgboost`) |

## Running the Project

### Option 1: Production Build (Single Port — Recommended)

```powershell
npm --prefix backend install
npm --prefix frontend install
npm run build
npm start
```

Open **http://localhost:3001**.

### Option 2: Development Mode (Hot Reload)

Run in two terminals:

```powershell
# Terminal 1 — Node.js Express API (http://localhost:3001)
npm run dev:backend

# Terminal 2 — React Vite Dev Server (http://localhost:5173, proxies /api to :3001)
npm run dev:frontend
```

> The backend automatically resolves the trained models from `streamlit_app/models/models/` and the dataset from `streamlit_app/data/processed/articles_cleaned.csv`. You can override paths via `MODELS_DIR`, `DATA_PATH`, `RESULTS_PATH`, `PYTHON_BIN`, and `PORT` environment variables.
