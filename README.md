# MAIS — Multimodal Agentic Investment System

A production-grade multi-agent AI system that analyzes stocks using 5 specialized agents, multi-round structured debate, ML ensemble predictions, dual RL validation (PPO + GRPO), Monte Carlo simulation, and full analytics dashboards.

## Architecture Overview

```
┌─────────────────────────────────────────────────────────────────┐
│                      Frontend (Next.js 15)                       │
│   Home · Analysis · Dashboard · Analytics · Training · Reports  │
│                    http://localhost:3000                          │
├─────────────────────────────────────────────────────────────────┤
│                      Backend (FastAPI)                           │
│                    http://localhost:8000                          │
├────────────┬───────────┬───────────┬───────────┬────────────────┤
│  5 AI      │  4-Round  │  ML       │  Dual RL  │  Monte Carlo   │
│  Agents    │  Debate   │  Ensemble │  PPO+GRPO │  Simulation    │
├────────────┴───────────┴───────────┴───────────┴────────────────┤
│  Analytics: EDA · Feature Importance · Sector/Geo Returns       │
├─────────────────────────────────────────────────────────────────┤
│  Data: yfinance · SEC EDGAR · Finnhub · GDELT · StockTwits      │
│  LLM:  Claude (primary) → Gemini → Ollama (fallback chain)      │
└─────────────────────────────────────────────────────────────────┘
```

## What Each Component Does

| Component | Description |
|-----------|-------------|
| **5 AI Agents** | Trend, Sentiment, Risk, Fundamentals, Technical — each fetches real data and analyzes independently via LLM |
| **Debate Engine** | 4 rounds of structured argument between agents to reach consensus (mirrors GIC's Virtual Investment Committee architecture) |
| **ML Ensemble** | 5 models (LSTM, Transformer, XGBoost, RandomForest, Prophet) predict price direction with learned ensemble weights |
| **PPO Validator** | Proximal Policy Optimization agent paper-trades the recommendation to validate it on historical data |
| **GRPO Validator** | Group Relative Policy Optimization (DeepSeek, 2024) — backup RL agent; eliminates the value network, more stable on short series |
| **Monte Carlo Simulation** | Pure GBM simulation — 1,000+ paths, percentile bands (P5/P25/P50/P75/P95), VaR 95/99, Expected Shortfall, probability of gain |
| **Analytics Dashboard** | EDA reports, feature importance, sector/geographic returns, correlation heatmap, multi-ticker comparison |
| **Report Generator** | Decision reports with 9 matplotlib charts — no browser dependency, fully headless |

---

## Prerequisites

- **Python 3.11+** (3.12 or 3.13 work fine)
- **Node.js 18+** (for the frontend)
- **Anthropic API key** — get one at [console.anthropic.com](https://console.anthropic.com)

Optional (not required):
- PostgreSQL, Redis, Qdrant — the system works without them using in-memory fallbacks
- Docker — only needed if you want to run the optional databases

---

## Quick Start

### 1. Create a virtual environment

```bash
# From the mais/ directory
python -m venv .venv

# Activate it
# Windows:
.venv\Scripts\activate
# macOS/Linux:
source .venv/bin/activate
```

### 2. Install Python dependencies

```bash
pip install -e .
```

This installs all dependencies from `pyproject.toml` (~40 packages including PyTorch, scikit-learn, etc.). Takes 2-5 minutes on first install.

### 3. Create your `.env` file

```bash
cp .env.example .env
```

Edit `.env` and add your Anthropic API key:

```env
ANTHROPIC_API_KEY=sk-ant-your-key-here
```

**Important**: Comment out or leave blank the database URLs if you're not running Docker:

```env
# DATABASE_URL=postgresql+asyncpg://mais:mais_secret@localhost:5432/mais
# REDIS_URL=redis://localhost:6379/0
# QDRANT_URL=http://localhost:6333
```

All other API keys are optional. The free data sources (yfinance, SEC EDGAR, GDELT, StockTwits, World Bank) work without any keys.

### 4. Install frontend dependencies

```bash
cd frontend
npm install
cd ..
```

### 5. Start the backend

```bash
# From the mais/ directory
python -m uvicorn src.api.main:app --reload --port 8000
```

You should see:
```
INFO:     MAIS API starting up...
INFO:     Application startup complete.
INFO:     Uvicorn running on http://127.0.0.1:8000
```

### 6. Start the frontend (in a separate terminal)

```bash
cd frontend
npm run dev
```

You should see:
```
▲ Next.js 15.x
- Local: http://localhost:3000
✓ Ready
```

### 7. Open the app

Go to **http://localhost:3000** in your browser.

---

## Using the App

### Home Page — Full Analysis

1. Type a stock ticker (e.g. `AAPL`, `NVDA`, `TSLA`) and click **Analyze**
2. The full pipeline runs with real-time WebSocket progress updates:
   - 5 agents fetch data and analyze in parallel
   - Agents debate across 4 rounds
   - ML ensemble predicts price direction (auto-trains on first run)
   - PPO or GRPO RL agent validates the recommendation (auto-trains on first run)
3. Results show agent reasoning, full debate transcript, ML predictions, and RL validation

### Dashboard

Live overview of market activity: ticker strip (SPY, QQQ, AAPL, NVDA, BTC, VIX), sector returns chart, geographic returns map, multi-ticker performance comparison, and correlation heatmap.

### Analytics

Deep per-ticker analysis:
- **EDA** — return distribution, autocorrelation, volatility regime detection, price series
- **Feature Importance** — top return drivers by statistical correlation across 50+ engineered features
- **Summary** — comprehensive risk/return metrics, sector classification, current price

### Monte Carlo Simulation

Stochastic future price projection using pure Geometric Brownian Motion — no ML involved.

1. Go to **Training** and run a Monte Carlo simulation for any ticker
2. Parameters: forecast horizon (1–252 days), number of paths (100–10,000), historical calibration window
3. Output includes:
   - **Percentile bands**: P5, P25, P50 (median), P75, P95 fan chart with 20 sample paths
   - **Risk metrics**: VaR 95, VaR 99, Expected Shortfall (CVaR)
   - **Probability of gain** at the forecast horizon
   - Results saved to `data/monte_carlo/<TICKER>_<timestamp>.json`

The GBM model calibrates daily drift (μ) and volatility (σ) from historical log returns, then simulates forward:

```
S(t+1) = S(t) × exp((μ − ½σ²)Δt + σ√Δt · Z),   Z ~ N(0,1)
```

### Paper Trading

Test a specific investment hypothesis. Enter a ticker, choose BUY/SELL/HOLD and a confidence level. The RL agent trains on historical data and simulates trades forward, reporting Sharpe ratio, drawdown, and win rate.

### Training

Manually train or retrain ML and RL models for a ticker. View trained models, ensemble weights, accuracy statistics, and run Monte Carlo simulations.

### Risk

Assess risk profiles for a ticker, run stress tests (market crash, rate hike, sector rotation, liquidity crisis), and view the full audit trail.

### Decision Reports

Generate decision reports for any completed analysis. Reports include 9 charts rendered with matplotlib (fully headless — no browser required):

| Chart | Description |
|-------|-------------|
| Price + Decision Markers | OHLCV price series with BUY/SELL/HOLD annotations |
| Equity Curve | Hypothetical portfolio value over the backtest window |
| Drawdown | Rolling maximum drawdown |
| Returns Distribution | Histogram of daily returns with normal fit |
| Volatility Regime | Rolling volatility with regime coloring |
| Agent Agreement | Radar chart of 5-agent consensus scores |
| Model Predictions | ML ensemble output with per-model confidence |
| Risk Radar | Polar chart of risk dimensions |
| Counterfactual Sensitivity | What-if scenario impact on the recommendation |

---

## First Run Timing

On the **first analysis** for a new ticker, the system auto-trains ML and RL models. Expect:

| Stage | First Run (CPU) | Subsequent Runs |
|-------|----------------|-----------------|
| Agent analysis (5 parallel) | 15–30s | 15–30s |
| Debate (4 rounds) | 30–60s | 30–60s |
| ML training (5 models) | 5–20 min | 1–3s (cached) |
| RL training (PPO/GRPO, 500K steps) | 10–30 min | 1–3s (cached) |
| Monte Carlo (1,000 paths, 30 days) | < 1s | < 1s |
| **Total** | **~20–55 min** | **~1–2 min** |

Trained models are saved to `models/<TICKER>/` and reused on subsequent runs.

To speed up the first run, reduce training parameters in `config/ml_models.yaml` and `config/rl_config.yaml` (e.g. lower epochs, fewer timesteps).

If you have a CUDA GPU, set `device: "cuda"` in `config/settings.py` for dramatically faster ML/RL training.

---

## API Documentation

With the backend running, visit:

- **Swagger UI**: http://localhost:8000/docs
- **ReDoc**: http://localhost:8000/redoc
- **Health check**: http://localhost:8000/health

Key endpoint groups:

| Prefix | Purpose |
|--------|---------|
| `POST /api/v1/analyze` | Start a full analysis pipeline |
| `GET /api/v1/tasks/{id}` | Poll task status |
| `WS /api/v1/ws/{id}` | Real-time progress via WebSocket |
| `GET /api/v1/analytics/{ticker}/eda` | Full EDA report |
| `GET /api/v1/analytics/{ticker}/features` | Top return drivers |
| `GET /api/v1/analytics/market/heatmap` | Correlation matrix |
| `GET /api/v1/analytics/market/live-tickers` | Live price strip |
| `GET /api/v1/analytics/sectors/returns` | Sector ETF performance |
| `POST /api/v1/training/monte-carlo/{ticker}` | Run Monte Carlo simulation |
| `GET /api/v1/training/monte-carlo/{ticker}/latest` | Fetch latest MC result |
| `POST /api/v1/reports/{task_id}/generate` | Generate decision report |

API authentication is **disabled** in development (when `MAIS_API_KEY` is not set in `.env`). To enable it:

```env
MAIS_API_KEY=your-secret-key
```

Then include `X-API-Key: your-secret-key` in all API requests.

---

## Project Structure

```
mais/
├── config/                  # YAML configs and settings
│   ├── settings.py          # Pydantic settings (loaded from .env)
│   ├── agents.yaml          # Agent and debate configuration
│   ├── ml_models.yaml       # ML hyperparameters
│   ├── rl_config.yaml       # RL training configuration
│   └── data_sources.yaml    # Data source config
├── frontend/                # Next.js 15 + React 19 + Tailwind
│   ├── src/app/             # Pages (home, analysis, dashboard, analytics, training, reports)
│   ├── src/components/      # Reusable React components
│   └── src/lib/api.ts       # API client and TypeScript types
├── src/                     # Python backend
│   ├── agents/              # 5 financial analysis agents + tools
│   ├── analytics/           # EDA, feature importance, investment returns, sector/geo
│   ├── api/                 # FastAPI routes and middleware
│   ├── core/                # Error sanitizer, market data cache, shared utilities
│   ├── data/                # Data source manager, pipeline, schemas, caching
│   ├── db/                  # Database models (optional)
│   ├── debate/              # Multi-round debate engine + consensus builder
│   ├── llm/                 # LLM providers (Claude → Gemini → Ollama fallback chain)
│   ├── ml/                  # ML models (LSTM, Transformer, XGBoost, RandomForest, Prophet)
│   ├── orchestrator/        # Pipeline orchestrator + task manager (WebSocket pub/sub)
│   ├── reports/             # Report generator + matplotlib chart engine (9 charts, headless)
│   ├── rl/                  # PPO agent, GRPO agent, environment, validator, paper portfolio
│   ├── simulation/          # Monte Carlo GBM engine
│   └── tasks/               # Analysis task definitions
├── data/
│   └── monte_carlo/         # Saved Monte Carlo results (JSON, created at runtime)
├── models/                  # Saved ML/RL models (created at runtime)
├── tests/                   # Test suite
├── .env.example             # Environment variable template
├── pyproject.toml           # Python dependencies
└── docker-compose.yml       # Optional: PostgreSQL, Redis, Qdrant
```

---

## Optional: Running with Docker Databases

If you want persistent storage (PostgreSQL), caching (Redis), or vector search (Qdrant):

```bash
docker-compose up -d
```

Then uncomment the database URLs in your `.env`:

```env
DATABASE_URL=postgresql+asyncpg://mais:mais_secret@localhost:5432/mais
REDIS_URL=redis://localhost:6379/0
QDRANT_URL=http://localhost:6333
```

The system works perfectly fine without these — all state stays in-memory.

---

## Optional API Keys

Add any of these to `.env` for additional data sources:

| Key | Source | Purpose |
|-----|--------|---------|
| `GOOGLE_API_KEY` | Google Gemini | LLM fallback provider |
| `NEWSAPI_KEY` | NewsAPI | News articles |
| `FINNHUB_API_KEY` | Finnhub | Market data + news |
| `REDDIT_CLIENT_ID` / `REDDIT_CLIENT_SECRET` | Reddit | Social sentiment |
| `FRED_API_KEY` | FRED | Economic indicators |
| `ALPHA_VANTAGE_API_KEY` | Alpha Vantage | Market data |

None of these are required. The system uses free sources (yfinance, SEC EDGAR, GDELT, StockTwits, World Bank) by default.

---

## Troubleshooting

| Problem | Solution |
|---------|----------|
| `ANTHROPIC_API_KEY` error on startup | Make sure `.env` exists and has a valid key with remaining credits |
| Database connection errors | Comment out `DATABASE_URL`, `REDIS_URL`, `QDRANT_URL` in `.env` |
| Port 8000 already in use | Kill the existing process or use `--port 8001` |
| Port 3000 already in use | The frontend will auto-detect and use 3001 |
| ML training is slow | Reduce epochs in `config/ml_models.yaml`, reduce `total_timesteps` in `config/rl_config.yaml` |
| `Module not found` errors | Make sure you ran `pip install -e .` from the `mais/` directory |
| Frontend can't reach API | Make sure backend is running on port 8000 before starting frontend |
| Analysis hangs after debate | Restart the backend — a new Anthropic API key requires a full backend restart to load |
| Live ticker strip is slow | First load fetches 9 symbols in parallel with an 8-second cap; subsequent loads hit the 5-minute cache |
