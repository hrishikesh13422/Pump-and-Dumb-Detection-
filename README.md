# Crypto Pump Detection & Early Warning System v2

An ML-powered system that detects and predicts **cryptocurrency pump-and-dump schemes**. Trained on **1,160 real Telegram pump events** across **95 channels** and **221 currencies**, it engineers 45 structural features from OHLCV market data, computes a novel **Pump Difficulty Index (PDI)**, classifies pump windows with Random Forest / Gradient Boosting, and raises **early-warning alerts ~18.6 hours before a pump** — all visualized in a React dashboard and an auto-generated HTML research report.

## Key Results (Real Dataset)

| Metric | Value |
|--------|-------|
| CV F1 (All Structural features) | **0.7639** (+33.08% vs baseline) |
| Structural features | 45 (from OHLCV only) |
| PDI range | [0.216, 0.930] |
| Early-warning detection rate | 20.21% |
| Mean lead time before pump | **18.65 hours** |

---

## Features

- **Real Pump Dataset** — 1,160 labeled Telegram pump events (2019+) with channel, currency, exchange, and outcome
- **Event Analytics** — channel/currency profiling, temporal patterns, coordinated-event detection
- **Risk Scoring** — channel risk (frequency, success rate, recency with 90-day half-life decay, target diversity) and currency vulnerability scores
- **45 Structural Features** — liquidity (Amihud illiquidity, bid-ask spread proxy), volatility (Garman-Klass, Parkinson), spike (Kyle's lambda, price acceleration), microstructure (VPIN proxy, Roll spread estimator) over rolling windows of 5/10/20/50
- **Pump Difficulty Index (PDI)** — weighted composite of liquidity (30%), volatility (25%), spike (25%), and microstructure (20%) components, with risk-level bands
- **ML Classification** — Random Forest + Gradient Boosting on temporally split data (no lookahead leakage), with cross-validated ablation study per feature group
- **Early Warning System** — PDI velocity + volume signals over 6/12/24/48h windows → LOW/ELEVATED/HIGH/CRITICAL alerts, backtested against real pump timestamps for detection rate, lead time, and false-positive rate
- **Explainability** — feature importance ranking from the trained model
- **React Dashboard** — interactive charts (Recharts) served by Vite
- **HTML Research Report** — dark-themed report auto-generated every run

---

## Tech Stack

| Layer | Technology |
|-------|-----------|
| Pipeline | Python 3, pandas, NumPy |
| ML | scikit-learn (RandomForest, GradientBoosting), SciPy |
| Feature Engineering | Custom OHLCV structural features (rolling windows) |
| Dashboard | React 18 + Vite + Recharts |
| Report | Auto-generated standalone HTML |

---

## Quick Start

### Step 1: Run the Python backend (full pipeline)

```bash
pip install -r requirements.txt
python main.py
```

### Step 2: Run the React dashboard

```bash
cd dashboard
npm install
npm run dev
```

Browser opens at http://localhost:3000 — the pipeline auto-copies `dashboard_data.json` into `dashboard/public/` so the app picks up fresh results.

### Custom dataset

```bash
python main.py --data path/to/your_file.csv
```

Your CSV must have the columns: `Date, Channel, Currency, Exchange, success, pump_date`

---

## Pipeline (11 Phases)

Running `python main.py` executes the full research pipeline:

| Phase | What happens |
|-------|--------------|
| 1. Load Data | Parse the pump-event CSV (encoding-tolerant), normalize columns |
| 2. Event Analytics | Summary stats, channel/currency profiles, temporal trends, coordination detection |
| 3. Risk Scoring | Channel risk scores + currency vulnerability scores (weighted: frequency 40%, success 30%, recency 20%, diversity 10%) |
| 4. OHLCV Generation | Generate matched hourly OHLCV series around real pump timestamps for the top pumped currencies |
| 5. Feature Engineering | Compute 45 structural features per currency over rolling windows |
| 6. PDI | Pump Difficulty Index — composite manipulation-susceptibility score per timestamp |
| 7. Mixed Dataset | Label pump windows (24h) vs normal periods with a 6h buffer, 3:1 negative ratio |
| 8. ML Classification | Temporal train/val/test split → RF + GB training, evaluation, ablation study |
| 9. Early Warning | Rolling PDI-velocity/volume signals → alert levels → backtest (detection rate, lead time, FPR) |
| 10. Explainability | Top feature importances from the trained Random Forest |
| 11. Save Outputs | CSVs + dashboard JSON + HTML research report |

---

## Project Structure

```
├── main.py                       # Full 11-phase pipeline + HTML report generator
├── config.py                     # Central config: PDI weights, RF/GB params, risk weights
├── requirements.txt
├── data/
│   └── market_data.csv           # 1,160 real Telegram pump events (2019+)
├── src/
│   ├── data_ingestion.py         # Encoding-tolerant CSV loader + column normalization
│   ├── event_analytics.py        # Summaries, profiles, temporal patterns, coordination
│   ├── risk_scoring.py           # Channel risk + currency vulnerability scoring
│   ├── ohlcv_generator.py        # Matched OHLCV series around real pump timestamps
│   ├── feature_engineering.py    # 45 structural features (FeatureEngine)
│   ├── pdi_engine.py             # Pump Difficulty Index (weighted composite)
│   ├── mixed_dataset.py          # Pump/normal labeling + temporal split
│   ├── ml_classifier.py          # RF + GB training, evaluation, ablation
│   └── early_warning.py          # Signals, alert levels, backtesting
├── dashboard/
│   ├── src/App.jsx               # React dashboard (Recharts)
│   ├── public/dashboard_data.json# Auto-refreshed by the pipeline
│   └── vite.config.js
└── outputs/
    ├── channel_risk_scores.csv
    ├── currency_vulnerability_scores.csv
    ├── pdi_scores.csv
    ├── predictions.csv
    ├── dashboard_data.json
    └── reports/research_report.html
```

---

## Pump Difficulty Index (PDI)

PDI measures how susceptible a market is to manipulation at each timestamp — **lower difficulty = easier to pump = higher risk**. It fuses four component groups (robust-normalized):

| Component | Weight | Signals |
|-----------|--------|---------|
| Liquidity | 30% | Amihud illiquidity, bid-ask spread proxy, volume concentration |
| Volatility | 25% | Garman-Klass, Parkinson, return volatility |
| Spike | 25% | Kyle's lambda proxy, price acceleration, volume-price divergence |
| Microstructure | 20% | VPIN proxy, Roll spread estimator, tail-risk ratio |

---

## Outputs

| File | Contents |
|------|----------|
| `outputs/channel_risk_scores.csv` | Every Telegram channel ranked by risk score + tier |
| `outputs/currency_vulnerability_scores.csv` | Currencies ranked by pump vulnerability |
| `outputs/pdi_scores.csv` | Timestamped PDI scores + risk levels per currency |
| `outputs/predictions.csv` | Model predictions with probabilities vs actuals |
| `outputs/dashboard_data.json` | Everything the React dashboard renders |
| `outputs/reports/research_report.html` | Standalone dark-themed research report |

---

## Common Issues

| Problem | Fix |
|---------|-----|
| `File not found: data/market_data.csv` | Place your CSV at `data/market_data.csv` or pass `--data path/to/file.csv` |
| Dashboard shows stale numbers | Re-run `python main.py` — it rewrites `dashboard/public/dashboard_data.json` |
| Custom CSV fails to load | Ensure columns are exactly: `Date, Channel, Currency, Exchange, success, pump_date` |
| Port 3000 in use | Vite will prompt to use the next free port — accept it |

---

## Authors

- **Hrishikesh Manoj Nair** (RA231003011462)
- **Mukunthan Srinivasan** (RA231003011465)
- **Guide:** Dr. P. Murali

SRM Institute of Science and Technology
