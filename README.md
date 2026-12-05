# Retail Demand Forecasting & Inventory Optimisation Engine

An end-to-end, production-hardened supply chain forecasting and inventory replenishment system built on real **Corporación Favorita Grocery Sales Forecasting** Kaggle data (`125M+` raw rows streamed in RAM-safe chunks), PostgreSQL 16, Global Tweedie LightGBM + SHAP, Operations Research replenishment guardrails, FastAPI, and a React + TypeScript + Tailwind CSS v4 + Recharts SPA.

---

## System Architecture

```text
Kaggle Favorita CSVs (5 GB raw)
        │  Chunked streaming (250k rows/chunk, float32/int32, COPY bulk load, 156.8 MB peak RAM)
        ▼
PostgreSQL 16 (docker-compose: db) ── stores (54) | products (4,100) | daily_sales (1.31M) | inventory_policies (2,659)
        │  Parameterized SQL calendar spine (sql/02_calendar_spine.sql)
        ▼
Checkpointed Feature Store (src/features.py) ── 15 ZSTD Parquet store partitions -> features_h7.parquet (1.95M rows, 24.2 MB)
        │  Causal >=3-day stockout imputation, strictly H=7 shifted lags/rollings, real holidays & oil
        ▼
Progressive ML & SHAP (src/models.py) ── 3-fold expanding CV (7d purge, unseen 60d holdout) -> artifacts/lgbm_demand_model.txt
        │  Clamped Tweedie LightGBM + OOF residual_std for all 2,659 pairs + SHAP TreeExplainer
        ▼
Operations Research & 60-Day Replay (src/optimizer.py, src/backtest.py) ── SS, ROP, 5d perishability-capped EOQ
        │
        ▼
Hardened FastAPI Service (api/main.py, port 8000) ── Pydantic v2 bounds, slowapi rate limiting, pooled parameterized SQL
        │
        ▼
React 19 + TypeScript + Recharts SPA (frontend/, port 5173) ── Debounced controls, Forecast/ROP chart, Cost frontier, SHAP & ROI
```

---

## Verified Real-Data Results (Corporación Favorita)

### 1. Pipeline Scale & Memory Discipline (Peak RAM Budget < 4,096 MB)
| Pipeline Stage | Real Dataset Volume | Peak RAM (RSS) | Key Artifact / Table |
| :--- | :--- | ---: | :--- |
| **Phase 1: Ingestion** | `1,314,707` `daily_sales` rows (`15` flagship stores, `200` stratified SKUs, `2,659` active pairs, `2015-08-15..2017-08-15`) | **156.75 MB** | PostgreSQL 16 (`4` tables, `CHECK` constraints, `idx_sales_store_sku_date`) |
| **Phase 2: Feature Store** | `1,946,388` dense daily rows (`732` days × `2,659` pairs), `104,525` stockout-imputed rows | **244.51 MB** | `data/checkpoints/features_h7.parquet` (`24.17 MB`, ZSTD) |
| **Phase 3: ML & SHAP** | `1,786,848` pre-holdout rows (`max=2017-06-16`), `159,540` strictly unseen holdout rows | **820.83 MB** | `artifacts/lgbm_demand_model.txt`, `artifacts/sku_residual_stats.parquet` |
| **Phase 4: 60-Day Replay** | `2,659` SKU-store pairs × `60` unseen days (`2017-06-17..2017-08-15`) | **542.54 MB** | `artifacts/simulation_results.parquet`, `artifacts/backtest_summary.json` |

### 2. 3-Fold Expanding-Window Backtest (`7`-Day Purge Gap)
| Model | Fold 1 WAPE | Fold 2 WAPE | Fold 3 WAPE | Mean WAPE | Mean MAE | Fast WAPE | Medium WAPE | Slow WAPE |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Seasonal Naive (`lag_7`) | 0.5446 | 0.5329 | 0.5140 | **0.5305** | 5.1280 | 0.4673 | 0.6972 | 0.8905 |
| 14-Day Moving Average | 0.5027 | 0.4874 | 0.4833 | **0.4911** | 4.7474 | 0.4456 | 0.6072 | 0.7607 |
| Holt-Winters (weekly) | 0.4819 | 0.4709 | 0.4577 | **0.4702** | 4.5449 | 0.4185 | 0.6077 | 0.7607 |
| **Global Tweedie LightGBM** | **0.4277** | **0.4144** | **0.4076** | **0.4166** | **4.0270** | **0.3629** | **0.5544** | **0.7329** |

- **WAPE Reduction vs. Seasonal Naive:** **-21.47%** (unseen 60-day holdout WAPE: **0.4106** vs. **0.5040** Seasonal Naive)
- **WAPE Reduction vs. 14-Day Moving Average:** **-15.18%**
- **Top SHAP Drivers (`4,995` stratified OOF rows):** `rolling_mean_7` (`31.17%`), `rolling_mean_14` (`16.09%`), `rolling_max_30` (`7.96%`), `rolling_mean_30` (`6.82%`), `lag_7` (`6.15%`), `family_encoded` (`4.68%`), `on_promotion` (`4.33%`).

### 3. 60-Day Unseen Holdout Financial Impact (`2017-06-17` to `2017-08-15`)
| KPI | Static 14-Day Cover | ML + OR Policy (`α = 0.95`) | Improvement |
| :--- | ---: | ---: | ---: |
| **Achieved Fill Rate** | 89.95% | **94.55%** | **+4.60 pp** |
| **Stockout Days** | 8,294 | **4,972** | **-3,322 days (-40.05%)** |
| **Perishable Spoiled Units** | 1,096,464.50 | **143,608.73** | **-86.90% spoilage** |
| **Avg On-Hand Value** | $8,141,696.00 | **$5,915,663.00** | **$2,226,033.00 freed** |
| **Avoided Lost Margin** | — | — | **$767,565.62** |
| **Net Working Capital Saved (`ΔCapital`)** | — | — | **$2,993,598.50** |
| **Total 60-Day Operating Cost** | $37,613,028.00 | **$5,332,227.00** | **-$32,280,801.00 (-85.82%)** |

---

## Security & Operational Guardrails
- **Parameterized SQL Only:** Static AST audit (`tests/test_safety.py`) enforces zero f-string or `.format()` SQL interpolation across `src/` and `api/`.
- **Database Integrity:** PostgreSQL 16 `CHECK` constraints enforce `unit_cost > 0`, `selling_price >= unit_cost`, `units_sold >= 0`, `supplier_lead_time_days >= 1`, and `ordering_cost > 0`.
- **ML & OR Circuit Breakers:** Predictions strictly clamped to `0 <= y_hat <= 3 * rolling_max_30`; `service_level` clamped to `[0.50, 0.999]`; perishable EOQ capped at `5 days` of forecast demand; replenishment triggers remain strictly advisory (`order_triggered` requires human approval). The 60-day replay prices unmet demand at `1.0x` realized gross margin, while the forward-looking policy cost frontier (`POST /optimize-reorder`) includes a `2.0x` margin + goodwill stockout penalty (`STOCKOUT_GOODWILL_MULTIPLIER`).
- **Hardened API & SPA:** Pydantic v2 (`extra="forbid"`), `slowapi` rate limiting (`60/minute`), explicit `CORSMiddleware` (`localhost:5173` / `127.0.0.1:5173`), sanitized HTTP `500` error envelopes, zero `dangerouslySetInnerHTML`, frontend `.env` isolated to `VITE_API_BASE_URL` only, and CSV export escaping (`=`, `+`, `-`, `@` prefixed with `'`) to block spreadsheet formula injection.

---

## Quick Start

### 1. Environment Configuration
```powershell
Copy-Item .env.example .env
Copy-Item frontend/.env.example frontend/.env
```
Place `favorita-grocery-sales-forecasting.zip` (or configure `~/.kaggle/kaggle.json` after accepting competition rules) in `data/raw/`.

### 2. Run Full 3-Tier Stack via Docker Compose
```powershell
docker compose up -d --build --wait
docker compose ps
```
- **Dashboard SPA:** `http://localhost:5173`
- **FastAPI Docs:** `http://localhost:8000/docs`
- **PostgreSQL 16:** `127.0.0.1:5432`

### 3. Re-Run ML/OR Pipeline & Full Verification Suite Locally
```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt

# End-to-end data, feature, modeling, and 60-day backtest pipeline
.\.venv\Scripts\python.exe -m src.ingestion
.\.venv\Scripts\python.exe -m src.features
.\.venv\Scripts\python.exe -m src.models
.\.venv\Scripts\python.exe -m src.backtest

# Full pytest verification suite (ingestion, leakage, models, optimizer, API, safety)
.\.venv\Scripts\pytest.exe -v

# Frontend TypeScript check & production build
cd frontend
npm install
npm run build
```

---

## API Contracts (`http://localhost:8000`)
| Method & Route | Description |
| :--- | :--- |
| `GET /health` | PostgreSQL connectivity, loaded LightGBM booster, and cached pair count |
| `GET /metadata` | Active stores (`15`), product families, and default SKU-store policies (`2,659`) |
| `GET /backtest-summary` | Pre-aggregated 60-day ROI KPIs, 3-fold CV benchmark, and global SHAP importances |
| `POST /forecast` | Trailing 30-day demand history + clamped multi-day LightGBM forecast (`1–30` days) |
| `POST /optimize-reorder` | Advisory Safety Stock, ROP, perishability-capped EOQ, `order_triggered`, and 8-point Holding vs. Stockout Cost curve |
