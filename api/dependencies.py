"""Service layer, lifespan resource cache, and parameterized PostgreSQL repository for Phase 5."""

from __future__ import annotations

import json
import logging
import os
import threading
from collections import OrderedDict
from contextlib import contextmanager
from pathlib import Path
from typing import Any, Iterator

import lightgbm as lgb
import numpy as np
import pandas as pd
import pyarrow.parquet as pq
import psycopg2
from dotenv import load_dotenv
from fastapi import HTTPException
from psycopg2.pool import ThreadedConnectionPool

from src.optimizer import generate_cost_tradeoff_curve, optimize_reorder

logger = logging.getLogger(__name__)

PROJECT_ROOT = Path(__file__).resolve().parent.parent
ARTIFACTS_DIR = PROJECT_ROOT / "artifacts"
CHECKPOINT_DIR = PROJECT_ROOT / "data" / "checkpoints"

MODEL_ARTIFACT_PATH = ARTIFACTS_DIR / "lgbm_demand_model.txt"
RESIDUAL_STATS_PATH = ARTIFACTS_DIR / "sku_residual_stats.parquet"
BACKTEST_SUMMARY_PATH = ARTIFACTS_DIR / "backtest_summary.json"
BENCHMARK_PATH = ARTIFACTS_DIR / "model_benchmark.json"
SHAP_SUMMARY_PATH = ARTIFACTS_DIR / "shap_summary.json"
MERGED_FEATURES_PATH = CHECKPOINT_DIR / "features_h7.parquet"

MODEL_FEATURES: list[str] = [
    "store_id",
    "cluster",
    "family_encoded",
    "perishable",
    "on_promotion",
    "day_of_week",
    "is_weekend",
    "is_payday_window",
    "is_holiday",
    "oil_price_lag_7",
    "lag_7",
    "lag_14",
    "lag_21",
    "lag_28",
    "rolling_mean_7",
    "rolling_mean_14",
    "rolling_std_14",
    "rolling_max_14",
    "rolling_mean_30",
    "rolling_max_30",
]

TRAILING_COLUMNS: list[str] = [
    "sale_date",
    "store_id",
    "sku_id",
    "units_sold",
    "adjusted_demand",
    "on_promotion",
    "cluster",
    "family_encoded",
    "perishable",
    "oil_price_lag_7",
]


def resolve_postgres_uri() -> str:
    """Resolve PostgreSQL connection URI strictly from environment variables."""
    load_dotenv(PROJECT_ROOT / ".env")
    uri = os.getenv("POSTGRES_URI")
    if uri:
        return uri
    host = os.getenv("POSTGRES_HOST", "127.0.0.1")
    port = os.getenv("POSTGRES_PORT", "5432")
    db = os.getenv("POSTGRES_DB", "retail_demand")
    user = os.getenv("POSTGRES_USER", "retail_user")
    password = os.getenv("POSTGRES_PASSWORD", "")
    if not password:
        raise RuntimeError("POSTGRES_URI or POSTGRES_PASSWORD must be configured.")
    return f"postgresql://{user}:{password}@{host}:{port}/{db}"


def clamp_single_prediction(raw_val: float, rolling_max_30: float) -> float:
    """Clamp a single prediction to [0, 3 * rolling_max_30]."""
    val = 0.0 if (not np.isfinite(raw_val)) else max(0.0, float(raw_val))
    if np.isfinite(rolling_max_30) and rolling_max_30 > 0.0:
        val = min(val, 3.0 * float(rolling_max_30))
    return float(val)


MAX_TRAILING_CACHE_SIZE = 5000


class InventoryForecastService:
    """Encapsulates cached ML artifacts, trailing feature windows, and parameterized DB access."""

    def __init__(self) -> None:
        self.booster: lgb.Booster | None = None
        self.residual_lookup: dict[tuple[int, int], dict[str, float]] = {}
        self.backtest_summary: dict[str, Any] = {}
        self.model_benchmark: dict[str, Any] = {}
        self.shap_summary: dict[str, Any] = {}
        self.trailing_cache: OrderedDict[tuple[int, int], dict[str, Any]] = OrderedDict()
        self._cache_lock = threading.Lock()
        self.default_oil_price: float = 47.5
        self.db_pool: ThreadedConnectionPool | None = None
        self.artifacts_loaded: bool = False

    def startup(self) -> None:
        """Load artifacts, initialize DB connection pool, and warm trailing feature cache."""
        for path in (
            MODEL_ARTIFACT_PATH,
            RESIDUAL_STATS_PATH,
            BACKTEST_SUMMARY_PATH,
            BENCHMARK_PATH,
            SHAP_SUMMARY_PATH,
        ):
            if not path.is_file():
                raise FileNotFoundError(f"Required Phase 3/4 artifact not found: {path}")

        self.booster = lgb.Booster(model_file=str(MODEL_ARTIFACT_PATH))
        if self.booster.feature_name() != MODEL_FEATURES:
            raise RuntimeError(
                f"Model feature schema mismatch: expected {MODEL_FEATURES}, got {self.booster.feature_name()}"
            )

        res_df = pq.read_table(
            RESIDUAL_STATS_PATH,
            columns=["store_id", "sku_id", "family_encoded", "residual_std", "historical_max_30"],
        ).to_pandas()
        self.residual_lookup = {
            (int(r.store_id), int(r.sku_id)): {
                "residual_std": float(r.residual_std),
                "historical_max_30": float(r.historical_max_30),
                "family_encoded": int(r.family_encoded),
            }
            for r in res_df.itertuples(index=False)
        }

        self.backtest_summary = json.loads(BACKTEST_SUMMARY_PATH.read_text(encoding="utf-8"))
        self.model_benchmark = json.loads(BENCHMARK_PATH.read_text(encoding="utf-8"))
        self.shap_summary = json.loads(SHAP_SUMMARY_PATH.read_text(encoding="utf-8"))
        self.artifacts_loaded = True

        self.db_pool = ThreadedConnectionPool(minconn=2, maxconn=10, dsn=resolve_postgres_uri())
        self._warm_trailing_cache()
        logger.info(
            "API startup complete: model loaded, %d residual pairs, %d trailing windows cached.",
            len(self.residual_lookup),
            len(self.trailing_cache),
        )

    def shutdown(self) -> None:
        """Cleanly close PostgreSQL connection pool and clear caches."""
        if self.db_pool is not None:
            self.db_pool.closeall()
            self.db_pool = None
        with self._cache_lock:
            self.trailing_cache.clear()

    def _warm_trailing_cache(self) -> None:
        """Preload the final 45 days per (store_id, sku_id) from features_h7.parquet when mounted."""
        if not MERGED_FEATURES_PATH.is_file():
            logger.info("features_h7.parquet not mounted; will lazily query PostgreSQL per pair.")
            return

        date_col = pq.read_table(MERGED_FEATURES_PATH, columns=["sale_date"]).to_pandas()
        max_sale_date = pd.to_datetime(date_col["sale_date"]).max()
        del date_col
        cutoff = max_sale_date - pd.Timedelta(days=44)

        df = pq.read_table(
            MERGED_FEATURES_PATH,
            columns=TRAILING_COLUMNS,
            filters=[("sale_date", ">=", cutoff)],
        ).to_pandas()
        df["sale_date"] = pd.to_datetime(df["sale_date"])
        df = df.sort_values(["store_id", "sku_id", "sale_date"])

        if not df.empty and pd.notna(df["oil_price_lag_7"].iloc[-1]):
            self.default_oil_price = float(df["oil_price_lag_7"].iloc[-1])

        warmed: OrderedDict[tuple[int, int], dict[str, Any]] = OrderedDict()
        for (store_id, sku_id), grp in df.groupby(["store_id", "sku_id"], sort=False):
            dates = grp["sale_date"].dt.strftime("%Y-%m-%d").tolist()
            warmed[(int(store_id), int(sku_id))] = {
                "dates": dates,
                "last_date": pd.Timestamp(grp["sale_date"].iloc[-1]),
                "units_sold": grp["units_sold"].to_numpy(dtype=np.float32),
                "adjusted_demand": grp["adjusted_demand"].to_numpy(dtype=np.float32),
                "on_promotion": grp["on_promotion"].to_numpy(dtype=bool),
                "cluster": int(grp["cluster"].iloc[-1]),
                "family_encoded": int(grp["family_encoded"].iloc[-1]),
                "perishable": int(bool(grp["perishable"].iloc[-1])),
                "last_oil_price": float(grp["oil_price_lag_7"].iloc[-1]),
            }

        with self._cache_lock:
            self.trailing_cache = warmed

    @contextmanager
    def _connection(self) -> Iterator[psycopg2.extensions.connection]:
        """Borrow a pooled PostgreSQL connection and guarantee clean return on exit."""
        if self.db_pool is None:
            raise RuntimeError("Database connection pool is not initialized.")
        conn = self.db_pool.getconn()
        broken = False
        try:
            yield conn
        except psycopg2.Error:
            broken = True
            try:
                conn.rollback()
            except Exception:
                pass
            raise
        finally:
            if not broken:
                try:
                    conn.rollback()
                except Exception:
                    broken = True
            self.db_pool.putconn(conn, close=broken)

    def check_health(self) -> dict[str, Any]:
        """Check PostgreSQL connectivity and cached model/artifact availability."""
        db_ok = False
        try:
            with self._connection() as conn:
                with conn.cursor() as cur:
                    cur.execute("SELECT 1;")
                    db_ok = cur.fetchone() == (1,)
        except Exception:
            logger.exception("Database healthcheck failed.")
            db_ok = False

        model_ok = self.booster is not None
        healthy = db_ok and model_ok and self.artifacts_loaded
        return {
            "status": "ok" if healthy else "degraded",
            "database_connected": db_ok,
            "model_loaded": model_ok,
            "artifacts_loaded": self.artifacts_loaded,
            "cached_pairs": len(self.trailing_cache),
        }

    def get_metadata(self) -> dict[str, Any]:
        """Return active stores, product families, and default inventory policies from PostgreSQL."""
        stores_sql = """
            SELECT store_id, city, state, store_type, cluster
            FROM stores
            WHERE store_id IN (SELECT DISTINCT store_id FROM inventory_policies)
            ORDER BY store_id;
        """
        pairs_sql = """
            SELECT
                ip.store_id,
                ip.sku_id,
                p.family,
                p.perishable,
                p.unit_cost::double precision AS unit_cost,
                p.selling_price::double precision AS selling_price,
                p.holding_cost_rate::double precision AS holding_cost_rate,
                ip.current_stock::double precision AS current_stock,
                ip.supplier_lead_time_days,
                ip.ordering_cost::double precision AS ordering_cost
            FROM inventory_policies ip
            INNER JOIN products p
                ON p.sku_id = ip.sku_id
            ORDER BY ip.store_id, ip.sku_id;
        """
        with self._connection() as conn:
            with conn.cursor() as cur:
                cur.execute(stores_sql)
                stores = [
                    {
                        "store_id": int(r[0]),
                        "city": str(r[1]),
                        "state": str(r[2]),
                        "store_type": str(r[3]).strip(),
                        "cluster": int(r[4]),
                    }
                    for r in cur.fetchall()
                ]
                cur.execute(pairs_sql)
                pairs = [
                    {
                        "store_id": int(r[0]),
                        "sku_id": int(r[1]),
                        "family": str(r[2]),
                        "perishable": bool(r[3]),
                        "unit_cost": round(float(r[4]), 2),
                        "selling_price": round(float(r[5]), 2),
                        "holding_cost_rate": round(float(r[6]), 4),
                        "current_stock": round(float(r[7]), 3),
                        "supplier_lead_time_days": int(r[8]),
                        "ordering_cost": round(float(r[9]), 2),
                    }
                    for r in cur.fetchall()
                ]

        families = sorted({p["family"] for p in pairs})
        return {
            "store_count": len(stores),
            "pair_count": len(pairs),
            "stores": stores,
            "families": families,
            "pairs": pairs,
        }

    def get_backtest_summary(self) -> dict[str, Any]:
        """Serve pre-aggregated 60-day backtest KPIs, CV benchmarks, and SHAP importances."""
        return {
            "backtest_summary": self.backtest_summary,
            "model_benchmark": self.model_benchmark,
            "shap_summary": self.shap_summary,
        }

    def _fetch_pair_policy(self, store_id: int, sku_id: int) -> dict[str, Any]:
        """Fetch product economics and policy defaults for a single (store_id, sku_id) pair."""
        sql = """
            SELECT
                ip.store_id,
                ip.sku_id,
                ip.current_stock::double precision AS current_stock,
                ip.supplier_lead_time_days,
                ip.ordering_cost::double precision AS ordering_cost,
                p.family,
                p.perishable,
                p.unit_cost::double precision AS unit_cost,
                p.selling_price::double precision AS selling_price,
                p.holding_cost_rate::double precision AS holding_cost_rate,
                s.cluster
            FROM inventory_policies ip
            INNER JOIN products p
                ON p.sku_id = ip.sku_id
            INNER JOIN stores s
                ON s.store_id = ip.store_id
            WHERE ip.store_id = %s
              AND ip.sku_id = %s;
        """
        with self._connection() as conn:
            with conn.cursor() as cur:
                cur.execute(sql, (int(store_id), int(sku_id)))
                row = cur.fetchone()

        if row is None:
            raise HTTPException(
                status_code=404,
                detail=f"No active inventory policy found for store_id={store_id}, sku_id={sku_id}.",
            )

        return {
            "store_id": int(row[0]),
            "sku_id": int(row[1]),
            "current_stock": float(row[2]),
            "supplier_lead_time_days": int(row[3]),
            "ordering_cost": float(row[4]),
            "family": str(row[5]),
            "perishable": bool(row[6]),
            "unit_cost": float(row[7]),
            "selling_price": float(row[8]),
            "holding_cost_rate": float(row[9]),
            "cluster": int(row[10]),
        }

    def _get_or_load_trailing_window(
        self,
        store_id: int,
        sku_id: int,
        pair_policy: dict[str, Any],
    ) -> dict[str, Any]:
        """Return cached trailing 45-day window or lazily query indexed daily_sales from PostgreSQL."""
        key = (int(store_id), int(sku_id))
        with self._cache_lock:
            cached = self.trailing_cache.get(key)
            if cached is not None:
                self.trailing_cache.move_to_end(key)
                return cached

        sql = """
            WITH bounds AS (
                SELECT MAX(sale_date) AS max_date FROM daily_sales
            ),
            cal AS (
                SELECT gs::date AS sale_date
                FROM bounds,
                     generate_series(bounds.max_date - INTERVAL '44 days', bounds.max_date, INTERVAL '1 day') AS gs
            )
            SELECT
                c.sale_date,
                COALESCE(ds.units_sold, 0)::double precision AS units_sold,
                COALESCE(ds.on_promotion, FALSE) AS on_promotion
            FROM cal c
            LEFT JOIN daily_sales ds
                ON ds.sale_date = c.sale_date
               AND ds.store_id = %s
               AND ds.sku_id = %s
            ORDER BY c.sale_date;
        """
        with self._connection() as conn:
            with conn.cursor() as cur:
                cur.execute(sql, (int(store_id), int(sku_id)))
                rows = cur.fetchall()

        if not rows or rows[-1][0] is None:
            raise HTTPException(
                status_code=404,
                detail=f"No historical sales data available for store_id={store_id}, sku_id={sku_id}.",
            )

        dates = [r[0].strftime("%Y-%m-%d") for r in rows]
        units = np.array([float(r[1]) for r in rows], dtype=np.float32)
        promos = np.array([bool(r[2]) for r in rows], dtype=bool)
        res_info = self.residual_lookup.get(key, {"family_encoded": 0})
        window = {
            "dates": dates,
            "last_date": pd.Timestamp(dates[-1]),
            "units_sold": units,
            "adjusted_demand": units.copy(),
            "on_promotion": promos,
            "cluster": int(pair_policy["cluster"]),
            "family_encoded": int(res_info.get("family_encoded", 0)),
            "perishable": int(bool(pair_policy["perishable"])),
            "last_oil_price": self.default_oil_price,
        }
        with self._cache_lock:
            self.trailing_cache[key] = window
            self.trailing_cache.move_to_end(key)
            while len(self.trailing_cache) > MAX_TRAILING_CACHE_SIZE:
                self.trailing_cache.popitem(last=False)
        return window

    def generate_forecast(
        self,
        store_id: int,
        sku_id: int,
        horizon_days: int = 7,
        pair_policy: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        """Generate multi-day zero-leakage clamped LightGBM forecast and trailing 30d history."""
        if self.booster is None:
            raise RuntimeError("LightGBM model is not loaded.")

        if pair_policy is None:
            pair_policy = self._fetch_pair_policy(store_id, sku_id)
        window = self._get_or_load_trailing_window(store_id, sku_id, pair_policy)
        res_info = self.residual_lookup.get(
            (int(store_id), int(sku_id)),
            {"residual_std": 1.0, "historical_max_30": float(np.max(window["adjusted_demand"]))},
        )
        residual_std = float(res_info["residual_std"])
        hist_max_30 = float(res_info["historical_max_30"])

        # Trailing 30-day actual/adjusted history for dashboard overlay
        dates_all = window["dates"]
        units_all = window["units_sold"]
        adj_all = window["adjusted_demand"]
        promo_all = window["on_promotion"]
        start_30 = max(0, len(dates_all) - 30)
        historical_30d = [
            {
                "date": dates_all[i],
                "units_sold": round(float(units_all[i]), 3),
                "adjusted_demand": round(float(adj_all[i]), 3),
                "on_promotion": bool(promo_all[i]),
            }
            for i in range(start_30, len(dates_all))
        ]

        # Build horizon forecasts in 7-day blocks (H=7 model -> block 1 uses 100% observed history)
        demand_series = list(adj_all.astype(np.float64))
        last_date: pd.Timestamp = window["last_date"]
        last_promo = int(bool(promo_all[-1])) if len(promo_all) > 0 else 0
        oil_val = float(window["last_oil_price"])
        cluster = int(window["cluster"])
        family_encoded = int(window["family_encoded"])
        perishable_int = int(window["perishable"])

        forecast_points: list[dict[str, Any]] = []
        n_hist = len(demand_series)
        step = 1
        while step <= horizon_days:
            block_end = min(horizon_days, step + 6)
            rows_block: list[list[float]] = []
            block_caps: list[tuple[float, float]] = []
            block_dates: list[str] = []

            for s in range(step, block_end + 1):
                target_ts = last_date + pd.Timedelta(days=s)
                target_idx = n_hist - 1 + s
                # Strictly H=7 shifted indices (<= target_idx - 7)
                idx_7 = target_idx - 7
                lag_7 = demand_series[idx_7] if idx_7 >= 0 else 0.0
                lag_14 = demand_series[target_idx - 14] if (target_idx - 14) >= 0 else lag_7
                lag_21 = demand_series[target_idx - 21] if (target_idx - 21) >= 0 else lag_14
                lag_28 = demand_series[target_idx - 28] if (target_idx - 28) >= 0 else lag_21

                win_7 = demand_series[max(0, idx_7 - 6) : idx_7 + 1]
                win_14 = demand_series[max(0, idx_7 - 13) : idx_7 + 1]
                win_30 = demand_series[max(0, idx_7 - 29) : idx_7 + 1]

                rm_7 = float(np.mean(win_7)) if win_7 else 0.0
                rm_14 = float(np.mean(win_14)) if win_14 else 0.0
                rstd_14 = float(np.std(win_14, ddof=1)) if len(win_14) > 1 else 0.0
                rmax_14 = float(np.max(win_14)) if win_14 else 0.0
                rm_30 = float(np.mean(win_30)) if win_30 else 0.0
                rmax_30 = float(np.max(win_30)) if win_30 else hist_max_30

                dow = int(target_ts.day_of_week)
                is_weekend = 1 if dow >= 5 else 0
                is_payday = 1 if (target_ts.day in (1, 15, 16) or target_ts.is_month_end) else 0

                rows_block.append(
                    [
                        float(store_id),
                        float(cluster),
                        float(family_encoded),
                        float(perishable_int),
                        float(last_promo if s <= 7 else 0),
                        float(dow),
                        float(is_weekend),
                        float(is_payday),
                        0.0,  # is_holiday (non-holiday baseline for forward horizon)
                        oil_val,
                        float(lag_7),
                        float(lag_14),
                        float(lag_21),
                        float(lag_28),
                        rm_7,
                        rm_14,
                        rstd_14,
                        rmax_14,
                        rm_30,
                        rmax_30,
                    ]
                )
                block_caps.append((rmax_30 if rmax_30 > 0 else hist_max_30, float(lag_7)))
                block_dates.append(target_ts.strftime("%Y-%m-%d"))

            X_block = np.asarray(rows_block, dtype=np.float32)
            raw_preds = self.booster.predict(X_block)
            for pred_raw, (cap_ref, _l7_ref), dt_str in zip(raw_preds, block_caps, block_dates):
                clamped = clamp_single_prediction(float(pred_raw), cap_ref)
                demand_series.append(clamped)
                forecast_points.append({"date": dt_str, "predicted_demand": round(clamped, 3)})

            step = block_end + 1

        return {
            "store_id": int(store_id),
            "sku_id": int(sku_id),
            "family": pair_policy["family"],
            "perishable": pair_policy["perishable"],
            "horizon_days": int(horizon_days),
            "residual_std": round(residual_std, 4),
            "historical_max_30": round(hist_max_30, 3),
            "historical_30d": historical_30d,
            "forecast": forecast_points,
            "_pair_policy": pair_policy,
        }

    def optimize_pair_reorder(
        self,
        store_id: int,
        sku_id: int,
        horizon_days: int = 7,
        service_level: float = 0.95,
        lead_time_override: int | None = None,
        current_stock_override: float | None = None,
    ) -> dict[str, Any]:
        """Run forecast + OR replenishment optimization + 8-point cost trade-off curve."""
        pair_policy = self._fetch_pair_policy(store_id, sku_id)
        effective_lead_time = (
            int(lead_time_override)
            if lead_time_override is not None
            else int(pair_policy["supplier_lead_time_days"])
        )
        effective_stock = (
            float(current_stock_override)
            if current_stock_override is not None
            else float(pair_policy["current_stock"])
        )

        # Ensure forecast covers at least max(horizon_days, effective_lead_time) capped at 30
        eval_horizon = min(30, max(int(horizon_days), effective_lead_time))
        fcst_res = self.generate_forecast(
            store_id=store_id,
            sku_id=sku_id,
            horizon_days=eval_horizon,
            pair_policy=pair_policy,
        )
        fcst_values = [pt["predicted_demand"] for pt in fcst_res["forecast"]]

        rec = optimize_reorder(
            forecast_demand=fcst_values,
            residual_std=fcst_res["residual_std"],
            current_stock=effective_stock,
            lead_time_days=effective_lead_time,
            ordering_cost=pair_policy["ordering_cost"],
            unit_cost=pair_policy["unit_cost"],
            holding_cost_rate=pair_policy["holding_cost_rate"],
            selling_price=pair_policy["selling_price"],
            perishable=pair_policy["perishable"],
            service_level=service_level,
            rolling_max_30=fcst_res["historical_max_30"],
        )
        curve = generate_cost_tradeoff_curve(
            forecast_demand=fcst_values,
            residual_std=fcst_res["residual_std"],
            current_stock=effective_stock,
            lead_time_days=effective_lead_time,
            ordering_cost=pair_policy["ordering_cost"],
            unit_cost=pair_policy["unit_cost"],
            holding_cost_rate=pair_policy["holding_cost_rate"],
            selling_price=pair_policy["selling_price"],
            perishable=pair_policy["perishable"],
            rolling_max_30=fcst_res["historical_max_30"],
        )

        return {
            "store_id": int(store_id),
            "sku_id": int(sku_id),
            "family": pair_policy["family"],
            "perishable": pair_policy["perishable"],
            "unit_cost": round(pair_policy["unit_cost"], 2),
            "selling_price": round(pair_policy["selling_price"], 2),
            "holding_cost_rate": round(pair_policy["holding_cost_rate"], 4),
            "ordering_cost": round(pair_policy["ordering_cost"], 2),
            **rec,
            "residual_std": fcst_res["residual_std"],
            "historical_max_30": fcst_res["historical_max_30"],
            "historical_30d": fcst_res["historical_30d"],
            "forecast": fcst_res["forecast"][:horizon_days],
            "cost_tradeoff_curve": curve,
        }


service = InventoryForecastService()
