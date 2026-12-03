"""Phase 4: 60-Day Historical Inventory Replay & Financial Backtest.

Replays the strictly unseen 60-day holdout window (2017-06-17 to 2017-08-15) across
all 2,659 (store_id, sku_id) pairs using real Kaggle units_sold as realized demand,
comparing:
  1. Static Baseline: Fixed 14-day cover ROP (14 * trailing_daily_mean) and fixed 14-day order qty.
  2. ML + OR Dynamic Policy: Clamped LightGBM forecast + dynamic SS / ROP / perishability-capped EOQ
     at service_level = 0.95.

Tracks daily on_hand, in-transit pipeline orders arriving after supplier_lead_time_days,
holding cost, ordering cost, stockout penalty cost, and FIFO perishable spoilage write-offs.
Persists per-pair results to artifacts/simulation_results.parquet and aggregate KPIs to
artifacts/backtest_summary.json.
"""

from __future__ import annotations

import gc
import json
import logging
from collections import deque
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import lightgbm as lgb
import numpy as np
import pandas as pd
import pyarrow.parquet as pq
import psycopg2

from src.features import MERGED_FEATURES_PATH
from src.ingestion import get_postgres_uri, get_rss_mb
from src.metrics import compute_mae, compute_wape
from src.models import (
    ARTIFACTS_DIR,
    HOLDOUT_END_DATE,
    HOLDOUT_START_DATE,
    MODEL_ARTIFACT_PATH,
    MODEL_FEATURES,
    RESIDUAL_STATS_PATH,
    clamp_predictions,
)
from src.optimizer import (
    DEFAULT_PERISHABLE_SHELF_LIFE_DAYS,
    compute_eoq,
    compute_safety_stock,
)

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(message)s",
)
logger = logging.getLogger(__name__)

SIMULATION_RESULTS_PATH = ARTIFACTS_DIR / "simulation_results.parquet"
BACKTEST_SUMMARY_PATH = ARTIFACTS_DIR / "backtest_summary.json"
DEFAULT_SERVICE_LEVEL = 0.95
STATIC_COVER_DAYS = 14


def _load_db_economics() -> pd.DataFrame:
    """Load real inventory policies and deterministic product economics from PostgreSQL."""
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
            p.holding_cost_rate::double precision AS holding_cost_rate
        FROM inventory_policies ip
        INNER JOIN products p
            ON p.sku_id = ip.sku_id
        ORDER BY ip.store_id, ip.sku_id;
    """
    conn = psycopg2.connect(get_postgres_uri())
    try:
        with conn.cursor() as cur:
            cur.execute(sql)
            rows = cur.fetchall()
            cols = [desc[0] for desc in cur.description]
    finally:
        conn.close()
    return pd.DataFrame(rows, columns=cols)


def _simulate_single_pair(
    actual_demand: np.ndarray,
    forecast_demand: np.ndarray,
    trailing_daily_mean: float,
    residual_std: float,
    lead_time_days: int,
    ordering_cost: float,
    unit_cost: float,
    selling_price: float,
    holding_cost_rate: float,
    perishable: bool,
    initial_stock: float,
    policy: str,
    service_level: float = DEFAULT_SERVICE_LEVEL,
    shelf_life_days: int = DEFAULT_PERISHABLE_SHELF_LIFE_DAYS,
) -> dict[str, float]:
    """Simulate 60 daily inventory steps with FIFO perishability and in-transit pipeline arrivals."""
    n_days = len(actual_demand)
    lead_time = max(1, int(lead_time_days))
    daily_holding_cost_per_unit = unit_cost * (holding_cost_rate / 365.0)
    unit_margin = max(selling_price - unit_cost, 0.25 * unit_cost)

    # FIFO inventory buckets: [quantity, age_days]
    buckets: deque[list[float]] = deque()
    if initial_stock > 0.0:
        buckets.append([float(initial_stock), 0.0])

    # In-transit orders: arrival_day -> total arriving quantity
    pipeline: dict[int, float] = {}

    if policy == "static":
        static_rop = float(STATIC_COVER_DAYS) * max(0.0, trailing_daily_mean)
        static_order_qty = max(1.0, static_rop) if trailing_daily_mean > 0.0 else 0.0
    else:
        safety_stock = compute_safety_stock(service_level, residual_std, lead_time)

    total_demand = 0.0
    total_fulfilled = 0.0
    stockout_days = 0
    stockout_units = 0.0
    spoiled_units = 0.0
    total_holding_cost = 0.0
    total_ordering_cost = 0.0
    total_stockout_penalty = 0.0
    total_spoilage_cost = 0.0
    orders_placed = 0
    sum_end_on_hand = 0.0

    for day in range(n_days):
        # 1. Receive arriving in-transit orders (fresh age = 0)
        arrived = pipeline.pop(day, 0.0)
        if arrived > 0.0:
            buckets.append([arrived, 0.0])

        # 2. Fulfill actual realized demand FIFO
        demand = max(0.0, float(actual_demand[day]))
        total_demand += demand
        remaining_demand = demand

        while remaining_demand > 1e-9 and buckets:
            if buckets[0][0] <= remaining_demand + 1e-9:
                remaining_demand -= buckets[0][0]
                buckets.popleft()
            else:
                buckets[0][0] -= remaining_demand
                remaining_demand = 0.0

        fulfilled = demand - max(0.0, remaining_demand)
        unmet = max(0.0, remaining_demand)
        total_fulfilled += fulfilled

        if unmet > 1e-6:
            stockout_days += 1
            stockout_units += unmet
            total_stockout_penalty += unmet * unit_margin

        # 3. Age remaining inventory and write off expired perishable batches
        if perishable and buckets:
            kept: deque[list[float]] = deque()
            while buckets:
                qty, age = buckets.popleft()
                new_age = age + 1.0
                if new_age >= float(shelf_life_days):
                    spoiled_units += qty
                    total_spoilage_cost += qty * unit_cost
                else:
                    kept.append([qty, new_age])
            buckets = kept

        # 4. End-of-day on-hand stock & holding cost
        on_hand = sum(b[0] for b in buckets)
        sum_end_on_hand += on_hand
        total_holding_cost += on_hand * daily_holding_cost_per_unit

        # 5. Continuous-review replenishment check against inventory position
        on_order = sum(pipeline.values())
        inv_position = on_hand + on_order

        if policy == "static":
            rop = static_rop
            order_qty = static_order_qty
        else:
            # Sum LightGBM clamped forecast over upcoming lead time [day+1 .. day+L]
            horizon_slice = forecast_demand[day + 1 : day + 1 + lead_time]
            if horizon_slice.size > 0:
                d_mean = float(np.mean(horizon_slice))
            else:
                d_mean = float(forecast_demand[day])
            if horizon_slice.size >= lead_time:
                lt_demand = float(np.sum(horizon_slice))
            else:
                lt_demand = float(np.sum(horizon_slice) + (lead_time - horizon_slice.size) * d_mean)
            rop = lt_demand + safety_stock
            order_qty, _ = compute_eoq(
                daily_demand=d_mean,
                ordering_cost=ordering_cost,
                unit_cost=unit_cost,
                holding_cost_rate=holding_cost_rate,
                perishable=perishable,
                shelf_life_days=shelf_life_days,
            )

        if inv_position <= rop and order_qty > 0.0:
            arrival_day = day + lead_time
            pipeline[arrival_day] = pipeline.get(arrival_day, 0.0) + order_qty
            total_ordering_cost += ordering_cost
            orders_placed += 1

    avg_on_hand = sum_end_on_hand / float(n_days)
    fill_rate = (total_fulfilled / total_demand) if total_demand > 0.0 else 1.0
    total_cost = (
        total_holding_cost
        + total_ordering_cost
        + total_stockout_penalty
        + total_spoilage_cost
    )

    return {
        "total_demand": total_demand,
        "total_fulfilled": total_fulfilled,
        "fill_rate": fill_rate,
        "stockout_days": float(stockout_days),
        "stockout_units": stockout_units,
        "spoiled_units": spoiled_units,
        "avg_on_hand": avg_on_hand,
        "orders_placed": float(orders_placed),
        "holding_cost": total_holding_cost,
        "ordering_cost": total_ordering_cost,
        "stockout_penalty_cost": total_stockout_penalty,
        "spoilage_cost": total_spoilage_cost,
        "total_cost": total_cost,
    }


def run_backtest(service_level: float = DEFAULT_SERVICE_LEVEL) -> dict[str, Any]:
    """Run the 60-day unseen holdout replay across all 2,659 pairs and save Phase 4 artifacts."""
    ARTIFACTS_DIR.mkdir(parents=True, exist_ok=True)
    peak_ram = get_rss_mb()

    holdout_start = pd.Timestamp(HOLDOUT_START_DATE)
    holdout_end = pd.Timestamp(HOLDOUT_END_DATE)
    pre_win_start = holdout_start - pd.Timedelta(days=30)

    needed_cols = list(
        dict.fromkeys(
            ["sale_date", "store_id", "sku_id", "units_sold", "adjusted_demand"] + MODEL_FEATURES
        )
    )
    logger.info("Loading holdout + trailing 30-day pre-holdout window from %s...", MERGED_FEATURES_PATH.name)
    full_slice = pq.read_table(
        MERGED_FEATURES_PATH,
        columns=needed_cols,
        filters=[("sale_date", ">=", pre_win_start)],
    ).to_pandas()
    full_slice["sale_date"] = pd.to_datetime(full_slice["sale_date"])
    peak_ram = max(peak_ram, get_rss_mb())

    # Trailing 30-day pre-holdout average actual sales (strictly < 2017-06-17) for Static Baseline
    pre_30 = full_slice.loc[full_slice["sale_date"] < holdout_start]
    trailing_means = (
        pre_30.groupby(["store_id", "sku_id"], sort=False)["units_sold"]
        .mean()
        .to_dict()
    )

    holdout_df = (
        full_slice.loc[
            (full_slice["sale_date"] >= holdout_start) & (full_slice["sale_date"] <= holdout_end)
        ]
        .sort_values(["store_id", "sku_id", "sale_date"])
        .reset_index(drop=True)
    )
    del full_slice, pre_30
    gc.collect()
    peak_ram = max(peak_ram, get_rss_mb())

    # Generate clamped LightGBM predictions on the strictly unseen 60-day holdout
    booster = lgb.Booster(model_file=str(MODEL_ARTIFACT_PATH))
    X_holdout = holdout_df[MODEL_FEATURES].copy()
    for col in ("perishable", "on_promotion"):
        X_holdout[col] = X_holdout[col].astype("int32")

    raw_preds = booster.predict(X_holdout)
    clamped_preds = clamp_predictions(
        raw_preds=raw_preds,
        rolling_max_30=holdout_df["rolling_max_30"].to_numpy(dtype=np.float32),
        lag_7=holdout_df["lag_7"].to_numpy(dtype=np.float32),
    )
    holdout_df["lgbm_pred"] = clamped_preds
    del X_holdout, booster
    gc.collect()

    # Holdout forecast accuracy metrics on unseen 60-day window
    holdout_lgbm_wape = compute_wape(
        holdout_df["adjusted_demand"].to_numpy(), holdout_df["lgbm_pred"].to_numpy()
    )
    holdout_sn_wape = compute_wape(
        holdout_df["adjusted_demand"].to_numpy(),
        np.maximum(holdout_df["lag_7"].fillna(0.0).to_numpy(), 0.0),
    )
    holdout_lgbm_mae = compute_mae(
        holdout_df["adjusted_demand"].to_numpy(), holdout_df["lgbm_pred"].to_numpy()
    )
    logger.info(
        "Unseen 60-day holdout forecast accuracy | LGBM WAPE=%.4f (MAE=%.4f) vs SN WAPE=%.4f",
        holdout_lgbm_wape,
        holdout_lgbm_mae,
        holdout_sn_wape,
    )

    # Load economics from PostgreSQL and OOF residual_std from Phase 3 artifact
    econ_df = _load_db_economics()
    res_df = pq.read_table(
        RESIDUAL_STATS_PATH, columns=["store_id", "sku_id", "residual_std", "historical_max_30"]
    ).to_pandas()
    meta_df = econ_df.merge(res_df, on=["store_id", "sku_id"], how="inner")
    meta_lookup: dict[tuple[int, int], dict[str, Any]] = {
        (int(row["store_id"]), int(row["sku_id"])): row
        for row in meta_df.to_dict(orient="records")
    }

    logger.info(
        "Simulating 60-day inventory replay across %d (store_id, sku_id) pairs at service_level=%.3f...",
        len(meta_lookup),
        service_level,
    )

    sim_records: list[dict[str, Any]] = []
    for (store_id, sku_id), grp in holdout_df.groupby(["store_id", "sku_id"], sort=False):
        pair = (int(store_id), int(sku_id))
        info = meta_lookup[pair]

        actual = grp["units_sold"].to_numpy(dtype=np.float64)
        fcst = grp["lgbm_pred"].to_numpy(dtype=np.float64)
        trailing_mean = float(trailing_means.get(pair, 0.0))
        lead_time = int(info["supplier_lead_time_days"])
        ordering_cost = float(info["ordering_cost"])
        unit_cost = float(info["unit_cost"])
        selling_price = float(info["selling_price"])
        holding_rate = float(info["holding_cost_rate"])
        perishable = bool(info["perishable"])
        residual_std = float(info["residual_std"])
        unit_margin = max(selling_price - unit_cost, 0.25 * unit_cost)

        # Identical Day-0 opening stock for both policies (avoids cold-start bias & pre-rotten stock)
        db_stock = float(info["current_stock"])
        if perishable:
            init_stock = min(
                max(db_stock, 3.0 * trailing_mean),
                float(DEFAULT_PERISHABLE_SHELF_LIFE_DAYS) * max(trailing_mean, 1.0),
            )
        else:
            init_stock = max(db_stock, float(lead_time + 2) * trailing_mean)

        static_res = _simulate_single_pair(
            actual_demand=actual,
            forecast_demand=fcst,
            trailing_daily_mean=trailing_mean,
            residual_std=residual_std,
            lead_time_days=lead_time,
            ordering_cost=ordering_cost,
            unit_cost=unit_cost,
            selling_price=selling_price,
            holding_cost_rate=holding_rate,
            perishable=perishable,
            initial_stock=init_stock,
            policy="static",
            service_level=service_level,
        )
        ml_res = _simulate_single_pair(
            actual_demand=actual,
            forecast_demand=fcst,
            trailing_daily_mean=trailing_mean,
            residual_std=residual_std,
            lead_time_days=lead_time,
            ordering_cost=ordering_cost,
            unit_cost=unit_cost,
            selling_price=selling_price,
            holding_cost_rate=holding_rate,
            perishable=perishable,
            initial_stock=init_stock,
            policy="ml_or",
            service_level=service_level,
        )

        wc_freed = (static_res["avg_on_hand"] - ml_res["avg_on_hand"]) * unit_cost
        avoided_lost_margin = (static_res["stockout_units"] - ml_res["stockout_units"]) * unit_margin
        avoided_spoilage = (static_res["spoiled_units"] - ml_res["spoiled_units"]) * unit_cost
        net_wc_saved = wc_freed + avoided_lost_margin

        sim_records.append(
            {
                "store_id": np.int32(pair[0]),
                "sku_id": np.int32(pair[1]),
                "family": str(info["family"]),
                "perishable": perishable,
                "unit_cost": np.float32(unit_cost),
                "selling_price": np.float32(selling_price),
                "lead_time_days": np.int32(lead_time),
                "total_demand": np.float32(static_res["total_demand"]),
                "static_fulfilled": np.float32(static_res["total_fulfilled"]),
                "ml_fulfilled": np.float32(ml_res["total_fulfilled"]),
                "static_fill_rate": np.float32(static_res["fill_rate"]),
                "ml_fill_rate": np.float32(ml_res["fill_rate"]),
                "static_stockout_days": np.int32(static_res["stockout_days"]),
                "ml_stockout_days": np.int32(ml_res["stockout_days"]),
                "static_stockout_units": np.float32(static_res["stockout_units"]),
                "ml_stockout_units": np.float32(ml_res["stockout_units"]),
                "static_spoiled_units": np.float32(static_res["spoiled_units"]),
                "ml_spoiled_units": np.float32(ml_res["spoiled_units"]),
                "static_avg_on_hand": np.float32(static_res["avg_on_hand"]),
                "ml_avg_on_hand": np.float32(ml_res["avg_on_hand"]),
                "static_orders_placed": np.int32(static_res["orders_placed"]),
                "ml_orders_placed": np.int32(ml_res["orders_placed"]),
                "static_holding_cost": np.float32(static_res["holding_cost"]),
                "ml_holding_cost": np.float32(ml_res["holding_cost"]),
                "static_ordering_cost": np.float32(static_res["ordering_cost"]),
                "ml_ordering_cost": np.float32(ml_res["ordering_cost"]),
                "static_stockout_penalty": np.float32(static_res["stockout_penalty_cost"]),
                "ml_stockout_penalty": np.float32(ml_res["stockout_penalty_cost"]),
                "static_spoilage_cost": np.float32(static_res["spoilage_cost"]),
                "ml_spoilage_cost": np.float32(ml_res["spoilage_cost"]),
                "static_total_cost": np.float32(static_res["total_cost"]),
                "ml_total_cost": np.float32(ml_res["total_cost"]),
                "working_capital_freed_usd": np.float32(wc_freed),
                "avoided_lost_margin_usd": np.float32(avoided_lost_margin),
                "avoided_spoilage_usd": np.float32(avoided_spoilage),
                "net_working_capital_saved_usd": np.float32(net_wc_saved),
            }
        )

    sim_df = pd.DataFrame(sim_records).sort_values(["store_id", "sku_id"]).reset_index(drop=True)
    sim_df.to_parquet(SIMULATION_RESULTS_PATH, engine="pyarrow", compression="zstd", index=False)

    del holdout_df, econ_df, res_df, meta_df
    gc.collect()
    peak_ram = max(peak_ram, get_rss_mb())

    total_demand = float(sim_df["total_demand"].sum())
    static_fill_rate = float(sim_df["static_fulfilled"].sum()) / total_demand if total_demand > 0 else 1.0
    ml_fill_rate = float(sim_df["ml_fulfilled"].sum()) / total_demand if total_demand > 0 else 1.0

    static_so_days = int(sim_df["static_stockout_days"].sum())
    ml_so_days = int(sim_df["ml_stockout_days"].sum())
    so_days_prevented = static_so_days - ml_so_days
    so_reduction_pct = (100.0 * so_days_prevented / static_so_days) if static_so_days > 0 else 0.0

    static_total_cost = float(sim_df["static_total_cost"].sum())
    ml_total_cost = float(sim_df["ml_total_cost"].sum())
    total_cost_saved = static_total_cost - ml_total_cost
    total_cost_reduction_pct = (100.0 * total_cost_saved / static_total_cost) if static_total_cost > 0 else 0.0

    wc_freed_usd = float(sim_df["working_capital_freed_usd"].sum())
    avoided_lost_margin_usd = float(sim_df["avoided_lost_margin_usd"].sum())
    avoided_spoilage_usd = float(sim_df["avoided_spoilage_usd"].sum())
    net_wc_saved_usd = float(sim_df["net_working_capital_saved_usd"].sum())

    summary: dict[str, Any] = {
        "status": "completed",
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "window_start": HOLDOUT_START_DATE,
        "window_end": HOLDOUT_END_DATE,
        "simulation_days": 60,
        "simulated_pairs": int(len(sim_df)),
        "service_level": service_level,
        "static_cover_days": STATIC_COVER_DAYS,
        "perishable_shelf_life_days": DEFAULT_PERISHABLE_SHELF_LIFE_DAYS,
        "holdout_forecast_accuracy": {
            "lgbm_wape": round(holdout_lgbm_wape, 6),
            "lgbm_mae": round(holdout_lgbm_mae, 6),
            "seasonal_naive_wape": round(holdout_sn_wape, 6),
        },
        "static_baseline": {
            "achieved_fill_rate_pct": round(100.0 * static_fill_rate, 2),
            "stockout_days": static_so_days,
            "stockout_units": round(float(sim_df["static_stockout_units"].sum()), 2),
            "spoiled_units": round(float(sim_df["static_spoiled_units"].sum()), 2),
            "avg_on_hand_value_usd": round(
                float((sim_df["static_avg_on_hand"] * sim_df["unit_cost"]).sum()), 2
            ),
            "holding_cost_usd": round(float(sim_df["static_holding_cost"].sum()), 2),
            "ordering_cost_usd": round(float(sim_df["static_ordering_cost"].sum()), 2),
            "stockout_penalty_usd": round(float(sim_df["static_stockout_penalty"].sum()), 2),
            "spoilage_cost_usd": round(float(sim_df["static_spoilage_cost"].sum()), 2),
            "total_cost_usd": round(static_total_cost, 2),
        },
        "ml_or_policy": {
            "achieved_fill_rate_pct": round(100.0 * ml_fill_rate, 2),
            "stockout_days": ml_so_days,
            "stockout_units": round(float(sim_df["ml_stockout_units"].sum()), 2),
            "spoiled_units": round(float(sim_df["ml_spoiled_units"].sum()), 2),
            "avg_on_hand_value_usd": round(
                float((sim_df["ml_avg_on_hand"] * sim_df["unit_cost"]).sum()), 2
            ),
            "holding_cost_usd": round(float(sim_df["ml_holding_cost"].sum()), 2),
            "ordering_cost_usd": round(float(sim_df["ml_ordering_cost"].sum()), 2),
            "stockout_penalty_usd": round(float(sim_df["ml_stockout_penalty"].sum()), 2),
            "spoilage_cost_usd": round(float(sim_df["ml_spoilage_cost"].sum()), 2),
            "total_cost_usd": round(ml_total_cost, 2),
        },
        "financial_impact": {
            "stockout_days_prevented": so_days_prevented,
            "stockout_day_reduction_pct": round(so_reduction_pct, 2),
            "working_capital_freed_usd": round(wc_freed_usd, 2),
            "avoided_lost_margin_usd": round(avoided_lost_margin_usd, 2),
            "avoided_spoilage_usd": round(avoided_spoilage_usd, 2),
            "net_working_capital_saved_usd": round(net_wc_saved_usd, 2),
            "total_cost_saved_usd": round(total_cost_saved, 2),
            "total_cost_reduction_pct": round(total_cost_reduction_pct, 2),
        },
        "peak_ram_mb": round(peak_ram, 2),
    }

    BACKTEST_SUMMARY_PATH.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    logger.info(
        "Phase 4 complete | Fill Rate: ML=%.2f%% vs Static=%.2f%% | Stockout Days: %d vs %d (%.2f%%) | "
        "Net Working Capital Saved=$%.2f | Total Cost Saved=$%.2f (%.2f%%) | Peak RAM=%.2f MB",
        summary["ml_or_policy"]["achieved_fill_rate_pct"],
        summary["static_baseline"]["achieved_fill_rate_pct"],
        ml_so_days,
        static_so_days,
        so_reduction_pct,
        net_wc_saved_usd,
        total_cost_saved,
        total_cost_reduction_pct,
        peak_ram,
    )
    return summary


if __name__ == "__main__":
    run_backtest()
