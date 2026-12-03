"""Phase 2: Batched Calendar Spine, Stockout Imputation & Checkpointed Feature Store.

Processes one store_id at a time using parameterized SQL (sql/02_calendar_spine.sql),
performs strictly causal stockout censored-demand imputation (trailing non-zero median
for >= 3 consecutive non-promo zero days on active SKUs), merges real holiday and
horizon-shifted oil features from data/raw/, computes strictly H=7 shifted lags and
rolling statistics, downcasts numerics to float32/int32, persists ZSTD Parquet
checkpoints per store with skip-if-cached resume support, and stream-merges into
data/checkpoints/features_h7.parquet while keeping peak RAM well below 4 GB.
"""

from __future__ import annotations

import gc
import json
import logging
import os
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
import psycopg2
from dotenv import load_dotenv

from src.ingestion import CHECKPOINT_DIR, PROJECT_ROOT, RAW_DIR, get_postgres_uri, get_rss_mb

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(message)s",
)
logger = logging.getLogger(__name__)

CALENDAR_SPINE_SQL_PATH = PROJECT_ROOT / "sql" / "02_calendar_spine.sql"
MERGED_FEATURES_PATH = CHECKPOINT_DIR / "features_h7.parquet"
FEATURES_MANIFEST_PATH = CHECKPOINT_DIR / "02_features_manifest.json"

DEFAULT_HORIZON = 7
STOCKOUT_MIN_CONSEC_ZEROS = 3
STOCKOUT_MIN_VELOCITY = 2.0

SHIFTED_FEATURE_COLUMNS = [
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
    "oil_price_lag_7",
]

FEATURE_COLUMNS_ORDER = [
    "sale_date",
    "store_id",
    "sku_id",
    "units_sold",
    "adjusted_demand",
    "is_stockout",
    "promo_lift_regime",
    "on_promotion",
    "perishable",
    "cluster",
    "family_encoded",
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


def load_holidays_table(raw_dir: Path = RAW_DIR) -> pd.DataFrame:
    """Load real Kaggle holidays_events.csv keeping active non-transferred holidays."""
    path = raw_dir / "holidays_events.csv"
    if not path.is_file():
        raise FileNotFoundError(f"Missing real holidays_events.csv at {path}")

    df = pd.read_csv(path, usecols=["date", "type", "locale", "locale_name", "transferred"])
    df["sale_date"] = pd.to_datetime(df["date"])
    transferred = df["transferred"].astype(str).str.strip().str.lower().isin({"true", "1"})
    is_work_day = df["type"].astype(str).str.strip().eq("Work Day")
    active = df.loc[(~transferred) & (~is_work_day), ["sale_date", "locale", "locale_name"]].copy()
    active["locale"] = active["locale"].astype(str).str.strip()
    active["locale_name"] = active["locale_name"].astype(str).str.strip()
    return active.drop_duplicates()


def load_shifted_oil_prices(
    raw_dir: Path = RAW_DIR,
    horizon: int = DEFAULT_HORIZON,
) -> pd.DataFrame:
    """Load real Kaggle oil.csv, forward-fill calendar gaps, and shift by H days (zero leakage)."""
    path = raw_dir / "oil.csv"
    if not path.is_file():
        raise FileNotFoundError(f"Missing real oil.csv at {path}")

    df = pd.read_csv(path, usecols=["date", "dcoilwtico"])
    df["sale_date"] = pd.to_datetime(df["date"])
    df = df.sort_values("sale_date").drop_duplicates(subset=["sale_date"], keep="last")

    full_dates = pd.date_range(df["sale_date"].min(), df["sale_date"].max(), freq="D")
    daily = df.set_index("sale_date")[["dcoilwtico"]].reindex(full_dates)
    # Forward-fill weekends/holidays strictly causally; backfill only the very first day (2013-01-01)
    daily["dcoilwtico"] = daily["dcoilwtico"].ffill().bfill()
    # Shift by horizon H so day t only observes oil price from t - H (no future leakage)
    daily["oil_price_lag_7"] = daily["dcoilwtico"].shift(horizon).astype("float32")
    out = daily[["oil_price_lag_7"]].reset_index().rename(columns={"index": "sale_date"})
    return out


def _causal_consecutive_true_count(mask: np.ndarray) -> np.ndarray:
    """Return trailing consecutive True count at each index t using strictly <= t values."""
    arr = mask.astype(np.int32)
    cs = np.cumsum(arr, dtype=np.int32)
    reset = np.maximum.accumulate(np.where(arr == 0, cs, 0))
    return cs - reset


def impute_stockouts_and_flag_promos(
    df: pd.DataFrame,
    min_consec_zeros: int = STOCKOUT_MIN_CONSEC_ZEROS,
    min_velocity: float = STOCKOUT_MIN_VELOCITY,
) -> pd.DataFrame:
    """Strictly causal stockout detection, trailing non-zero median imputation, and promo spike flag.

    Every quantity computed at day t depends strictly on observations <= t, guaranteeing
    that horizon-shifted features (shift(H)) never leak future values > target_date - H.
    """
    work = df.sort_values(["store_id", "sku_id", "sale_date"]).reset_index(drop=True)
    n = len(work)

    units = work["units_sold"].to_numpy(dtype=np.float32)
    promo = work["on_promotion"].to_numpy(dtype=bool)
    is_stockout = np.zeros(n, dtype=bool)
    adjusted = units.copy()
    promo_lift = np.zeros(n, dtype=np.int32)

    # Process each (store_id, sku_id) slice contiguously for speed and clarity
    sku_ids = work["sku_id"].to_numpy()
    store_ids = work["store_id"].to_numpy()
    boundaries = np.flatnonzero(
        np.concatenate(([True], (sku_ids[1:] != sku_ids[:-1]) | (store_ids[1:] != store_ids[:-1]), [True]))
    )

    for start, end in zip(boundaries[:-1], boundaries[1:]):
        u = units[start:end]
        p = promo[start:end]

        # Strictly past (t-28 .. t-1) non-zero velocity & median
        nz = np.where(u > 0.0, u, np.nan).astype(np.float64)
        past_nz = pd.Series(nz).shift(1)
        trailing_nz_mean = (
            past_nz.rolling(window=28, min_periods=1).mean().ffill().fillna(0.0).to_numpy(dtype=np.float32)
        )
        trailing_nz_median = (
            past_nz.rolling(window=28, min_periods=1).median().ffill().fillna(0.0).to_numpy(dtype=np.float32)
        )

        # Strictly causal consecutive non-promo zero count ending at day t
        zero_non_promo = (u == 0.0) & (~p)
        consec_zeros = _causal_consecutive_true_count(zero_non_promo)

        stockout_mask = (
            (consec_zeros >= min_consec_zeros)
            & (trailing_nz_mean > min_velocity)
            & (trailing_nz_median > 0.0)
        )
        adj = np.where(stockout_mask, trailing_nz_median, u).astype(np.float32)

        # Promotional spike flag using strictly past 28-day mean/std on adjusted_demand
        past_adj = pd.Series(adj.astype(np.float64)).shift(1)
        past_mean_28 = past_adj.rolling(window=28, min_periods=7).mean().to_numpy(dtype=np.float64)
        past_std_28 = past_adj.rolling(window=28, min_periods=7).std().to_numpy(dtype=np.float64)
        threshold = past_mean_28 + 2.0 * past_std_28
        lift_mask = p & (~np.isnan(threshold)) & (adj > threshold)

        is_stockout[start:end] = stockout_mask
        adjusted[start:end] = adj
        promo_lift[start:end] = lift_mask.astype(np.int32)

    work["is_stockout"] = is_stockout
    work["adjusted_demand"] = adjusted.astype("float32")
    work["promo_lift_regime"] = promo_lift.astype("int32")
    return work


def compute_horizon_shifted_features(
    df: pd.DataFrame,
    horizon: int = DEFAULT_HORIZON,
    holidays_df: pd.DataFrame | None = None,
    oil_df: pd.DataFrame | None = None,
    family_encoding: dict[str, int] | None = None,
) -> pd.DataFrame:
    """Compute strictly H-shifted lags/rollings, calendar flags, and downcast dtypes."""
    work = impute_stockouts_and_flag_promos(df)
    work["sale_date"] = pd.to_datetime(work["sale_date"])
    work = work.sort_values(["store_id", "sku_id", "sale_date"]).reset_index(drop=True)

    # Strictly horizon-shifted series: value at row t comes from t - horizon (H = 7)
    grp_adj = work.groupby(["store_id", "sku_id"], sort=False)["adjusted_demand"]
    work["lag_7"] = grp_adj.shift(horizon).astype("float32")
    work["lag_14"] = grp_adj.shift(horizon + 7).astype("float32")
    work["lag_21"] = grp_adj.shift(horizon + 14).astype("float32")
    work["lag_28"] = grp_adj.shift(horizon + 21).astype("float32")

    # All rolling features operate exclusively on lag_7 (already shifted by H = 7)
    grp_shifted = work.groupby(["store_id", "sku_id"], sort=False)["lag_7"]
    work["rolling_mean_7"] = (
        grp_shifted.rolling(window=7, min_periods=3).mean().reset_index(level=[0, 1], drop=True).astype("float32")
    )
    work["rolling_mean_14"] = (
        grp_shifted.rolling(window=14, min_periods=7).mean().reset_index(level=[0, 1], drop=True).astype("float32")
    )
    work["rolling_std_14"] = (
        grp_shifted.rolling(window=14, min_periods=7).std().reset_index(level=[0, 1], drop=True).astype("float32")
    )
    work["rolling_max_14"] = (
        grp_shifted.rolling(window=14, min_periods=7).max().reset_index(level=[0, 1], drop=True).astype("float32")
    )
    work["rolling_mean_30"] = (
        grp_shifted.rolling(window=30, min_periods=15).mean().reset_index(level=[0, 1], drop=True).astype("float32")
    )
    work["rolling_max_30"] = (
        grp_shifted.rolling(window=30, min_periods=15).max().reset_index(level=[0, 1], drop=True).astype("float32")
    )

    # Future-known calendar features
    work["day_of_week"] = work["sale_date"].dt.day_of_week.astype("int32")
    work["is_weekend"] = (work["day_of_week"] >= 5).astype("int32")
    day_of_month = work["sale_date"].dt.day
    work["is_payday_window"] = (day_of_month.isin([1, 15, 16]) | work["sale_date"].dt.is_month_end).astype("int32")

    # Holiday flag (National, Regional matching store state, or Local matching store city)
    if holidays_df is not None and not holidays_df.empty and "city" in work.columns and "state" in work.columns:
        store_city = str(work["city"].iloc[0]).strip()
        store_state = str(work["state"].iloc[0]).strip()
        applicable = holidays_df.loc[
            (holidays_df["locale"] == "National")
            | ((holidays_df["locale"] == "Regional") & (holidays_df["locale_name"] == store_state))
            | ((holidays_df["locale"] == "Local") & (holidays_df["locale_name"] == store_city)),
            "sale_date",
        ]
        holiday_dates = set(applicable.tolist())
        work["is_holiday"] = work["sale_date"].isin(holiday_dates).astype("int32")
    else:
        work["is_holiday"] = np.zeros(len(work), dtype=np.int32)

    # Horizon-shifted oil price (zero leakage)
    if oil_df is not None and not oil_df.empty:
        work = work.merge(oil_df[["sale_date", "oil_price_lag_7"]], on="sale_date", how="left")
        work["oil_price_lag_7"] = work["oil_price_lag_7"].astype("float32")
    else:
        work["oil_price_lag_7"] = np.full(len(work), np.nan, dtype=np.float32)

    # Deterministic family encoding and strict dtype downcasting
    if family_encoding is not None:
        work["family_encoded"] = work["family"].map(family_encoding).fillna(-1).astype("int32")
    else:
        codes = pd.Categorical(work["family"]).codes
        work["family_encoded"] = codes.astype("int32")

    work["store_id"] = work["store_id"].astype("int32")
    work["sku_id"] = work["sku_id"].astype("int32")
    work["cluster"] = work["cluster"].astype("int32")
    work["units_sold"] = work["units_sold"].astype("float32")
    work["adjusted_demand"] = work["adjusted_demand"].astype("float32")
    work["on_promotion"] = work["on_promotion"].astype(bool)
    work["perishable"] = work["perishable"].astype(bool)
    work["is_stockout"] = work["is_stockout"].astype(bool)
    work["promo_lift_regime"] = work["promo_lift_regime"].astype("int32")

    return work[FEATURE_COLUMNS_ORDER]


def store_checkpoint_path(store_id: int, checkpoint_dir: Path = CHECKPOINT_DIR) -> Path:
    """Return ZSTD Parquet checkpoint path for a given store_id."""
    return checkpoint_dir / f"features_store_{int(store_id)}.parquet"


def _fetch_store_spine(
    conn: psycopg2.extensions.connection,
    spine_sql: str,
    store_id: int,
) -> pd.DataFrame:
    """Query PostgreSQL for a single store's dense calendar spine using parameterized SQL."""
    with conn.cursor() as cur:
        cur.execute(spine_sql, {"store_id": int(store_id)})
        rows = cur.fetchall()
        columns = [desc[0] for desc in cur.description]
    return pd.DataFrame(rows, columns=columns)


def _merge_store_parquets(
    store_ids: list[int],
    checkpoint_dir: Path = CHECKPOINT_DIR,
    merged_path: Path = MERGED_FEATURES_PATH,
) -> tuple[int, float]:
    """Stream-merge store ZSTD Parquet partitions into features_h7.parquet without loading all in RAM."""
    writer: pq.ParquetWriter | None = None
    expected_schema = None
    total_rows = 0
    peak_ram = get_rss_mb()

    try:
        for store_id in store_ids:
            part_path = store_checkpoint_path(store_id, checkpoint_dir)
            table = pq.read_table(part_path)
            if expected_schema is None:
                expected_schema = table.schema
                writer = pq.ParquetWriter(merged_path, expected_schema, compression="zstd")
            elif not table.schema.equals(expected_schema):
                raise ValueError(
                    f"Schema mismatch in {part_path.name}: expected {expected_schema}, got {table.schema}"
                )
            assert writer is not None
            writer.write_table(table)
            total_rows += table.num_rows
            del table
            gc.collect()
            peak_ram = max(peak_ram, get_rss_mb())
    finally:
        if writer is not None:
            writer.close()

    # Validate merged Parquet schema integrity on load (metadata only)
    merged_meta = pq.read_metadata(merged_path)
    if merged_meta.num_rows != total_rows:
        raise ValueError(
            f"Merged Parquet row count mismatch: expected {total_rows}, got {merged_meta.num_rows}"
        )
    return total_rows, peak_ram


def run_feature_pipeline(force: bool = False) -> dict[str, Any]:
    """Build store-batched ZSTD Parquet checkpoints and merged features_h7.parquet."""
    load_dotenv(PROJECT_ROOT / ".env")
    horizon = int(os.getenv("FORECAST_HORIZON", str(DEFAULT_HORIZON)))
    spine_sql = CALENDAR_SPINE_SQL_PATH.read_text(encoding="utf-8")

    CHECKPOINT_DIR.mkdir(parents=True, exist_ok=True)
    holidays_df = load_holidays_table(RAW_DIR)
    oil_df = load_shifted_oil_prices(RAW_DIR, horizon=horizon)

    peak_ram = get_rss_mb()
    store_summaries: dict[str, dict[str, Any]] = {}
    rebuilt_any = False

    conn = psycopg2.connect(get_postgres_uri())
    try:
        with conn.cursor() as cur:
            cur.execute("SELECT DISTINCT store_id FROM inventory_policies ORDER BY store_id;")
            store_ids = [int(row[0]) for row in cur.fetchall()]
            cur.execute("SELECT DISTINCT family FROM products ORDER BY family;")
            family_encoding = {str(row[0]).strip(): idx for idx, row in enumerate(cur.fetchall())}

        if not store_ids:
            raise RuntimeError("No active stores found in inventory_policies. Run Phase 1 ingestion first.")

        logger.info(
            "Starting Phase 2 feature pipeline for %d stores (H=%d, force=%s)...",
            len(store_ids),
            horizon,
            force,
        )

        for store_id in store_ids:
            out_path = store_checkpoint_path(store_id, CHECKPOINT_DIR)
            if out_path.is_file() and out_path.stat().st_size > 0 and not force:
                cached = pq.read_table(out_path, columns=["sale_date", "sku_id", "is_stockout"])
                n_rows = cached.num_rows
                n_skus = len(set(cached.column("sku_id").to_pylist()))
                n_stockouts = int(sum(cached.column("is_stockout").to_pylist()))
                store_summaries[str(store_id)] = {
                    "rows": n_rows,
                    "skus": n_skus,
                    "stockout_imputed_rows": n_stockouts,
                    "size_bytes": out_path.stat().st_size,
                    "cached": True,
                }
                del cached
                gc.collect()
                peak_ram = max(peak_ram, get_rss_mb())
                logger.info(
                    "Store %d: skipped (cached checkpoint %s, %d rows, RSS=%.1f MB)",
                    store_id,
                    out_path.name,
                    n_rows,
                    get_rss_mb(),
                )
                continue

            raw_spine = _fetch_store_spine(conn, spine_sql, store_id)
            feat_df = compute_horizon_shifted_features(
                raw_spine,
                horizon=horizon,
                holidays_df=holidays_df,
                oil_df=oil_df,
                family_encoding=family_encoding,
            )
            del raw_spine

            feat_df.to_parquet(out_path, engine="pyarrow", compression="zstd", index=False)
            n_rows = len(feat_df)
            n_skus = int(feat_df["sku_id"].nunique())
            n_stockouts = int(feat_df["is_stockout"].sum())
            store_summaries[str(store_id)] = {
                "rows": n_rows,
                "skus": n_skus,
                "stockout_imputed_rows": n_stockouts,
                "size_bytes": out_path.stat().st_size,
                "cached": False,
            }
            rebuilt_any = True

            del feat_df
            gc.collect()
            peak_ram = max(peak_ram, get_rss_mb())
            logger.info(
                "Store %d: built %s (%d rows, %d SKUs, %d stockout-imputed rows, RSS=%.1f MB)",
                store_id,
                out_path.name,
                n_rows,
                n_skus,
                n_stockouts,
                get_rss_mb(),
            )
    finally:
        conn.close()

    if rebuilt_any or not MERGED_FEATURES_PATH.is_file() or force:
        logger.info("Merging %d store partitions into %s (ZSTD)...", len(store_ids), MERGED_FEATURES_PATH.name)
        total_rows, merge_peak = _merge_store_parquets(store_ids, CHECKPOINT_DIR, MERGED_FEATURES_PATH)
        peak_ram = max(peak_ram, merge_peak)
    else:
        total_rows = pq.read_metadata(MERGED_FEATURES_PATH).num_rows
        logger.info("Merged feature store %s already up to date (%d rows).", MERGED_FEATURES_PATH.name, total_rows)

    # Read date bounds from first partition (all partitions share identical spine dates)
    first_dates = pq.read_table(store_checkpoint_path(store_ids[0], CHECKPOINT_DIR), columns=["sale_date"]).to_pandas()
    date_min = pd.Timestamp(first_dates["sale_date"].min()).strftime("%Y-%m-%d")
    date_max = pd.Timestamp(first_dates["sale_date"].max()).strftime("%Y-%m-%d")
    dates_per_pair = int(first_dates["sale_date"].nunique())
    del first_dates
    gc.collect()
    peak_ram = max(peak_ram, get_rss_mb())

    total_stockouts = sum(s["stockout_imputed_rows"] for s in store_summaries.values())
    manifest: dict[str, Any] = {
        "status": "completed",
        "built_at_utc": datetime.now(timezone.utc).isoformat(),
        "horizon_days": horizon,
        "store_ids": store_ids,
        "date_min": date_min,
        "date_max": date_max,
        "dates_per_pair": dates_per_pair,
        "total_rows": int(total_rows),
        "total_stockout_imputed_rows": int(total_stockouts),
        "merged_parquet_bytes": MERGED_FEATURES_PATH.stat().st_size,
        "peak_ram_mb": round(peak_ram, 2),
        "store_checkpoints": store_summaries,
        "family_encoding": family_encoding,
    }
    FEATURES_MANIFEST_PATH.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    logger.info(
        "Phase 2 complete. Total rows=%d | Stockout-imputed=%d | Peak RAM=%.2f MB | Merged=%s (%.2f MB)",
        total_rows,
        total_stockouts,
        peak_ram,
        MERGED_FEATURES_PATH.name,
        MERGED_FEATURES_PATH.stat().st_size / (1024.0 * 1024.0),
    )
    return manifest


if __name__ == "__main__":
    run_feature_pipeline()
