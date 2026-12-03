"""Phase 1: Real Kaggle dataset ingestion and hardened PostgreSQL bulk loader.

Downloads and extracts the Corporacion Favorita Grocery Sales Forecasting dataset
into data/raw/ if not already present, validates schemas and non-negative numeric
values, streams train.csv in RAM-safe chunks (chunksize=250_000) filtered to a
reproducible stratified slice, loads PostgreSQL via COPY, seeds deterministic
unit economics and inventory policies, and persists a manifest checkpoint.
"""

from __future__ import annotations

import gc
import hashlib
import io
import json
import logging
import os
import shutil
import subprocess
import sys
import zipfile
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import psutil
import psycopg2
from dotenv import load_dotenv

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(message)s",
)
logger = logging.getLogger(__name__)

PROJECT_ROOT = Path(__file__).resolve().parent.parent
RAW_DIR = PROJECT_ROOT / "data" / "raw"
CHECKPOINT_DIR = PROJECT_ROOT / "data" / "checkpoints"
SCHEMA_PATH = PROJECT_ROOT / "sql" / "01_schema.sql"
MANIFEST_PATH = CHECKPOINT_DIR / "01_ingested_manifest.json"

REQUIRED_CSV_COLUMNS: dict[str, set[str]] = {
    "stores.csv": {"store_nbr", "city", "state", "type", "cluster"},
    "items.csv": {"item_nbr", "family", "perishable"},
    "train.csv": {"date", "store_nbr", "item_nbr", "unit_sales", "onpromotion"},
    "holidays_events.csv": {"date", "type", "locale", "locale_name", "description", "transferred"},
    "oil.csv": {"date", "dcoilwtico"},
}


def deterministic_seed(namespace: str, *ids: int) -> int:
    """Return a cross-process deterministic 64-bit integer seed."""
    payload = ":".join([namespace, *(str(i) for i in ids)]).encode("utf-8")
    digest = hashlib.blake2b(payload, digest_size=8).digest()
    return int.from_bytes(digest, byteorder="big", signed=False)


def get_rss_mb() -> float:
    """Return current process resident set size in MiB."""
    return psutil.Process(os.getpid()).memory_info().rss / (1024.0 * 1024.0)


def get_postgres_uri() -> str:
    """Build or read the PostgreSQL connection URI from environment variables."""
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
        raise RuntimeError("POSTGRES_URI or POSTGRES_PASSWORD must be configured in .env")
    return f"postgresql://{user}:{password}@{host}:{port}/{db}"


def _has_kaggle_credentials() -> bool:
    """Check whether Kaggle CLI credentials are configured."""
    kaggle_dir = Path.home() / ".kaggle"
    if (kaggle_dir / "kaggle.json").is_file() or (kaggle_dir / "access_token").is_file():
        return True
    if os.getenv("KAGGLE_API_TOKEN"):
        return True
    return bool(os.getenv("KAGGLE_USERNAME") and os.getenv("KAGGLE_KEY"))


def _safe_extract_zip(zip_path: Path, target_dir: Path) -> None:
    """Extract a ZIP archive while preventing path traversal (Zip Slip)."""
    resolved_target = target_dir.resolve()
    with zipfile.ZipFile(zip_path, "r") as zf:
        for member in zf.infolist():
            member_path = (resolved_target / member.filename).resolve()
            if not str(member_path).startswith(str(resolved_target)):
                raise ValueError(f"Unsafe zip member path detected: {member.filename}")
            zf.extract(member, resolved_target)


def _extract_7z_archive(archive_path: Path, target_dir: Path) -> None:
    """Extract a .7z archive using 7z CLI if available, falling back to py7zr."""
    seven_zip_bin = shutil.which("7z")
    if seven_zip_bin:
        logger.info("Extracting %s using 7z CLI...", archive_path.name)
        subprocess.run(
            [seven_zip_bin, "x", "-y", f"-o{target_dir}", str(archive_path)],
            check=True,
        )
        return

    try:
        import py7zr
    except ImportError as exc:
        raise RuntimeError(
            f"Cannot extract {archive_path.name}: install py7zr or 7-Zip."
        ) from exc

    logger.info("Extracting %s using py7zr...", archive_path.name)
    with py7zr.SevenZipFile(archive_path, mode="r") as archive:
        archive.extractall(path=target_dir)


def _extract_present_archives(raw_dir: Path) -> None:
    """Extract any .zip or .7z archives already located in data/raw/."""
    for zip_path in sorted(raw_dir.glob("*.zip")):
        logger.info("Extracting archive %s...", zip_path.name)
        _safe_extract_zip(zip_path, raw_dir)

    needed_7z = [f"{csv_name}.7z" for csv_name in REQUIRED_CSV_COLUMNS]
    for archive_name in needed_7z:
        csv_name = archive_name[:-3]
        csv_path = raw_dir / csv_name
        archive_path = raw_dir / archive_name
        if (not csv_path.is_file() or csv_path.stat().st_size == 0) and archive_path.is_file():
            _extract_7z_archive(archive_path, raw_dir)


def _missing_raw_csvs(raw_dir: Path) -> list[str]:
    """Return required CSV filenames that are missing or empty."""
    missing: list[str] = []
    for filename in REQUIRED_CSV_COLUMNS:
        path = raw_dir / filename
        if not path.is_file() or path.stat().st_size == 0:
            missing.append(filename)
    return missing


def ensure_raw_dataset(dataset_slug: str, raw_dir: Path = RAW_DIR) -> None:
    """Ensure all real Kaggle CSV files are downloaded and extracted into data/raw/."""
    raw_dir.mkdir(parents=True, exist_ok=True)
    if not _missing_raw_csvs(raw_dir):
        logger.info("All required raw Kaggle CSVs already present in %s.", raw_dir)
        return

    _extract_present_archives(raw_dir)
    missing = _missing_raw_csvs(raw_dir)
    if not missing:
        logger.info("Extracted all required raw Kaggle CSVs from local archives.")
        return

    if not _has_kaggle_credentials():
        raise RuntimeError(
            "Missing raw Kaggle CSVs "
            f"{missing} and no Kaggle credentials found. Configure ~/.kaggle/kaggle.json "
            "(or KAGGLE_USERNAME + KAGGLE_KEY in .env), accept the competition rules at "
            f"https://www.kaggle.com/competitions/{dataset_slug}/rules, and re-run."
        )

    kaggle_bin = shutil.which("kaggle")
    cmd = (
        [kaggle_bin, "competitions", "download", "-c", dataset_slug, "-p", str(raw_dir)]
        if kaggle_bin
        else [sys.executable, "-m", "kaggle.cli", "competitions", "download", "-c", dataset_slug, "-p", str(raw_dir)]
    )
    logger.info("Downloading Kaggle competition dataset '%s' into %s...", dataset_slug, raw_dir)
    subprocess.run(cmd, check=True)

    _extract_present_archives(raw_dir)
    still_missing = _missing_raw_csvs(raw_dir)
    if still_missing:
        raise FileNotFoundError(
            f"Dataset download/extraction finished, but required CSVs are still missing: {still_missing}"
        )


def validate_raw_csv_headers(raw_dir: Path = RAW_DIR) -> dict[str, dict[str, Any]]:
    """Validate required columns exist in every raw CSV and return file metadata."""
    file_meta: dict[str, dict[str, Any]] = {}
    for filename, expected_cols in REQUIRED_CSV_COLUMNS.items():
        csv_path = raw_dir / filename
        if not csv_path.is_file() or csv_path.stat().st_size == 0:
            raise FileNotFoundError(f"Required raw CSV missing or empty: {csv_path}")

        header_cols = set(pd.read_csv(csv_path, nrows=0).columns)
        missing_cols = expected_cols - header_cols
        if missing_cols:
            raise ValueError(
                f"{filename} missing required columns: {sorted(missing_cols)}"
            )
        stat = csv_path.stat()
        file_meta[filename] = {
            "size_bytes": stat.st_size,
            "modified_utc": datetime.fromtimestamp(stat.st_mtime, tz=timezone.utc).isoformat(),
        }
    return file_meta


def seed_product_economics(items_df: pd.DataFrame) -> pd.DataFrame:
    """Deterministically seed unit_cost, selling_price, and holding_cost_rate by sku_id."""
    required = {"item_nbr", "family", "perishable"}
    missing = required - set(items_df.columns)
    if missing:
        raise ValueError(f"items_df missing required columns: {sorted(missing)}")

    df = pd.DataFrame(
        {
            "sku_id": items_df["item_nbr"].astype("int32"),
            "family": items_df["family"].astype(str).str.strip(),
            "perishable": items_df["perishable"].astype(int).astype(bool),
        }
    )
    if df["sku_id"].isna().any() or (df["sku_id"] <= 0).any():
        raise ValueError("Invalid non-positive or NULL sku_id detected in items.csv")
    if df["family"].isna().any() or (df["family"] == "").any():
        raise ValueError("Empty or NULL product family detected in items.csv")

    unit_costs = np.empty(len(df), dtype=np.float64)
    for idx, sku_id in enumerate(df["sku_id"].to_numpy()):
        rng = np.random.default_rng(deterministic_seed("product", int(sku_id)))
        unit_costs[idx] = round(float(rng.uniform(2.0, 45.0)), 2)

    df["unit_cost"] = unit_costs
    df["selling_price"] = np.round(df["unit_cost"] * 1.35, 2)
    df["holding_cost_rate"] = np.where(df["perishable"], 0.35, 0.20)

    if (df["unit_cost"] <= 0).any() or (df["selling_price"] < df["unit_cost"]).any():
        raise ValueError("Seeded product economics failed non-negative/margin validation.")
    return df


def seed_inventory_policies(pair_velocity: dict[tuple[int, int], float]) -> pd.DataFrame:
    """Deterministically seed lead time, ordering cost, and current stock by (store_id, sku_id)."""
    rows: list[dict[str, Any]] = []
    for store_id, sku_id in sorted(pair_velocity.keys()):
        avg_daily = max(0.0, float(pair_velocity[(store_id, sku_id)]))
        rng = np.random.default_rng(deterministic_seed("policy", int(store_id), int(sku_id)))
        lead_time = int(rng.integers(2, 11))  # inclusive [2, 10]
        ordering_cost = round(float(rng.uniform(15.0, 50.0)), 2)
        cover_days = float(rng.uniform(3.0, 14.0))
        current_stock = round(max(0.0, avg_daily * cover_days), 3)
        rows.append(
            {
                "store_id": int(store_id),
                "sku_id": int(sku_id),
                "current_stock": current_stock,
                "supplier_lead_time_days": lead_time,
                "ordering_cost": ordering_cost,
            }
        )

    df = pd.DataFrame(rows)
    if df.empty:
        raise ValueError("No active (store_id, sku_id) pairs available to seed inventory_policies.")
    if (df["supplier_lead_time_days"] < 1).any() or (df["ordering_cost"] <= 0).any() or (df["current_stock"] < 0).any():
        raise ValueError("Seeded inventory policies failed constraint validation.")
    return df


def select_stratified_slice(
    train_path: Path,
    products_df: pd.DataFrame,
    top_n_stores: int,
    stratified_sku_count: int,
    lookback_months: int,
    chunk_size: int,
) -> dict[str, Any]:
    """Pass 1: Stream train.csv to pick reproducible top stores and velocity-stratified SKUs."""
    logger.info(
        "Pass 1: Scanning %s (chunksize=%d) to select top %d stores and %d stratified SKUs over last %d months...",
        train_path.name,
        chunk_size,
        top_n_stores,
        stratified_sku_count,
        lookback_months,
    )
    max_date_str = ""
    daily_store_volume: dict[tuple[str, int], float] = defaultdict(float)
    monthly_sku_volume: dict[tuple[str, int], float] = defaultdict(float)
    peak_ram = get_rss_mb()

    reader = pd.read_csv(
        train_path,
        usecols=["date", "store_nbr", "item_nbr", "unit_sales"],
        dtype={
            "date": "string",
            "store_nbr": "int32",
            "item_nbr": "int32",
            "unit_sales": "float32",
        },
        chunksize=chunk_size,
    )

    for chunk_idx, chunk in enumerate(reader, start=1):
        chunk_max = str(chunk["date"].max())
        if chunk_max > max_date_str:
            max_date_str = chunk_max

        pos_sales = np.maximum(chunk["unit_sales"].to_numpy(dtype=np.float32), 0.0)
        chunk["pos_sales"] = pos_sales

        store_grp = chunk.groupby(["date", "store_nbr"], sort=False)["pos_sales"].sum()
        for (date_val, store_id), vol in store_grp.items():
            daily_store_volume[(str(date_val), int(store_id))] += float(vol)

        chunk["ym"] = chunk["date"].str.slice(0, 7)
        sku_grp = chunk.groupby(["ym", "item_nbr"], sort=False)["pos_sales"].sum()
        for (ym_val, sku_id), vol in sku_grp.items():
            monthly_sku_volume[(str(ym_val), int(sku_id))] += float(vol)

        del chunk, store_grp, sku_grp, pos_sales
        if chunk_idx % 20 == 0:
            gc.collect()
            peak_ram = max(peak_ram, get_rss_mb())
            logger.info("Pass 1 progress: %d chunks scanned (RSS=%.1f MB)", chunk_idx, get_rss_mb())

    gc.collect()
    peak_ram = max(peak_ram, get_rss_mb())

    if not max_date_str:
        raise ValueError("train.csv contained zero rows.")

    max_ts = pd.Timestamp(max_date_str)
    cutoff_ts = max_ts - pd.DateOffset(months=lookback_months)
    cutoff_date_str = cutoff_ts.strftime("%Y-%m-%d")
    cutoff_ym = cutoff_date_str[:7]

    # Top N stores by total positive unit sales over [cutoff_date, max_date]
    store_totals: dict[int, float] = defaultdict(float)
    for (date_val, store_id), vol in daily_store_volume.items():
        if cutoff_date_str <= date_val <= max_date_str:
            store_totals[store_id] += vol

    ranked_stores = sorted(store_totals.items(), key=lambda kv: (-kv[1], kv[0]))
    selected_stores = sorted([store_id for store_id, _ in ranked_stores[:top_n_stores]])

    # Velocity-stratified SKU selection (Fast / Medium / Slow) preserving perishability mix
    sku_totals: dict[int, float] = defaultdict(float)
    for (ym_val, sku_id), vol in monthly_sku_volume.items():
        if ym_val >= cutoff_ym:
            sku_totals[sku_id] += vol

    valid_skus = set(products_df["sku_id"].astype(int).tolist())
    sku_rows = [
        (sku_id, vol)
        for sku_id, vol in sku_totals.items()
        if sku_id in valid_skus and vol > 0.0
    ]
    sku_rows.sort(key=lambda kv: (-kv[1], kv[0]))

    tier_counts = {"Fast": 0, "Medium": 0, "Slow": 0}
    if stratified_sku_count <= 0 or stratified_sku_count >= len(sku_rows):
        selected_skus = sorted([sku_id for sku_id, _ in sku_rows])
        third = max(1, len(selected_skus) // 3)
        tier_counts = {
            "Fast": third,
            "Medium": third,
            "Slow": max(0, len(selected_skus) - 2 * third),
        }
    else:
        n_active = len(sku_rows)
        t1 = n_active // 3
        t2 = (2 * n_active) // 3
        tiers = {
            "Fast": [sku for sku, _ in sku_rows[:t1]],
            "Medium": [sku for sku, _ in sku_rows[t1:t2]],
            "Slow": [sku for sku, _ in sku_rows[t2:]],
        }
        base_quota = stratified_sku_count // 3
        remainder = stratified_sku_count - 3 * base_quota
        quotas = {
            "Fast": base_quota + (1 if remainder > 0 else 0),
            "Medium": base_quota + (1 if remainder > 1 else 0),
            "Slow": base_quota,
        }
        selected_list: list[int] = []
        for tier_name in ("Fast", "Medium", "Slow"):
            candidates = tiers[tier_name]
            quota = min(quotas[tier_name], len(candidates))
            # Pick evenly spaced indices within each velocity tier for deterministic stratification
            if quota > 0:
                indices = np.linspace(0, len(candidates) - 1, num=quota, dtype=int)
                picked = [candidates[int(i)] for i in indices]
                selected_list.extend(picked)
                tier_counts[tier_name] = len(picked)
        selected_skus = sorted(set(selected_list))

    logger.info(
        "Slice selected: date=[%s, %s], stores=%d %s, skus=%d (tiers=%s)",
        cutoff_date_str,
        max_date_str,
        len(selected_stores),
        selected_stores,
        len(selected_skus),
        tier_counts,
    )
    return {
        "cutoff_date": cutoff_date_str,
        "max_date": max_date_str,
        "selected_stores": selected_stores,
        "selected_skus": selected_skus,
        "velocity_tier_counts": tier_counts,
        "peak_ram_mb": peak_ram,
    }


def _copy_dataframe(
    cursor: psycopg2.extensions.cursor,
    copy_sql: str,
    df: pd.DataFrame,
    columns: list[str],
) -> None:
    """Bulk-load a DataFrame into PostgreSQL via COPY FROM STDIN."""
    if df.empty:
        return
    buffer = io.StringIO()
    df[columns].to_csv(buffer, index=False, header=False)
    buffer.seek(0)
    cursor.copy_expert(copy_sql, buffer)
    buffer.close()


def apply_schema(conn: psycopg2.extensions.connection, schema_path: Path = SCHEMA_PATH) -> None:
    """Execute sql/01_schema.sql idempotently against PostgreSQL."""
    ddl = schema_path.read_text(encoding="utf-8")
    with conn.cursor() as cur:
        cur.execute(ddl)
    conn.commit()
    logger.info("Applied PostgreSQL schema from %s.", schema_path.name)


def _parse_onpromotion(series: pd.Series) -> np.ndarray:
    """Convert raw Favorita onpromotion column (True/False/blank) into strict booleans."""
    normalized = series.fillna("False").astype(str).str.strip().str.lower()
    return normalized.isin({"true", "1", "t", "yes"}).to_numpy(dtype=bool)


def run_ingestion() -> dict[str, Any]:
    """Execute full Phase 1 ingestion pipeline and return the manifest dictionary."""
    load_dotenv(PROJECT_ROOT / ".env")
    dataset_slug = os.getenv("KAGGLE_DATASET", "favorita-grocery-sales-forecasting")
    top_n_stores = int(os.getenv("INGEST_TOP_STORES", "15"))
    stratified_skus = int(os.getenv("INGEST_STRATIFIED_SKUS", "200"))
    lookback_months = int(os.getenv("INGEST_LOOKBACK_MONTHS", "24"))
    chunk_size = int(os.getenv("INGEST_CHUNK_SIZE", "250000"))

    ensure_raw_dataset(dataset_slug=dataset_slug, raw_dir=RAW_DIR)
    raw_file_meta = validate_raw_csv_headers(raw_dir=RAW_DIR)

    # Load and validate dimension CSVs
    stores_raw = pd.read_csv(RAW_DIR / "stores.csv")
    stores_df = pd.DataFrame(
        {
            "store_id": stores_raw["store_nbr"].astype("int32"),
            "city": stores_raw["city"].astype(str).str.strip(),
            "state": stores_raw["state"].astype(str).str.strip(),
            "store_type": stores_raw["type"].astype(str).str.strip().str.slice(0, 1),
            "cluster": stores_raw["cluster"].astype("int32"),
        }
    )
    if stores_df.isna().any().any() or (stores_df["store_id"] <= 0).any() or (stores_df["cluster"] < 0).any():
        raise ValueError("stores.csv failed non-null / non-negative validation.")

    items_raw = pd.read_csv(RAW_DIR / "items.csv")
    products_df = seed_product_economics(items_raw)
    del stores_raw, items_raw
    gc.collect()

    # Pass 1: Determine reproducible stratified slice
    train_path = RAW_DIR / "train.csv"
    slice_info = select_stratified_slice(
        train_path=train_path,
        products_df=products_df,
        top_n_stores=top_n_stores,
        stratified_sku_count=stratified_skus,
        lookback_months=lookback_months,
        chunk_size=chunk_size,
    )
    peak_ram = slice_info["peak_ram_mb"]
    cutoff_date = slice_info["cutoff_date"]
    max_date = slice_info["max_date"]
    selected_stores_set = set(slice_info["selected_stores"])
    selected_skus_set = set(slice_info["selected_skus"])
    total_window_days = max(1, (pd.Timestamp(max_date) - pd.Timestamp(cutoff_date)).days + 1)

    conn = psycopg2.connect(get_postgres_uri())
    try:
        apply_schema(conn, SCHEMA_PATH)

        with conn.cursor() as cur:
            # Ensure idempotent full reload without duplicate primary key conflicts
            cur.execute(
                "TRUNCATE TABLE inventory_policies, daily_sales, products, stores CASCADE;"
            )

            _copy_dataframe(
                cur,
                "COPY stores (store_id, city, state, store_type, cluster) FROM STDIN WITH (FORMAT CSV)",
                stores_df,
                ["store_id", "city", "state", "store_type", "cluster"],
            )
            _copy_dataframe(
                cur,
                (
                    "COPY products (sku_id, family, perishable, unit_cost, "
                    "selling_price, holding_cost_rate) FROM STDIN WITH (FORMAT CSV)"
                ),
                products_df,
                ["sku_id", "family", "perishable", "unit_cost", "selling_price", "holding_cost_rate"],
            )
            logger.info(
                "Bulk-loaded %d stores and %d products.",
                len(stores_df),
                len(products_df),
            )

            # Pass 2: Stream train.csv in chunks and COPY into daily_sales
            logger.info("Pass 2: Streaming filtered daily_sales into PostgreSQL via COPY...")
            clamped_negative_count = 0
            ingested_sales_rows = 0
            pair_sales_sum: dict[tuple[int, int], float] = defaultdict(float)

            reader = pd.read_csv(
                train_path,
                usecols=["date", "store_nbr", "item_nbr", "unit_sales", "onpromotion"],
                dtype={
                    "date": "string",
                    "store_nbr": "int32",
                    "item_nbr": "int32",
                    "unit_sales": "float32",
                    "onpromotion": "string",
                },
                chunksize=chunk_size,
            )

            copy_sales_sql = (
                "COPY daily_sales (sale_date, store_id, sku_id, units_sold, on_promotion) "
                "FROM STDIN WITH (FORMAT CSV)"
            )

            for chunk_idx, chunk in enumerate(reader, start=1):
                mask = (
                    (chunk["date"] >= cutoff_date)
                    & (chunk["date"] <= max_date)
                    & (chunk["store_nbr"].isin(selected_stores_set))
                    & (chunk["item_nbr"].isin(selected_skus_set))
                )
                filtered = chunk.loc[mask].copy()
                del chunk

                if not filtered.empty:
                    if filtered[["date", "store_nbr", "item_nbr", "unit_sales"]].isna().any().any():
                        raise ValueError("NULL values detected in required train.csv fields.")

                    raw_units = filtered["unit_sales"].to_numpy(dtype=np.float32)
                    neg_mask = raw_units < 0
                    clamped_negative_count += int(neg_mask.sum())
                    clean_units = np.round(np.maximum(raw_units, 0.0), 3).astype(np.float32)

                    if (clean_units < 0).any() or np.isnan(clean_units).any():
                        raise ValueError("Negative or NaN units_sold remained after sanitization.")

                    out_df = pd.DataFrame(
                        {
                            "sale_date": filtered["date"].astype(str),
                            "store_id": filtered["store_nbr"].astype("int32"),
                            "sku_id": filtered["item_nbr"].astype("int32"),
                            "units_sold": clean_units,
                            "on_promotion": _parse_onpromotion(filtered["onpromotion"]),
                        }
                    )

                    # Accumulate per-(store, sku) total sales for deterministic policy seeding
                    pair_grp = out_df.groupby(["store_id", "sku_id"], sort=False)["units_sold"].sum()
                    for (s_id, p_id), total_u in pair_grp.items():
                        pair_sales_sum[(int(s_id), int(p_id))] += float(total_u)

                    _copy_dataframe(
                        cur,
                        copy_sales_sql,
                        out_df,
                        ["sale_date", "store_id", "sku_id", "units_sold", "on_promotion"],
                    )
                    ingested_sales_rows += len(out_df)
                    del out_df, pair_grp, raw_units, clean_units

                del filtered
                if chunk_idx % 20 == 0:
                    gc.collect()
                    peak_ram = max(peak_ram, get_rss_mb())
                    logger.info(
                        "Pass 2 progress: %d chunks processed, %d sales rows copied (RSS=%.1f MB)",
                        chunk_idx,
                        ingested_sales_rows,
                        get_rss_mb(),
                    )

            gc.collect()
            peak_ram = max(peak_ram, get_rss_mb())

            # Seed inventory_policies deterministically for active (store_id, sku_id) pairs
            pair_avg_velocity = {
                pair: total_units / float(total_window_days)
                for pair, total_units in pair_sales_sum.items()
            }
            policies_df = seed_inventory_policies(pair_avg_velocity)
            _copy_dataframe(
                cur,
                (
                    "COPY inventory_policies (store_id, sku_id, current_stock, "
                    "supplier_lead_time_days, ordering_cost) FROM STDIN WITH (FORMAT CSV)"
                ),
                policies_df,
                ["store_id", "sku_id", "current_stock", "supplier_lead_time_days", "ordering_cost"],
            )
            logger.info("Bulk-loaded %d inventory_policies rows.", len(policies_df))

        conn.commit()

        # Verify authoritative row counts directly from PostgreSQL
        table_counts: dict[str, int] = {}
        with conn.cursor() as cur:
            cur.execute("SELECT COUNT(*) FROM stores;")
            table_counts["stores"] = int(cur.fetchone()[0])
            cur.execute("SELECT COUNT(*) FROM products;")
            table_counts["products"] = int(cur.fetchone()[0])
            cur.execute("SELECT COUNT(*) FROM daily_sales;")
            table_counts["daily_sales"] = int(cur.fetchone()[0])
            cur.execute("SELECT COUNT(*) FROM inventory_policies;")
            table_counts["inventory_policies"] = int(cur.fetchone()[0])
    except Exception:
        conn.rollback()
        raise
    finally:
        conn.close()

    peak_ram = max(peak_ram, get_rss_mb())
    manifest: dict[str, Any] = {
        "status": "completed",
        "dataset": dataset_slug,
        "ingested_at_utc": datetime.now(timezone.utc).isoformat(),
        "raw_files": raw_file_meta,
        "slice_config": {
            "top_stores_requested": top_n_stores,
            "selected_store_ids": slice_info["selected_stores"],
            "stratified_skus_requested": stratified_skus,
            "selected_sku_count": len(slice_info["selected_skus"]),
            "velocity_tier_counts": slice_info["velocity_tier_counts"],
            "lookback_months": lookback_months,
            "date_min": cutoff_date,
            "date_max": max_date,
            "chunk_size": chunk_size,
        },
        "clamped_negative_returns_count": clamped_negative_count,
        "table_row_counts": table_counts,
        "peak_ram_mb": round(peak_ram, 2),
    }

    CHECKPOINT_DIR.mkdir(parents=True, exist_ok=True)
    MANIFEST_PATH.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    logger.info(
        "Ingestion complete. Row counts=%s | Peak RAM=%.2f MB | Manifest=%s",
        table_counts,
        peak_ram,
        MANIFEST_PATH,
    )
    return manifest


if __name__ == "__main__":
    run_ingestion()
