"""Phase 2 Exit Gate tests: calendar spine completeness, stockout imputation, zero leakage, dtypes & RAM."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
import pytest

from src.features import (
    DEFAULT_HORIZON,
    FEATURE_COLUMNS_ORDER,
    FEATURES_MANIFEST_PATH,
    MERGED_FEATURES_PATH,
    SHIFTED_FEATURE_COLUMNS,
    compute_horizon_shifted_features,
    impute_stockouts_and_flag_promos,
    load_holidays_table,
    load_shifted_oil_prices,
    run_feature_pipeline,
    store_checkpoint_path,
)
from src.ingestion import CHECKPOINT_DIR, MANIFEST_PATH, RAW_DIR


def test_store_checkpoints_and_merged_parquet_exist():
    """Verify all 15 store ZSTD Parquet checkpoints, merged features_h7.parquet, and manifest exist."""
    ing_manifest = json.loads(MANIFEST_PATH.read_text(encoding="utf-8"))
    expected_stores = ing_manifest["slice_config"]["selected_store_ids"]

    assert FEATURES_MANIFEST_PATH.is_file(), f"Missing {FEATURES_MANIFEST_PATH}"
    assert MERGED_FEATURES_PATH.is_file(), f"Missing {MERGED_FEATURES_PATH}"

    feat_manifest = json.loads(FEATURES_MANIFEST_PATH.read_text(encoding="utf-8"))
    assert feat_manifest["status"] == "completed"
    assert feat_manifest["horizon_days"] == DEFAULT_HORIZON
    assert feat_manifest["store_ids"] == expected_stores
    assert feat_manifest["peak_ram_mb"] < 4096.0

    for store_id in expected_stores:
        path = store_checkpoint_path(store_id, CHECKPOINT_DIR)
        assert path.is_file() and path.stat().st_size > 0, f"Missing checkpoint for store {store_id}"


def test_zero_date_gaps_and_identical_date_counts_across_all_pairs():
    """Verify every (store_id, sku_id) pair has identical, contiguous daily dates [2015-08-15, 2017-08-15]."""
    feat_manifest = json.loads(FEATURES_MANIFEST_PATH.read_text(encoding="utf-8"))
    expected_min = pd.Timestamp(feat_manifest["date_min"])
    expected_max = pd.Timestamp(feat_manifest["date_max"])
    expected_days = (expected_max - expected_min).days + 1
    assert expected_min == pd.Timestamp("2015-08-15")
    assert expected_max == pd.Timestamp("2017-08-15")
    assert feat_manifest["dates_per_pair"] == expected_days

    total_rows_checked = 0
    for store_id in feat_manifest["store_ids"]:
        df = pq.read_table(
            store_checkpoint_path(store_id, CHECKPOINT_DIR),
            columns=["sale_date", "store_id", "sku_id"],
        ).to_pandas()
        total_rows_checked += len(df)
        per_sku_counts = df.groupby("sku_id")["sale_date"].agg(["count", "nunique", "min", "max"])
        assert (per_sku_counts["count"] == expected_days).all(), f"Duplicate/missing dates in store {store_id}"
        assert (per_sku_counts["nunique"] == expected_days).all(), f"Non-unique dates in store {store_id}"
        assert (per_sku_counts["min"] == expected_min).all()
        assert (per_sku_counts["max"] == expected_max).all()

    assert total_rows_checked == pq.read_metadata(MERGED_FEATURES_PATH).num_rows


def test_schema_and_downcast_dtypes():
    """Verify required columns exist and numeric columns are strictly downcast to float32/int32."""
    feat_manifest = json.loads(FEATURES_MANIFEST_PATH.read_text(encoding="utf-8"))
    sample_df = pq.read_table(store_checkpoint_path(feat_manifest["store_ids"][0], CHECKPOINT_DIR)).to_pandas()

    assert list(sample_df.columns) == FEATURE_COLUMNS_ORDER

    float32_cols = [
        "units_sold",
        "adjusted_demand",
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
    int32_cols = [
        "store_id",
        "sku_id",
        "cluster",
        "family_encoded",
        "day_of_week",
        "is_weekend",
        "is_payday_window",
        "is_holiday",
        "promo_lift_regime",
    ]
    bool_cols = ["on_promotion", "perishable", "is_stockout"]

    for col in float32_cols:
        assert sample_df[col].dtype == np.float32, f"{col} dtype is {sample_df[col].dtype}, expected float32"
    for col in int32_cols:
        assert sample_df[col].dtype == np.int32, f"{col} dtype is {sample_df[col].dtype}, expected int32"
    for col in bool_cols:
        assert sample_df[col].dtype == bool, f"{col} dtype is {sample_df[col].dtype}, expected bool"

    assert (sample_df["units_sold"] >= 0).all()
    assert (sample_df["adjusted_demand"] >= 0).all()
    assert sample_df["oil_price_lag_7"].notna().all(), "oil_price_lag_7 should have zero NaNs over 2015-2017"


def test_stockout_imputation_positive_on_detected_and_controlled_runs():
    """Verify >= 3 non-promo consecutive zero days on active items impute positive trailing non-zero median."""
    # 1. Controlled synthetic unit test for exact mathematical behavior
    dates = pd.date_range("2016-01-01", periods=40, freq="D")
    units = np.full(40, 10.0, dtype=np.float32)
    units[25:30] = 0.0  # 5-day non-promo stockout run
    synthetic = pd.DataFrame(
        {
            "sale_date": dates,
            "store_id": np.int32(1),
            "sku_id": np.int32(100),
            "units_sold": units,
            "on_promotion": np.zeros(40, dtype=bool),
            "family": "GROCERY I",
            "perishable": False,
            "city": "Quito",
            "state": "Pichincha",
            "cluster": np.int32(5),
        }
    )
    out = impute_stockouts_and_flag_promos(synthetic)
    # Days 0..24: normal sales; Days 25, 26: consec_zero 1, 2 (not yet >=3); Days 27, 28, 29: stockout imputed!
    assert not out.loc[25, "is_stockout"]
    assert not out.loc[26, "is_stockout"]
    assert out.loc[27:29, "is_stockout"].all()
    assert np.allclose(out.loc[27:29, "adjusted_demand"].to_numpy(), 10.0)

    # 2. Real Kaggle feature checkpoints: every flagged stockout must have units_sold == 0 and adjusted_demand > 0
    feat_manifest = json.loads(FEATURES_MANIFEST_PATH.read_text(encoding="utf-8"))
    assert feat_manifest["total_stockout_imputed_rows"] > 0, "Expected real stockout runs in Favorita dataset"
    first_store = pq.read_table(
        store_checkpoint_path(feat_manifest["store_ids"][0], CHECKPOINT_DIR),
        columns=["units_sold", "adjusted_demand", "is_stockout", "on_promotion"],
    ).to_pandas()
    flagged = first_store.loc[first_store["is_stockout"]]
    assert len(flagged) > 0
    assert (flagged["units_sold"] == 0.0).all()
    assert (~flagged["on_promotion"]).all()
    assert (flagged["adjusted_demand"] > 0.0).all()


def test_strict_zero_leakage_horizon_invariance():
    """Perturbing target values inside (target_date - H, target_date + k] must NOT alter ANY feature at target_date."""
    dates = pd.date_range("2016-01-01", periods=90, freq="D")
    rng = np.random.default_rng(42)
    base_units = rng.uniform(5.0, 25.0, size=90).astype(np.float32)
    base_units[40:44] = 0.0  # include a stockout streak before cutoff

    base_df = pd.DataFrame(
        {
            "sale_date": dates,
            "store_id": np.int32(44),
            "sku_id": np.int32(103665),
            "units_sold": base_units.copy(),
            "on_promotion": (np.arange(90) % 10 == 0),
            "family": "GROCERY I",
            "perishable": False,
            "city": "Quito",
            "state": "Pichincha",
            "cluster": np.int32(5),
        }
    )

    holidays_df = load_holidays_table(RAW_DIR)
    oil_df = load_shifted_oil_prices(RAW_DIR, horizon=DEFAULT_HORIZON)
    family_enc = {"GROCERY I": 0}

    target_idx = 70  # target_date = 2016-03-11; forecast origin = target_idx - 7 = 63
    cutoff_idx = target_idx - DEFAULT_HORIZON  # 63 -> strictly <= 63 allowed

    perturbed_df = base_df.copy()
    # Wildly perturb ALL units_sold strictly AFTER target_date - H (indices 64..89)
    perturbed_df.loc[cutoff_idx + 1 :, "units_sold"] = np.float32(99_999.0)

    feat_base = compute_horizon_shifted_features(
        base_df, horizon=DEFAULT_HORIZON, holidays_df=holidays_df, oil_df=oil_df, family_encoding=family_enc
    )
    feat_perturbed = compute_horizon_shifted_features(
        perturbed_df, horizon=DEFAULT_HORIZON, holidays_df=holidays_df, oil_df=oil_df, family_encoding=family_enc
    )

    # Every lag and rolling feature at target_idx MUST be bit-for-bit identical!
    for col in SHIFTED_FEATURE_COLUMNS:
        v_base = feat_base.loc[target_idx, col]
        v_pert = feat_perturbed.loc[target_idx, col]
        assert np.isclose(v_base, v_pert, rtol=0.0, atol=0.0), (
            f"LEAKAGE DETECTED in column '{col}' at target_idx={target_idx}: base={v_base}, perturbed={v_pert}"
        )

    # Direct exact identity check on real checkpoint: lag_7[t] == adjusted_demand[t - 7]
    feat_manifest = json.loads(FEATURES_MANIFEST_PATH.read_text(encoding="utf-8"))
    store_df = pq.read_table(
        store_checkpoint_path(feat_manifest["store_ids"][0], CHECKPOINT_DIR),
        columns=["sku_id", "sale_date", "adjusted_demand", "lag_7", "lag_14", "lag_28", "rolling_mean_7"],
    ).to_pandas()
    sample_sku = store_df["sku_id"].iloc[0]
    sku_slice = store_df.loc[store_df["sku_id"] == sample_sku].reset_index(drop=True)

    assert sku_slice.loc[: DEFAULT_HORIZON - 1, "lag_7"].isna().all()
    assert np.allclose(
        sku_slice.loc[DEFAULT_HORIZON:, "lag_7"].to_numpy(),
        sku_slice.loc[: len(sku_slice) - DEFAULT_HORIZON - 1, "adjusted_demand"].to_numpy(),
    )
    assert np.allclose(
        sku_slice.loc[28:, "lag_28"].to_numpy(),
        sku_slice.loc[: len(sku_slice) - 29, "adjusted_demand"].to_numpy(),
    )
    # Check rolling_mean_7 at index 50 equals mean of adjusted_demand[37..43] (max timestamp = 50 - 7 = 43)
    expected_rm7 = sku_slice.loc[50 - 7 - 6 : 50 - 7, "adjusted_demand"].mean()
    assert sku_slice.loc[50, "rolling_mean_7"] == pytest.approx(expected_rm7, rel=1e-5)


def test_rerunning_pipeline_skips_cached_partitions():
    """Verify resume logic skips already-cached store Parquet checkpoints."""
    manifest = run_feature_pipeline(force=False)
    assert manifest["status"] == "completed"
    assert all(info["cached"] is True for info in manifest["store_checkpoints"].values())
