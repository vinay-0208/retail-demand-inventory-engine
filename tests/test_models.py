"""Phase 3 Exit Gate tests: model artifacts, benchmark superiority, holdout isolation, residuals, SHAP & RAM."""

from __future__ import annotations

import json

import lightgbm as lgb
import numpy as np
import pandas as pd
import pyarrow.parquet as pq
import pytest

from src.ingestion import CHECKPOINT_DIR, MANIFEST_PATH
from src.models import (
    BENCHMARK_PATH,
    CV_FOLDS,
    HOLDOUT_START_DATE,
    MODEL_ARTIFACT_PATH,
    MODEL_FEATURES,
    RESIDUAL_STATS_PATH,
    SHAP_SUMMARY_PATH,
    clamp_predictions,
)


def test_phase3_artifacts_and_fold_checkpoints_exist():
    """Verify all Phase 3 artifacts and 3 CV fold checkpoints exist and are non-empty."""
    for path in (MODEL_ARTIFACT_PATH, RESIDUAL_STATS_PATH, SHAP_SUMMARY_PATH, BENCHMARK_PATH):
        assert path.is_file() and path.stat().st_size > 0, f"Missing or empty artifact: {path}"

    for cfg in CV_FOLDS:
        k = cfg["fold"]
        fold_json = CHECKPOINT_DIR / f"cv_fold_{k}.json"
        fold_preds = CHECKPOINT_DIR / f"fold_{k}_preds.parquet"
        assert fold_json.is_file() and fold_json.stat().st_size > 0
        assert fold_preds.is_file() and fold_preds.stat().st_size > 0

    # Confirm serialized LightGBM booster loads cleanly
    booster = lgb.Booster(model_file=str(MODEL_ARTIFACT_PATH))
    assert booster.num_trees() > 0
    assert booster.feature_name() == MODEL_FEATURES


def test_lightgbm_beats_baselines_on_mean_oos_wape():
    """Verify Global Tweedie LightGBM beats Seasonal Naive (>= 12% reduction) and 14-Day MA."""
    benchmark = json.loads(BENCHMARK_PATH.read_text(encoding="utf-8"))
    assert benchmark["status"] == "completed"
    assert benchmark["peak_ram_mb"] < 4096.0

    summary = benchmark["summary_by_model"]
    sn_wape = summary["seasonal_naive"]["mean_wape"]
    ma14_wape = summary["moving_avg_14"]["mean_wape"]
    lgbm_wape = summary["lightgbm_tweedie"]["mean_wape"]

    assert lgbm_wape < sn_wape, f"LGBM WAPE ({lgbm_wape}) did not beat Seasonal Naive ({sn_wape})"
    assert lgbm_wape < ma14_wape, f"LGBM WAPE ({lgbm_wape}) did not beat 14-Day MA ({ma14_wape})"
    assert benchmark["wape_reduction_vs_seasonal_naive_pct"] >= 12.0, (
        f"Expected >= 12% WAPE reduction over Seasonal Naive, got "
        f"{benchmark['wape_reduction_vs_seasonal_naive_pct']}%"
    )


def test_zero_training_leakage_from_holdout_window():
    """Verify zero training or CV fold rows touch the reserved Phase 4 holdout (>= 2017-06-17)."""
    benchmark = json.loads(BENCHMARK_PATH.read_text(encoding="utf-8"))
    holdout_start = pd.Timestamp(HOLDOUT_START_DATE)

    assert pd.Timestamp(benchmark["train_max_date"]) < holdout_start
    assert benchmark["holdout_start_date"] == HOLDOUT_START_DATE
    assert benchmark["holdout_unseen_rows"] > 0

    for fold in benchmark["folds"]:
        train_end = pd.Timestamp(fold["train_end"])
        test_start = pd.Timestamp(fold["test_start"])
        test_end = pd.Timestamp(fold["test_end"])
        assert train_end < test_start
        assert (test_start - train_end).days > benchmark["purge_gap_days"]
        assert test_end < holdout_start

        preds_df = pq.read_table(
            CHECKPOINT_DIR / f"fold_{fold['fold']}_preds.parquet",
            columns=["sale_date", "lgbm_pred", "rolling_max_30"],
        ).to_pandas()
        assert pd.to_datetime(preds_df["sale_date"]).max() < holdout_start
        assert (preds_df["lgbm_pred"] >= 0.0).all()
        has_cap = preds_df["rolling_max_30"].notna() & (preds_df["rolling_max_30"] > 0.0)
        assert (
            preds_df.loc[has_cap, "lgbm_pred"]
            <= 3.0 * preds_df.loc[has_cap, "rolling_max_30"] + 1e-4
        ).all()


def test_all_2659_pairs_have_finite_positive_residual_std():
    """Verify sku_residual_stats.parquet covers all 2,659 pairs with finite positive residual_std."""
    ing_manifest = json.loads(MANIFEST_PATH.read_text(encoding="utf-8"))
    expected_pairs = ing_manifest["table_row_counts"]["inventory_policies"]

    stats = pq.read_table(RESIDUAL_STATS_PATH).to_pandas()
    assert len(stats) == expected_pairs
    assert stats[["store_id", "sku_id"]].drop_duplicates().shape[0] == expected_pairs
    assert np.isfinite(stats["residual_std"].to_numpy()).all()
    assert (stats["residual_std"] > 0.0).all()
    assert np.isfinite(stats["historical_max_30"].to_numpy()).all()
    assert (stats["historical_max_30"] >= 0.0).all()


def test_shap_summary_rankings_valid():
    """Verify shap_summary.json contains valid ranked feature importances from <= 5,000 rows."""
    shap_data = json.loads(SHAP_SUMMARY_PATH.read_text(encoding="utf-8"))
    assert 0 < shap_data["sample_rows"] <= 5000
    features = shap_data["features"]
    assert len(features) == len(MODEL_FEATURES)
    assert {f["feature"] for f in features} == set(MODEL_FEATURES)

    imps = [f["mean_abs_shap"] for f in features]
    assert all(np.isfinite(v) and v >= 0.0 for v in imps)
    assert imps[0] > 0.0
    assert imps == sorted(imps, reverse=True), "SHAP features must be sorted descending"
    assert [f["rank"] for f in features] == list(range(1, len(MODEL_FEATURES) + 1))


def test_prediction_clamping_guardrails():
    """Verify clamp_predictions enforces non-negativity, 3x rolling_max_30 cap, and short-history fallback."""
    raw = np.array([-5.0, 12.0, 500.0, 20.0], dtype=np.float32)
    rmax = np.array([10.0, 10.0, 10.0, 10.0], dtype=np.float32)
    l7 = np.array([4.0, 4.0, 4.0, 7.5], dtype=np.float32)
    hist = np.array([30, 30, 30, 10], dtype=np.int32)

    clamped = clamp_predictions(raw, rmax, l7, hist)
    assert np.allclose(clamped, np.array([0.0, 12.0, 30.0, 7.5], dtype=np.float32))
