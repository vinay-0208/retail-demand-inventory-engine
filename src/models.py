"""Phase 3: Progressive Forecasting Models, Rolling-Origin Backtest & SHAP Explainability.

Loads data/checkpoints/features_h7.parquet via PyArrow column projection, strictly
holds out the final 60 days (2017-06-17..2017-08-15) unseen for Phase 4 simulation,
runs a 3-fold expanding-window backtest comparing Seasonal Naive, 14-Day Moving Average,
Holt-Winters Exponential Smoothing, and Global Tweedie LightGBM, checkpoints each fold
to data/checkpoints/cv_fold_<k>.json, trains the final model strictly prior to
2017-06-17, computes OOF residual_std & historical_max_30 for all 2,659 pairs, and
exports global SHAP importances and model artifacts into artifacts/.
"""

from __future__ import annotations

import gc
import json
import logging
import warnings
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import lightgbm as lgb
import numpy as np
import pandas as pd
import pyarrow.parquet as pq
import shap
from statsmodels.tsa.holtwinters import ExponentialSmoothing

from src.features import MERGED_FEATURES_PATH
from src.ingestion import CHECKPOINT_DIR, PROJECT_ROOT, get_rss_mb
from src.metrics import assign_velocity_tiers, compute_mae, compute_wape, evaluate_by_velocity_tier

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(message)s",
)
logger = logging.getLogger(__name__)

ARTIFACTS_DIR = PROJECT_ROOT / "artifacts"
MODEL_ARTIFACT_PATH = ARTIFACTS_DIR / "lgbm_demand_model.txt"
RESIDUAL_STATS_PATH = ARTIFACTS_DIR / "sku_residual_stats.parquet"
SHAP_SUMMARY_PATH = ARTIFACTS_DIR / "shap_summary.json"
BENCHMARK_PATH = ARTIFACTS_DIR / "model_benchmark.json"

HOLDOUT_START_DATE = "2017-06-17"
HOLDOUT_END_DATE = "2017-08-15"
PURGE_GAP_DAYS = 7

CV_FOLDS: list[dict[str, str | int]] = [
    {"fold": 1, "test_start": "2017-03-19", "test_end": "2017-04-17"},
    {"fold": 2, "test_start": "2017-04-18", "test_end": "2017-05-17"},
    {"fold": 3, "test_start": "2017-05-18", "test_end": "2017-06-16"},
]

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

CATEGORICAL_FEATURES: list[str] = [
    "store_id",
    "cluster",
    "family_encoded",
    "day_of_week",
]

REQUIRED_LOAD_COLUMNS: list[str] = [
    "sale_date",
    "store_id",
    "sku_id",
    "adjusted_demand",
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

LGBM_PARAMS: dict[str, Any] = {
    "objective": "tweedie",
    "tweedie_variance_power": 1.3,
    "metric": "mae",
    "learning_rate": 0.05,
    "num_leaves": 63,
    "min_child_samples": 50,
    "subsample": 0.8,
    "subsample_freq": 1,
    "colsample_bytree": 0.8,
    "reg_alpha": 0.1,
    "reg_lambda": 1.0,
    "n_jobs": -1,
    "seed": 42,
    "deterministic": True,
    "force_row_wise": True,
    "verbose": -1,
}


def clamp_predictions(
    raw_preds: np.ndarray,
    rolling_max_30: np.ndarray,
    lag_7: np.ndarray,
    history_days: np.ndarray | None = None,
) -> np.ndarray:
    """Enforce prediction guardrails: 0 <= y_hat <= 3 * rolling_max_30, fallback to lag_7 if history < 14."""
    preds = np.asarray(raw_preds, dtype=np.float32).copy()
    rmax = np.asarray(rolling_max_30, dtype=np.float32)
    l7 = np.nan_to_num(np.asarray(lag_7, dtype=np.float32), nan=0.0)

    if history_days is not None:
        short_mask = np.asarray(history_days) < 14
        preds = np.where(short_mask, l7, preds)

    preds = np.nan_to_num(preds, nan=0.0, posinf=0.0, neginf=0.0)
    preds = np.maximum(preds, np.float32(0.0))

    has_cap = np.isfinite(rmax) & (rmax > 0.0)
    upper_cap = np.float32(3.0) * rmax
    preds = np.where(has_cap, np.minimum(preds, upper_cap), preds)
    return preds.astype(np.float32)


def _prepare_feature_matrix(df: pd.DataFrame) -> pd.DataFrame:
    """Return compact float32/int32 feature frame suitable for LightGBM and SHAP."""
    X = df[MODEL_FEATURES].copy()
    for col in ("perishable", "on_promotion"):
        X[col] = X[col].astype("int32")
    return X


def _predict_holt_winters_fold(
    train_df: pd.DataFrame,
    test_df: pd.DataFrame,
    ma14_preds: np.ndarray,
) -> tuple[np.ndarray, int]:
    """Fit additive Holt-Winters (seasonal_periods=7) on top 10% low-intermittency SKUs (CV < 0.6).

    Falls back to 14-day moving average on remaining intermittent/lower-volume series.
    Returns (full_fold_predictions, n_hw_fitted_series).
    """
    # Restrict training window to trailing 180 days for fast, stable seasonal estimation
    train_max = train_df["sale_date"].max()
    hw_start = train_max - pd.Timedelta(days=180)
    recent = train_df.loc[train_df["sale_date"] >= hw_start, ["store_id", "sku_id", "sale_date", "adjusted_demand"]]

    stats = (
        recent.groupby(["store_id", "sku_id"], sort=False)["adjusted_demand"]
        .agg(["sum", "mean", "std", "count"])
        .reset_index()
    )
    stats["cv"] = stats["std"] / stats["mean"].replace(0.0, np.nan)
    eligible = stats.loc[(stats["count"] >= 28) & (stats["mean"] > 0.0) & (stats["cv"] < 0.6)]
    top_n = max(1, int(round(0.10 * len(stats))))
    hw_pairs = eligible.nlargest(top_n, "sum")[["store_id", "sku_id"]]
    hw_pair_set = set(zip(hw_pairs["store_id"].astype(int), hw_pairs["sku_id"].astype(int)))

    preds = ma14_preds.astype(np.float32).copy()
    if not hw_pair_set:
        return preds, 0

    test_dates = sorted(test_df["sale_date"].unique())
    horizon_len = len(test_dates)
    gap_days = int((pd.Timestamp(test_dates[0]) - pd.Timestamp(train_max)).days)
    forecast_steps = max(horizon_len, gap_days - 1 + horizon_len)
    start_offset = max(0, gap_days - 1)

    recent_indexed = recent.set_index(["store_id", "sku_id"]).sort_index()
    test_key_to_idx: dict[tuple[int, int], np.ndarray] = {}
    for (s_id, p_id), grp_idx in test_df.groupby(["store_id", "sku_id"], sort=False).groups.items():
        pair = (int(s_id), int(p_id))
        if pair in hw_pair_set:
            test_key_to_idx[pair] = grp_idx.to_numpy()

    fitted_count = 0
    failed_count = 0
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        for pair, idx_arr in test_key_to_idx.items():
            try:
                series = recent_indexed.loc[pair, "adjusted_demand"].to_numpy(dtype=np.float64)
                if series.size < 28 or np.all(series == series[0]):
                    continue
                model = ExponentialSmoothing(
                    series,
                    trend="add",
                    seasonal="add",
                    seasonal_periods=7,
                    initialization_method="estimated",
                )
                fit = model.fit(optimized=True, use_brute=False)
                fcst = np.asarray(fit.forecast(forecast_steps), dtype=np.float64)
                window_fcst = fcst[start_offset : start_offset + len(idx_arr)]
                if len(window_fcst) == len(idx_arr) and np.all(np.isfinite(window_fcst)):
                    preds[idx_arr] = np.maximum(window_fcst, 0.0).astype(np.float32)
                    fitted_count += 1
            except Exception:
                # Keep safe MA-14 fallback on numerical non-convergence
                failed_count += 1
                continue

    if failed_count > 0:
        logger.warning(
            "Holt-Winters fell back to MA-14 on %d/%d candidate series due to non-convergence.",
            failed_count,
            len(test_key_to_idx),
        )
    return preds, fitted_count


def _train_lgbm_fold(
    train_df: pd.DataFrame,
    test_df: pd.DataFrame,
) -> tuple[np.ndarray, int]:
    """Train Tweedie LightGBM with internal purged early stopping and return clamped fold preds."""
    train_max = train_df["sale_date"].max()
    es_val_start = train_max - pd.Timedelta(days=13)  # 14-day internal early-stopping slice
    es_train_end = es_val_start - pd.Timedelta(days=PURGE_GAP_DAYS + 1)

    fit_mask = train_df["sale_date"] <= es_train_end
    val_mask = train_df["sale_date"] >= es_val_start

    fit_slice = train_df.loc[fit_mask]
    val_slice = train_df.loc[val_mask]

    y_fit = fit_slice["adjusted_demand"].to_numpy(dtype=np.float32)
    y_val = val_slice["adjusted_demand"].to_numpy(dtype=np.float32)
    if (y_fit < 0).any() or (y_val < 0).any():
        raise ValueError("Negative target values detected prior to Tweedie LightGBM training.")

    X_fit = _prepare_feature_matrix(fit_slice)
    X_val = _prepare_feature_matrix(val_slice)

    dtrain = lgb.Dataset(
        X_fit,
        label=y_fit,
        categorical_feature=CATEGORICAL_FEATURES,
        free_raw_data=True,
    )
    dval = lgb.Dataset(
        X_val,
        label=y_val,
        categorical_feature=CATEGORICAL_FEATURES,
        reference=dtrain,
        free_raw_data=True,
    )

    del X_fit, X_val, fit_slice, val_slice
    gc.collect()

    booster = lgb.train(
        LGBM_PARAMS,
        dtrain,
        num_boost_round=1000,
        valid_sets=[dval],
        callbacks=[lgb.early_stopping(stopping_rounds=50, verbose=False)],
    )
    best_iter = int(booster.best_iteration or 300)

    X_test = _prepare_feature_matrix(test_df)
    raw_preds = booster.predict(X_test, num_iteration=best_iter)
    clamped = clamp_predictions(
        raw_preds=raw_preds,
        rolling_max_30=test_df["rolling_max_30"].to_numpy(dtype=np.float32),
        lag_7=test_df["lag_7"].to_numpy(dtype=np.float32),
    )

    del dtrain, dval, X_test, booster
    gc.collect()
    return clamped, best_iter


def _compute_oof_residual_stats(
    oof_df: pd.DataFrame,
    pre_holdout_df: pd.DataFrame,
) -> pd.DataFrame:
    """Compute residual_std and historical_max_30 for all active (store_id, sku_id) pairs."""
    work = oof_df.copy()
    work["residual"] = work["adjusted_demand"].astype(np.float64) - work["lgbm_pred"].astype(np.float64)
    work["abs_err"] = np.abs(work["residual"])

    pair_oof = (
        work.groupby(["store_id", "sku_id"], sort=False)
        .agg(
            n_oof_obs=("residual", "count"),
            raw_residual_std=("residual", "std"),
            sum_abs_err=("abs_err", "sum"),
            sum_actual=("adjusted_demand", "sum"),
            oof_mae=("abs_err", "mean"),
        )
        .reset_index()
    )
    pair_oof["oof_wape"] = np.where(
        pair_oof["sum_actual"] > 0.0,
        pair_oof["sum_abs_err"] / pair_oof["sum_actual"],
        0.0,
    )

    # Full universe of active (store_id, sku_id) pairs from strictly pre-holdout data
    all_pairs = (
        pre_holdout_df.groupby(["store_id", "sku_id"], sort=False)
        .agg(
            family_encoded=("family_encoded", "first"),
            full_max=("adjusted_demand", "max"),
        )
        .reset_index()
    )

    # historical_max_30 strictly over final 30 pre-holdout days (2017-05-18..2017-06-16)
    pre_max_date = pre_holdout_df["sale_date"].max()
    win_start = pre_max_date - pd.Timedelta(days=29)
    last_30 = (
        pre_holdout_df.loc[pre_holdout_df["sale_date"] >= win_start]
        .groupby(["store_id", "sku_id"], sort=False)["adjusted_demand"]
        .max()
        .reset_index(name="last_30_max")
    )

    stats = all_pairs.merge(pair_oof, on=["store_id", "sku_id"], how="left").merge(
        last_30, on=["store_id", "sku_id"], how="left"
    )
    stats["n_oof_obs"] = stats["n_oof_obs"].fillna(0).astype("int32")
    stats["historical_max_30"] = np.where(
        stats["last_30_max"].fillna(0.0) > 0.0,
        stats["last_30_max"].fillna(0.0),
        stats["full_max"].fillna(0.0),
    ).astype("float32")

    # Fallback hierarchy: pair OOF std -> family median std -> global median std
    valid_pair = (
        (stats["n_oof_obs"] >= 10)
        & np.isfinite(stats["raw_residual_std"].fillna(np.nan))
        & (stats["raw_residual_std"].fillna(0.0) > 1e-4)
    )
    valid_only = stats.loc[valid_pair]
    family_median = valid_only.groupby("family_encoded")["raw_residual_std"].median().to_dict()
    global_median = float(valid_only["raw_residual_std"].median())
    if not np.isfinite(global_median) or global_median <= 0.0:
        global_median = 1.0

    resolved_std = np.empty(len(stats), dtype=np.float32)
    fallback_labels: list[str] = []
    for idx, row in stats.iterrows():
        raw_val = row["raw_residual_std"]
        if bool(valid_pair.iloc[idx]):
            resolved_std[idx] = np.float32(raw_val)
            fallback_labels.append("none")
        else:
            fam_val = family_median.get(int(row["family_encoded"]))
            if fam_val is not None and np.isfinite(fam_val) and fam_val > 1e-4:
                resolved_std[idx] = np.float32(fam_val)
                fallback_labels.append("family")
            else:
                resolved_std[idx] = np.float32(global_median)
                fallback_labels.append("global")

    out = pd.DataFrame(
        {
            "store_id": stats["store_id"].astype("int32"),
            "sku_id": stats["sku_id"].astype("int32"),
            "family_encoded": stats["family_encoded"].astype("int32"),
            "residual_std": resolved_std.astype("float32"),
            "historical_max_30": stats["historical_max_30"].astype("float32"),
            "oof_wape": stats["oof_wape"].fillna(0.0).astype("float32"),
            "oof_mae": stats["oof_mae"].fillna(0.0).astype("float32"),
            "n_oof_obs": stats["n_oof_obs"].astype("int32"),
            "fallback_used": fallback_labels,
        }
    ).sort_values(["store_id", "sku_id"]).reset_index(drop=True)
    return out


def _compute_shap_summary(
    booster: lgb.Booster,
    sample_pool_df: pd.DataFrame,
    max_rows: int = 5000,
) -> dict[str, Any]:
    """Compute global SHAP TreeExplainer feature importances on a stratified sample <= 5,000 rows."""
    rng = np.random.default_rng(42)
    # Stratified sample across stores
    stores = sorted(sample_pool_df["store_id"].unique().tolist())
    per_store = max(1, max_rows // len(stores))
    parts: list[pd.DataFrame] = []
    for s_id in stores:
        sub = sample_pool_df.loc[sample_pool_df["store_id"] == s_id]
        n_take = min(per_store, len(sub))
        idx = rng.choice(len(sub), size=n_take, replace=False)
        parts.append(sub.iloc[idx])

    sample_df = pd.concat(parts, ignore_index=True)
    if len(sample_df) > max_rows:
        sample_df = sample_df.iloc[:max_rows].reset_index(drop=True)

    X_sample = _prepare_feature_matrix(sample_df)
    explainer = shap.TreeExplainer(booster)
    shap_values = explainer.shap_values(X_sample)
    if isinstance(shap_values, list):
        shap_values = shap_values[0]

    mean_abs = np.mean(np.abs(np.asarray(shap_values, dtype=np.float64)), axis=0)
    total_imp = float(np.sum(mean_abs)) or 1.0

    ranked = sorted(
        [
            {
                "feature": feat,
                "mean_abs_shap": round(float(val), 6),
                "importance_share_pct": round(100.0 * float(val) / total_imp, 2),
            }
            for feat, val in zip(MODEL_FEATURES, mean_abs)
        ],
        key=lambda item: -item["mean_abs_shap"],
    )
    for rank_idx, item in enumerate(ranked, start=1):
        item["rank"] = rank_idx

    return {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "sample_rows": int(len(X_sample)),
        "explainer": "shap.TreeExplainer",
        "features": ranked,
    }


def run_modeling_pipeline(force: bool = False) -> dict[str, Any]:
    """Execute full Phase 3 backtest, final model training, residual stats, and SHAP export."""
    ARTIFACTS_DIR.mkdir(parents=True, exist_ok=True)
    CHECKPOINT_DIR.mkdir(parents=True, exist_ok=True)

    peak_ram = get_rss_mb()
    logger.info("Loading %s via PyArrow column projection...", MERGED_FEATURES_PATH.name)
    df = pq.read_table(MERGED_FEATURES_PATH, columns=REQUIRED_LOAD_COLUMNS).to_pandas()
    df["sale_date"] = pd.to_datetime(df["sale_date"])
    peak_ram = max(peak_ram, get_rss_mb())
    logger.info("Loaded feature store: %d rows (RSS=%.1f MB)", len(df), get_rss_mb())

    # Strictly separate pre-holdout development data from unseen Phase 4 holdout (>= 2017-06-17)
    holdout_ts = pd.Timestamp(HOLDOUT_START_DATE)
    pre_holdout = df.loc[df["sale_date"] < holdout_ts].copy()
    holdout_rows = int((df["sale_date"] >= holdout_ts).sum())
    del df
    gc.collect()
    peak_ram = max(peak_ram, get_rss_mb())

    train_max_date_str = pd.Timestamp(pre_holdout["sale_date"].max()).strftime("%Y-%m-%d")
    if train_max_date_str >= HOLDOUT_START_DATE:
        raise RuntimeError(f"Holdout leakage detected: pre_holdout max date is {train_max_date_str}")

    logger.info(
        "Strict temporal split enforced: pre-holdout=%d rows (max=%s), unseen Phase 4 holdout=%d rows ([%s..%s])",
        len(pre_holdout),
        train_max_date_str,
        holdout_rows,
        HOLDOUT_START_DATE,
        HOLDOUT_END_DATE,
    )

    fold_reports: list[dict[str, Any]] = []
    oof_parts: list[pd.DataFrame] = []
    best_iterations: list[int] = []

    for fold_cfg in CV_FOLDS:
        k = int(fold_cfg["fold"])
        test_start = pd.Timestamp(str(fold_cfg["test_start"]))
        test_end = pd.Timestamp(str(fold_cfg["test_end"]))
        train_end = test_start - pd.Timedelta(days=PURGE_GAP_DAYS + 1)

        fold_json_path = CHECKPOINT_DIR / f"cv_fold_{k}.json"
        fold_preds_path = CHECKPOINT_DIR / f"fold_{k}_preds.parquet"

        if fold_json_path.is_file() and fold_preds_path.is_file() and not force:
            fold_report = json.loads(fold_json_path.read_text(encoding="utf-8"))
            fold_preds = pq.read_table(fold_preds_path).to_pandas()
            fold_reports.append(fold_report)
            oof_parts.append(fold_preds)
            best_iterations.append(int(fold_report["lgbm_best_iteration"]))
            logger.info("Fold %d: loaded from checkpoint (%s)", k, fold_json_path.name)
            continue

        train_fold = pre_holdout.loc[pre_holdout["sale_date"] <= train_end]
        # Drop early warm-up rows where lag_7 is NaN only for training (evaluation uses full fold)
        train_fold_valid = train_fold.loc[train_fold["lag_7"].notna()]
        test_fold = pre_holdout.loc[
            (pre_holdout["sale_date"] >= test_start) & (pre_holdout["sale_date"] <= test_end)
        ].reset_index(drop=True)

        logger.info(
            "Fold %d: train<=%s (%d rows) | purge=%dd | test=[%s..%s] (%d rows)",
            k,
            train_end.strftime("%Y-%m-%d"),
            len(train_fold_valid),
            PURGE_GAP_DAYS,
            test_start.strftime("%Y-%m-%d"),
            test_end.strftime("%Y-%m-%d"),
            len(test_fold),
        )

        # Tier 1 Baselines
        sn_preds = np.maximum(test_fold["lag_7"].fillna(0.0).to_numpy(dtype=np.float32), np.float32(0.0))
        ma14_preds = np.maximum(
            test_fold["rolling_mean_14"].fillna(test_fold["lag_7"]).fillna(0.0).to_numpy(dtype=np.float32),
            np.float32(0.0),
        )

        # Tier 2 Statistical: Holt-Winters on top 10% low-CV series (MA-14 fallback elsewhere)
        hw_preds, hw_fitted = _predict_holt_winters_fold(train_fold, test_fold, ma14_preds)

        # Tier 3 Global ML: Tweedie LightGBM with clamping guardrails
        lgbm_preds, best_iter = _train_lgbm_fold(train_fold_valid, test_fold)
        best_iterations.append(best_iter)

        # Evaluate WAPE & MAE overall and by velocity tier (assigned strictly from train_fold)
        tiers_df = assign_velocity_tiers(train_fold)
        eval_df = test_fold[["sale_date", "store_id", "sku_id", "adjusted_demand", "rolling_max_30"]].merge(
            tiers_df, on=["store_id", "sku_id"], how="left"
        )
        eval_df["seasonal_naive_pred"] = sn_preds
        eval_df["moving_avg_14_pred"] = ma14_preds
        eval_df["holt_winters_pred"] = hw_preds
        eval_df["lgbm_pred"] = lgbm_preds

        fold_metrics = {
            "seasonal_naive": evaluate_by_velocity_tier(eval_df, "seasonal_naive_pred"),
            "moving_avg_14": evaluate_by_velocity_tier(eval_df, "moving_avg_14_pred"),
            "holt_winters": evaluate_by_velocity_tier(eval_df, "holt_winters_pred"),
            "lightgbm_tweedie": evaluate_by_velocity_tier(eval_df, "lgbm_pred"),
        }

        fold_report = {
            "fold": k,
            "train_end": train_end.strftime("%Y-%m-%d"),
            "purge_gap_days": PURGE_GAP_DAYS,
            "test_start": test_start.strftime("%Y-%m-%d"),
            "test_end": test_end.strftime("%Y-%m-%d"),
            "train_rows": int(len(train_fold_valid)),
            "test_rows": int(len(test_fold)),
            "holt_winters_fitted_series": int(hw_fitted),
            "lgbm_best_iteration": int(best_iter),
            "metrics": fold_metrics,
        }

        fold_json_path.write_text(json.dumps(fold_report, indent=2), encoding="utf-8")
        oof_slice = eval_df[
            ["sale_date", "store_id", "sku_id", "adjusted_demand", "rolling_max_30", "lgbm_pred"]
        ].copy()
        oof_slice.to_parquet(fold_preds_path, engine="pyarrow", compression="zstd", index=False)

        fold_reports.append(fold_report)
        oof_parts.append(oof_slice)

        logger.info(
            "Fold %d WAPE | SN=%.4f | MA14=%.4f | HW=%.4f (fitted=%d) | LGBM=%.4f (best_iter=%d, RSS=%.1f MB)",
            k,
            fold_metrics["seasonal_naive"]["Overall"]["wape"],
            fold_metrics["moving_avg_14"]["Overall"]["wape"],
            fold_metrics["holt_winters"]["Overall"]["wape"],
            hw_fitted,
            fold_metrics["lightgbm_tweedie"]["Overall"]["wape"],
            best_iter,
            get_rss_mb(),
        )

        del train_fold, train_fold_valid, test_fold, eval_df, tiers_df
        gc.collect()
        peak_ram = max(peak_ram, get_rss_mb())

    # Aggregate 3-fold mean benchmark metrics
    model_names = ("seasonal_naive", "moving_avg_14", "holt_winters", "lightgbm_tweedie")
    mean_summary: dict[str, dict[str, Any]] = {}
    for m_name in model_names:
        wapes = [fr["metrics"][m_name]["Overall"]["wape"] for fr in fold_reports]
        maes = [fr["metrics"][m_name]["Overall"]["mae"] for fr in fold_reports]
        tier_means: dict[str, dict[str, float]] = {}
        for tier in ("Fast", "Medium", "Slow"):
            t_wapes = [fr["metrics"][m_name][tier]["wape"] for fr in fold_reports if tier in fr["metrics"][m_name]]
            t_maes = [fr["metrics"][m_name][tier]["mae"] for fr in fold_reports if tier in fr["metrics"][m_name]]
            if t_wapes:
                tier_means[tier] = {
                    "mean_wape": round(float(np.mean(t_wapes)), 6),
                    "mean_mae": round(float(np.mean(t_maes)), 6),
                }
        mean_summary[m_name] = {
            "mean_wape": round(float(np.mean(wapes)), 6),
            "mean_mae": round(float(np.mean(maes)), 6),
            "by_velocity_tier": tier_means,
        }

    sn_wape = mean_summary["seasonal_naive"]["mean_wape"]
    ma14_wape = mean_summary["moving_avg_14"]["mean_wape"]
    lgbm_wape = mean_summary["lightgbm_tweedie"]["mean_wape"]
    wape_reduction_vs_sn_pct = round(100.0 * (sn_wape - lgbm_wape) / sn_wape, 2) if sn_wape > 0 else 0.0
    wape_reduction_vs_ma14_pct = round(100.0 * (ma14_wape - lgbm_wape) / ma14_wape, 2) if ma14_wape > 0 else 0.0

    # Compute OOF residual_std & historical_max_30 across all 2,659 pairs
    oof_all = pd.concat(oof_parts, ignore_index=True)
    residual_stats = _compute_oof_residual_stats(oof_all, pre_holdout)
    residual_stats.to_parquet(RESIDUAL_STATS_PATH, engine="pyarrow", compression="zstd", index=False)
    logger.info(
        "Saved %s for %d (store_id, sku_id) pairs (fallbacks: %s)",
        RESIDUAL_STATS_PATH.name,
        len(residual_stats),
        residual_stats["fallback_used"].value_counts().to_dict(),
    )
    del oof_all, oof_parts
    gc.collect()
    peak_ram = max(peak_ram, get_rss_mb())

    # Train final global Tweedie LightGBM strictly on sale_date < 2017-06-17
    final_rounds = int(np.median(best_iterations))
    final_train = pre_holdout.loc[pre_holdout["lag_7"].notna()]
    final_train_max = pd.Timestamp(final_train["sale_date"].max()).strftime("%Y-%m-%d")
    if final_train_max >= HOLDOUT_START_DATE:
        raise RuntimeError(f"Leakage guard tripped: final_train_max={final_train_max}")

    logger.info(
        "Training final global Tweedie LightGBM on %d rows (max_date=%s, num_boost_round=%d)...",
        len(final_train),
        final_train_max,
        final_rounds,
    )
    X_final = _prepare_feature_matrix(final_train)
    y_final = final_train["adjusted_demand"].to_numpy(dtype=np.float32)
    dfinal = lgb.Dataset(
        X_final,
        label=y_final,
        categorical_feature=CATEGORICAL_FEATURES,
        free_raw_data=True,
    )
    del X_final, y_final
    gc.collect()

    final_booster = lgb.train(
        LGBM_PARAMS,
        dfinal,
        num_boost_round=final_rounds,
    )
    final_booster.save_model(str(MODEL_ARTIFACT_PATH))
    logger.info("Saved final model artifact to %s", MODEL_ARTIFACT_PATH)
    del dfinal
    gc.collect()
    peak_ram = max(peak_ram, get_rss_mb())

    # Compute global SHAP importances on stratified <= 5,000 OOF validation rows (strictly < 2017-06-17)
    shap_pool = pre_holdout.loc[
        (pre_holdout["sale_date"] >= pd.Timestamp(str(CV_FOLDS[0]["test_start"])))
        & (pre_holdout["sale_date"] < holdout_ts)
    ]
    shap_summary = _compute_shap_summary(final_booster, shap_pool, max_rows=5000)
    SHAP_SUMMARY_PATH.write_text(json.dumps(shap_summary, indent=2), encoding="utf-8")
    logger.info(
        "Saved global SHAP importances (%d sample rows) to %s",
        shap_summary["sample_rows"],
        SHAP_SUMMARY_PATH.name,
    )

    del final_train, shap_pool, pre_holdout, final_booster
    gc.collect()
    peak_ram = max(peak_ram, get_rss_mb())

    benchmark: dict[str, Any] = {
        "status": "completed",
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "train_max_date": final_train_max,
        "holdout_start_date": HOLDOUT_START_DATE,
        "holdout_end_date": HOLDOUT_END_DATE,
        "holdout_unseen_rows": holdout_rows,
        "purge_gap_days": PURGE_GAP_DAYS,
        "model_features": MODEL_FEATURES,
        "categorical_features": CATEGORICAL_FEATURES,
        "final_num_boost_round": final_rounds,
        "residual_stats_pairs": int(len(residual_stats)),
        "wape_reduction_vs_seasonal_naive_pct": wape_reduction_vs_sn_pct,
        "wape_reduction_vs_moving_avg_14_pct": wape_reduction_vs_ma14_pct,
        "summary_by_model": mean_summary,
        "folds": fold_reports,
        "peak_ram_mb": round(peak_ram, 2),
    }
    BENCHMARK_PATH.write_text(json.dumps(benchmark, indent=2), encoding="utf-8")
    logger.info(
        "Phase 3 complete. LGBM mean WAPE=%.4f (-%.2f%% vs SN, -%.2f%% vs MA14) | Peak RAM=%.2f MB",
        lgbm_wape,
        wape_reduction_vs_sn_pct,
        wape_reduction_vs_ma14_pct,
        peak_ram,
    )
    return benchmark


if __name__ == "__main__":
    run_modeling_pipeline()
