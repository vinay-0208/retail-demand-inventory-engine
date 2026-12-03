"""Forecasting accuracy metrics (WAPE, MAE) with velocity-tier segmentation."""

from __future__ import annotations

import numpy as np
import pandas as pd


def compute_wape(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """Compute Weighted Absolute Percentage Error: sum(|y - y_hat|) / sum(|y|)."""
    yt = np.asarray(y_true, dtype=np.float64)
    yp = np.asarray(y_pred, dtype=np.float64)
    denom = float(np.sum(np.abs(yt)))
    if denom <= 0.0:
        return 0.0
    return float(np.sum(np.abs(yt - yp)) / denom)


def compute_mae(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """Compute Mean Absolute Error: mean(|y - y_hat|)."""
    yt = np.asarray(y_true, dtype=np.float64)
    yp = np.asarray(y_pred, dtype=np.float64)
    if yt.size == 0:
        return 0.0
    return float(np.mean(np.abs(yt - yp)))


def assign_velocity_tiers(train_df: pd.DataFrame) -> pd.DataFrame:
    """Segment (store_id, sku_id) pairs into Fast, Medium, Slow tiers using training data only."""
    pair_mean = (
        train_df.groupby(["store_id", "sku_id"], sort=False)["adjusted_demand"]
        .mean()
        .reset_index(name="train_mean_demand")
    )
    q33 = float(pair_mean["train_mean_demand"].quantile(1.0 / 3.0))
    q67 = float(pair_mean["train_mean_demand"].quantile(2.0 / 3.0))

    conditions = [
        pair_mean["train_mean_demand"] >= q67,
        pair_mean["train_mean_demand"] >= q33,
    ]
    pair_mean["velocity_tier"] = np.select(conditions, ["Fast", "Medium"], default="Slow")
    return pair_mean[["store_id", "sku_id", "velocity_tier"]]


def evaluate_by_velocity_tier(
    eval_df: pd.DataFrame,
    pred_col: str,
    target_col: str = "adjusted_demand",
) -> dict[str, dict[str, float]]:
    """Return WAPE and MAE overall and segmented by Fast / Medium / Slow velocity tiers."""
    results: dict[str, dict[str, float]] = {
        "Overall": {
            "wape": round(compute_wape(eval_df[target_col].to_numpy(), eval_df[pred_col].to_numpy()), 6),
            "mae": round(compute_mae(eval_df[target_col].to_numpy(), eval_df[pred_col].to_numpy()), 6),
            "rows": int(len(eval_df)),
        }
    }
    if "velocity_tier" in eval_df.columns:
        for tier in ("Fast", "Medium", "Slow"):
            sub = eval_df.loc[eval_df["velocity_tier"] == tier]
            if not sub.empty:
                results[tier] = {
                    "wape": round(compute_wape(sub[target_col].to_numpy(), sub[pred_col].to_numpy()), 6),
                    "mae": round(compute_mae(sub[target_col].to_numpy(), sub[pred_col].to_numpy()), 6),
                    "rows": int(len(sub)),
                }
    return results
