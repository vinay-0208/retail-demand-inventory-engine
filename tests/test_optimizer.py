"""Phase 4 Exit Gate tests: OR formula accuracy, perishability caps, circuit breakers & 60-day replay."""

from __future__ import annotations

import json
import math

import numpy as np
import pyarrow.parquet as pq
import pytest
from scipy.stats import norm

from src.backtest import BACKTEST_SUMMARY_PATH, SIMULATION_RESULTS_PATH
from src.ingestion import MANIFEST_PATH
from src.optimizer import (
    MAX_SERVICE_LEVEL,
    MIN_SERVICE_LEVEL,
    clamp_service_level,
    compute_eoq,
    compute_reorder_point,
    compute_safety_stock,
    compute_z_score,
    generate_cost_tradeoff_curve,
    optimize_reorder,
)


def test_service_level_circuit_breakers():
    """Verify service_level is strictly clamped to [0.50, 0.999] with finite Z scores."""
    assert clamp_service_level(0.0) == MIN_SERVICE_LEVEL
    assert clamp_service_level(-5.0) == MIN_SERVICE_LEVEL
    assert clamp_service_level(0.49) == MIN_SERVICE_LEVEL
    assert clamp_service_level(1.0) == MAX_SERVICE_LEVEL
    assert clamp_service_level(1.5) == MAX_SERVICE_LEVEL
    assert clamp_service_level(float("inf")) == MAX_SERVICE_LEVEL
    assert clamp_service_level(float("-inf")) == MIN_SERVICE_LEVEL
    assert MIN_SERVICE_LEVEL <= clamp_service_level(float("nan")) <= MAX_SERVICE_LEVEL

    for extreme in (-1.0, 0.0, 0.50, 0.95, 0.999, 1.0, 10.0, float("inf"), float("nan")):
        z = compute_z_score(extreme)
        assert math.isfinite(z)
        assert 0.0 <= z <= float(norm.ppf(MAX_SERVICE_LEVEL)) + 1e-9


def test_safety_stock_and_rop_exact_math():
    """Verify exact SS = Z(alpha) * sigma * sqrt(L) and ROP = sum(clamped_forecast[1..L]) + SS."""
    sigma = 4.5
    lead_time = 9
    alpha = 0.95
    expected_ss = float(norm.ppf(alpha)) * sigma * math.sqrt(lead_time)
    ss = compute_safety_stock(alpha, sigma, lead_time)
    assert ss == pytest.approx(expected_ss, rel=1e-6)

    # Forecast with negative and extreme spike values to test clamping against 3 * rolling_max_30
    forecast = [-2.0, 10.0, 12.0, 500.0, 8.0, 9.0, 11.0, 10.0, 10.0]
    rolling_max_30 = 20.0  # cap = 60.0 -> clamped sum = 0 + 10 + 12 + 60 + 8 + 9 + 11 + 10 + 10 = 130.0
    rop = compute_reorder_point(forecast, ss, lead_time_days=lead_time, rolling_max_30=rolling_max_30)
    assert rop == pytest.approx(130.0 + expected_ss, rel=1e-6)


def test_eoq_formula_and_perishability_spoilage_cap():
    """Verify exact Wilson EOQ, perishability 5-day cap, and MOQ >= 1."""
    daily_demand = 10.0
    ordering_cost = 40.0
    unit_cost = 5.0
    holding_rate = 0.20

    # Non-perishable: sqrt((2 * 3650 * 40) / (5 * 0.20)) = sqrt(292000) ~= 540.3702
    eoq_np, capped_np = compute_eoq(
        daily_demand=daily_demand,
        ordering_cost=ordering_cost,
        unit_cost=unit_cost,
        holding_cost_rate=holding_rate,
        perishable=False,
    )
    assert not capped_np
    assert eoq_np == pytest.approx(math.sqrt(2.0 * 3650.0 * 40.0 / 1.0), rel=1e-6)

    # Perishable: raw EOQ (~408.48 at h=0.35) exceeds shelf-life cap 10 * 5 = 50.0
    eoq_p, capped_p = compute_eoq(
        daily_demand=daily_demand,
        ordering_cost=ordering_cost,
        unit_cost=unit_cost,
        holding_cost_rate=0.35,
        perishable=True,
        shelf_life_days=5,
    )
    assert capped_p is True
    assert eoq_p == pytest.approx(50.0, rel=1e-6)

    # Very low positive demand must still obey MOQ >= 1.0
    eoq_tiny, _ = compute_eoq(
        daily_demand=0.05,
        ordering_cost=20.0,
        unit_cost=10.0,
        holding_cost_rate=0.35,
        perishable=True,
        shelf_life_days=5,
    )
    assert eoq_tiny >= 1.0

    # Zero demand yields 0 order quantity
    eoq_zero, capped_zero = compute_eoq(0.0, 20.0, 10.0, 0.20, perishable=False)
    assert eoq_zero == 0.0 and capped_zero is False


def test_advisory_order_trigger_and_cost_tradeoff_curve():
    """Verify order_triggered logic and monotonic holding vs. stockout penalty cost trade-off."""
    fcst = [12.0] * 7
    rec_low = optimize_reorder(
        forecast_demand=fcst,
        residual_std=3.0,
        current_stock=20.0,
        lead_time_days=5,
        ordering_cost=30.0,
        unit_cost=10.0,
        holding_cost_rate=0.20,
        selling_price=13.50,
        perishable=False,
        service_level=0.95,
    )
    assert rec_low["order_triggered"] is True
    assert rec_low["advisory_order_qty"] == pytest.approx(rec_low["eoq"])

    rec_high = optimize_reorder(
        forecast_demand=fcst,
        residual_std=3.0,
        current_stock=rec_low["reorder_point"] + 50.0,
        lead_time_days=5,
        ordering_cost=30.0,
        unit_cost=10.0,
        holding_cost_rate=0.20,
        selling_price=13.50,
        perishable=False,
        service_level=0.95,
    )
    assert rec_high["order_triggered"] is False
    assert rec_high["advisory_order_qty"] == 0.0

    curve = generate_cost_tradeoff_curve(
        forecast_demand=fcst,
        residual_std=3.0,
        current_stock=20.0,
        lead_time_days=5,
        ordering_cost=30.0,
        unit_cost=10.0,
        holding_cost_rate=0.20,
        selling_price=13.50,
        perishable=False,
    )
    assert len(curve) == 8
    holding_costs = [pt["annual_holding_cost"] for pt in curve]
    stockout_costs = [pt["expected_stockout_penalty_cost"] for pt in curve]
    # Holding cost rises monotonically while stockout penalty cost falls monotonically
    assert all(holding_costs[i] < holding_costs[i + 1] for i in range(len(holding_costs) - 1))
    assert all(stockout_costs[i] > stockout_costs[i + 1] for i in range(len(stockout_costs) - 1))


def test_60_day_backtest_artifacts_completeness_and_financial_gains():
    """Verify 60-day replay covers all 2,659 pairs, fill rate >= 94%, RAM < 4 GB, and positive ROI."""
    ing_manifest = json.loads(MANIFEST_PATH.read_text(encoding="utf-8"))
    expected_pairs = ing_manifest["table_row_counts"]["inventory_policies"]

    assert SIMULATION_RESULTS_PATH.is_file() and SIMULATION_RESULTS_PATH.stat().st_size > 0
    assert BACKTEST_SUMMARY_PATH.is_file() and BACKTEST_SUMMARY_PATH.stat().st_size > 0

    sim_df = pq.read_table(SIMULATION_RESULTS_PATH).to_pandas()
    assert len(sim_df) == expected_pairs
    assert sim_df[["store_id", "sku_id"]].drop_duplicates().shape[0] == expected_pairs
    assert np.isfinite(sim_df["ml_total_cost"].to_numpy()).all()
    assert np.isfinite(sim_df["static_total_cost"].to_numpy()).all()

    summary = json.loads(BACKTEST_SUMMARY_PATH.read_text(encoding="utf-8"))
    assert summary["status"] == "completed"
    assert summary["simulation_days"] == 60
    assert summary["simulated_pairs"] == expected_pairs
    assert summary["peak_ram_mb"] < 4096.0
    assert summary["ml_or_policy"]["achieved_fill_rate_pct"] >= 94.0

    impact = summary["financial_impact"]
    assert impact["net_working_capital_saved_usd"] > 0.0
    assert impact["total_cost_saved_usd"] > 0.0
    assert (
        impact["working_capital_freed_usd"] > 0.0 or impact["stockout_days_prevented"] > 0
    )
