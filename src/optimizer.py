"""Phase 4: Operations Research Replenishment Engine & Policy Guardrails.

Implements:
- Clamped Safety Stock: SS = Z(alpha) * residual_std * sqrt(lead_time_days)
  with strict service_level circuit breaker in [0.50, 0.999].
- Reorder Point: ROP = sum(clamped_forecast[1..L]) + SS.
- Economic Order Quantity with Perishability Spoilage Cap:
  EOQ = min(sqrt(2 * D_annual * ordering_cost / H_unit), D_daily * shelf_life_days)
  with minimum order quantity >= 1.0 when demand > 0.
- Advisory order_triggered flag (never auto-submits POs).
- Annual Holding Cost vs. Expected Stockout Penalty Cost trade-off curve across [0.85..0.995].
"""

from __future__ import annotations

import math
from typing import Any, Sequence

import numpy as np
from scipy.stats import norm

MIN_SERVICE_LEVEL = 0.50
MAX_SERVICE_LEVEL = 0.999
DEFAULT_PERISHABLE_SHELF_LIFE_DAYS = 5
STOCKOUT_GOODWILL_MULTIPLIER = 2.0  # Lost gross margin + service-failure goodwill penalty in policy curve
COST_CURVE_SERVICE_LEVELS: tuple[float, ...] = (
    0.85,
    0.88,
    0.90,
    0.92,
    0.95,
    0.97,
    0.985,
    0.995,
)


def clamp_service_level(service_level: float) -> float:
    """Strictly clamp target service level into [0.50, 0.999] so norm.ppf never returns NaN/Inf."""
    val = float(service_level)
    if math.isnan(val):
        return 0.95
    if val < MIN_SERVICE_LEVEL:
        return MIN_SERVICE_LEVEL
    if val > MAX_SERVICE_LEVEL:
        return MAX_SERVICE_LEVEL
    return val


def compute_z_score(service_level: float) -> float:
    """Return finite standard normal quantile Z = Phi^-1(clamped_service_level)."""
    alpha = clamp_service_level(service_level)
    return float(norm.ppf(alpha))


def compute_safety_stock(
    service_level: float,
    residual_std: float,
    lead_time_days: int,
) -> float:
    """Compute Safety Stock: SS = Z(alpha) * sigma_demand * sqrt(L)."""
    lead_time = max(1, int(lead_time_days))
    sigma = max(0.0, float(residual_std))
    if not math.isfinite(sigma):
        sigma = 0.0
    z = compute_z_score(service_level)
    return float(z * sigma * math.sqrt(lead_time))


def clamp_forecast_array(
    forecast_demand: Sequence[float] | np.ndarray,
    rolling_max_30: float | None = None,
) -> np.ndarray:
    """Clamp daily forecast array to 0 <= y_hat <= 3 * rolling_max_30."""
    arr = np.asarray(forecast_demand, dtype=np.float64)
    arr = np.nan_to_num(arr, nan=0.0, posinf=0.0, neginf=0.0)
    arr = np.maximum(arr, 0.0)
    if rolling_max_30 is not None and math.isfinite(rolling_max_30) and rolling_max_30 > 0.0:
        arr = np.minimum(arr, 3.0 * float(rolling_max_30))
    return arr


def compute_lead_time_demand(
    forecast_demand: Sequence[float] | np.ndarray,
    lead_time_days: int,
    rolling_max_30: float | None = None,
) -> tuple[float, float]:
    """Return (sum_demand_over_L, mean_daily_demand) using clamped forecast values."""
    lead_time = max(1, int(lead_time_days))
    clamped = clamp_forecast_array(forecast_demand, rolling_max_30=rolling_max_30)
    if clamped.size == 0:
        return 0.0, 0.0
    daily_mean = float(np.mean(clamped))
    if clamped.size >= lead_time:
        lt_demand = float(np.sum(clamped[:lead_time]))
    else:
        remaining = lead_time - clamped.size
        lt_demand = float(np.sum(clamped) + remaining * daily_mean)
    return lt_demand, daily_mean


def compute_reorder_point(
    forecast_demand: Sequence[float] | np.ndarray,
    safety_stock: float,
    lead_time_days: int,
    rolling_max_30: float | None = None,
) -> float:
    """Compute Reorder Point: ROP = sum(forecast_demand[1..L]) + SS."""
    lt_demand, _ = compute_lead_time_demand(
        forecast_demand=forecast_demand,
        lead_time_days=lead_time_days,
        rolling_max_30=rolling_max_30,
    )
    return float(max(0.0, lt_demand + max(0.0, float(safety_stock))))


def compute_eoq(
    daily_demand: float,
    ordering_cost: float,
    unit_cost: float,
    holding_cost_rate: float,
    perishable: bool = False,
    shelf_life_days: int = DEFAULT_PERISHABLE_SHELF_LIFE_DAYS,
) -> tuple[float, bool]:
    """Compute EOQ with perishability spoilage cap and MOQ >= 1 when demand > 0.

    Returns (order_quantity, perishability_capped).
    """
    d_daily = max(0.0, float(daily_demand))
    if d_daily <= 0.0:
        return 0.0, False

    s_cost = float(ordering_cost)
    u_cost = float(unit_cost)
    h_rate = float(holding_cost_rate)
    if s_cost <= 0.0 or u_cost <= 0.0 or h_rate <= 0.0:
        raise ValueError("ordering_cost, unit_cost, and holding_cost_rate must be strictly positive.")

    d_annual = 365.0 * d_daily
    h_unit = u_cost * h_rate
    raw_eoq = math.sqrt((2.0 * d_annual * s_cost) / h_unit)

    perishability_capped = False
    eoq = raw_eoq
    if perishable:
        shelf_life = max(1, int(shelf_life_days))
        spoilage_cap = d_daily * float(shelf_life)
        if raw_eoq > spoilage_cap:
            eoq = spoilage_cap
            perishability_capped = True

    eoq = max(1.0, eoq)
    return float(eoq), perishability_capped


def _standard_normal_loss(z: float) -> float:
    """Standard normal unit loss function L(z) = phi(z) - z * (1 - Phi(z))."""
    return float(max(0.0, norm.pdf(z) - z * (1.0 - norm.cdf(z))))


def optimize_reorder(
    forecast_demand: Sequence[float] | np.ndarray,
    residual_std: float,
    current_stock: float,
    lead_time_days: int,
    ordering_cost: float,
    unit_cost: float,
    holding_cost_rate: float,
    selling_price: float | None = None,
    perishable: bool = False,
    service_level: float = 0.95,
    rolling_max_30: float | None = None,
    shelf_life_days: int = DEFAULT_PERISHABLE_SHELF_LIFE_DAYS,
) -> dict[str, Any]:
    """Compute full advisory replenishment recommendation and annual cost breakdown."""
    alpha = clamp_service_level(service_level)
    z = float(norm.ppf(alpha))
    lead_time = max(1, int(lead_time_days))
    sigma = max(0.0, float(residual_std))
    stock = max(0.0, float(current_stock))

    lt_demand, daily_mean = compute_lead_time_demand(
        forecast_demand=forecast_demand,
        lead_time_days=lead_time,
        rolling_max_30=rolling_max_30,
    )
    safety_stock = compute_safety_stock(alpha, sigma, lead_time)
    rop = float(lt_demand + safety_stock)
    eoq, perishability_capped = compute_eoq(
        daily_demand=daily_mean,
        ordering_cost=ordering_cost,
        unit_cost=unit_cost,
        holding_cost_rate=holding_cost_rate,
        perishable=perishable,
        shelf_life_days=shelf_life_days,
    )

    order_triggered = bool(stock <= rop)
    h_unit = float(unit_cost) * float(holding_cost_rate)
    d_annual = 365.0 * daily_mean
    unit_margin = (
        max(float(selling_price) - float(unit_cost), 0.25 * float(unit_cost))
        if selling_price is not None
        else 0.35 * float(unit_cost)
    )

    annual_holding_cost = ((eoq / 2.0) + safety_stock) * h_unit
    annual_ordering_cost = (d_annual / eoq) * float(ordering_cost) if eoq > 0.0 else 0.0

    cycles_per_year = (d_annual / eoq) if eoq > 0.0 else (365.0 / float(lead_time))
    sigma_lt = sigma * math.sqrt(lead_time)
    expected_units_short_per_cycle = sigma_lt * _standard_normal_loss(z)
    # Stockout penalty reflects lost gross margin plus service-failure goodwill cost
    stockout_penalty_per_unit = STOCKOUT_GOODWILL_MULTIPLIER * unit_margin
    expected_annual_stockout_cost = (
        cycles_per_year * expected_units_short_per_cycle * stockout_penalty_per_unit
    )

    return {
        "service_level": round(alpha, 4),
        "z_score": round(z, 6),
        "lead_time_days": lead_time,
        "forecast_daily_mean": round(daily_mean, 4),
        "lead_time_demand": round(lt_demand, 4),
        "safety_stock": round(safety_stock, 4),
        "reorder_point": round(rop, 4),
        "eoq": round(eoq, 4),
        "perishability_capped": perishability_capped,
        "current_stock": round(stock, 4),
        "order_triggered": order_triggered,
        "advisory_order_qty": round(eoq if order_triggered else 0.0, 4),
        "annual_holding_cost": round(annual_holding_cost, 2),
        "annual_ordering_cost": round(annual_ordering_cost, 2),
        "expected_stockout_penalty_cost": round(expected_annual_stockout_cost, 2),
        "total_annual_cost": round(
            annual_holding_cost + annual_ordering_cost + expected_annual_stockout_cost, 2
        ),
    }


def generate_cost_tradeoff_curve(
    forecast_demand: Sequence[float] | np.ndarray,
    residual_std: float,
    current_stock: float,
    lead_time_days: int,
    ordering_cost: float,
    unit_cost: float,
    holding_cost_rate: float,
    selling_price: float | None = None,
    perishable: bool = False,
    rolling_max_30: float | None = None,
    service_levels: Sequence[float] = COST_CURVE_SERVICE_LEVELS,
) -> list[dict[str, float]]:
    """Generate annual Holding Cost vs. Stockout Penalty Cost trade-off points across service levels."""
    points: list[dict[str, float]] = []
    for sl in service_levels:
        rec = optimize_reorder(
            forecast_demand=forecast_demand,
            residual_std=residual_std,
            current_stock=current_stock,
            lead_time_days=lead_time_days,
            ordering_cost=ordering_cost,
            unit_cost=unit_cost,
            holding_cost_rate=holding_cost_rate,
            selling_price=selling_price,
            perishable=perishable,
            service_level=float(sl),
            rolling_max_30=rolling_max_30,
        )
        points.append(
            {
                "service_level": rec["service_level"],
                "z_score": rec["z_score"],
                "safety_stock": rec["safety_stock"],
                "reorder_point": rec["reorder_point"],
                "annual_holding_cost": rec["annual_holding_cost"],
                "annual_ordering_cost": rec["annual_ordering_cost"],
                "expected_stockout_penalty_cost": rec["expected_stockout_penalty_cost"],
                "total_annual_cost": rec["total_annual_cost"],
            }
        )
    return points
