"""Strict Pydantic v2 request/response schemas and uniform error envelopes for Phase 5 API."""

from __future__ import annotations

from typing import Any, Optional

from pydantic import BaseModel, ConfigDict, Field


class ErrorDetail(BaseModel):
    """Uniform error payload returned across all HTTP error responses."""

    code: str
    message: str
    details: Optional[list[dict[str, Any]]] = None


class ErrorResponse(BaseModel):
    """Top-level error envelope."""

    error: ErrorDetail


class HealthResponse(BaseModel):
    """Response for GET /health."""

    status: str
    database_connected: bool
    model_loaded: bool
    artifacts_loaded: bool
    cached_pairs: int


class StoreInfo(BaseModel):
    """Store dimension record."""

    store_id: int
    city: str
    state: str
    store_type: str
    cluster: int


class PairMetadata(BaseModel):
    """Active (store_id, sku_id) pair metadata and default inventory policy."""

    store_id: int
    sku_id: int
    family: str
    perishable: bool
    unit_cost: float
    selling_price: float
    holding_cost_rate: float
    current_stock: float
    supplier_lead_time_days: int
    ordering_cost: float


class MetadataResponse(BaseModel):
    """Response for GET /metadata."""

    store_count: int
    pair_count: int
    stores: list[StoreInfo]
    families: list[str]
    pairs: list[PairMetadata]


class ForecastRequest(BaseModel):
    """Strict input validation for POST /forecast."""

    model_config = ConfigDict(extra="forbid")

    store_id: int = Field(gt=0, description="Positive store identifier")
    sku_id: int = Field(gt=0, description="Positive SKU identifier")
    horizon_days: int = Field(default=7, ge=1, le=30, description="Forecast horizon in days (1-30)")


class HistoricalPoint(BaseModel):
    """Single historical daily observation."""

    date: str
    units_sold: float
    adjusted_demand: float
    on_promotion: bool


class ForecastPoint(BaseModel):
    """Single predicted future demand point."""

    date: str
    predicted_demand: float


class ForecastResponse(BaseModel):
    """Response for POST /forecast."""

    store_id: int
    sku_id: int
    family: str
    perishable: bool
    horizon_days: int
    residual_std: float
    historical_max_30: float
    historical_30d: list[HistoricalPoint]
    forecast: list[ForecastPoint]


class OptimizeReorderRequest(BaseModel):
    """Strict input validation for POST /optimize-reorder."""

    model_config = ConfigDict(extra="forbid")

    store_id: int = Field(gt=0, description="Positive store identifier")
    sku_id: int = Field(gt=0, description="Positive SKU identifier")
    horizon_days: int = Field(default=7, ge=1, le=30, description="Forecast horizon in days (1-30)")
    service_level: float = Field(
        default=0.95,
        ge=0.50,
        le=0.999,
        description="Target cycle service level in [0.50, 0.999]",
    )
    lead_time_override: Optional[int] = Field(
        default=None,
        ge=1,
        le=60,
        description="Optional supplier lead time override in days (1-60)",
    )
    current_stock: Optional[float] = Field(
        default=None,
        ge=0.0,
        description="Optional current on-hand stock override (>= 0)",
    )


class CostCurvePoint(BaseModel):
    """Single service-level trade-off point for Holding vs. Stockout Penalty Cost."""

    service_level: float
    z_score: float
    safety_stock: float
    reorder_point: float
    annual_holding_cost: float
    annual_ordering_cost: float
    expected_stockout_penalty_cost: float
    total_annual_cost: float


class OptimizeReorderResponse(BaseModel):
    """Response for POST /optimize-reorder."""

    store_id: int
    sku_id: int
    family: str
    perishable: bool
    unit_cost: float
    selling_price: float
    holding_cost_rate: float
    ordering_cost: float
    service_level: float
    z_score: float
    lead_time_days: int
    current_stock: float
    forecast_daily_mean: float
    lead_time_demand: float
    safety_stock: float
    reorder_point: float
    eoq: float
    perishability_capped: bool
    order_triggered: bool
    advisory_order_qty: float
    annual_holding_cost: float
    annual_ordering_cost: float
    expected_stockout_penalty_cost: float
    total_annual_cost: float
    residual_std: float
    historical_max_30: float
    historical_30d: list[HistoricalPoint]
    forecast: list[ForecastPoint]
    cost_tradeoff_curve: list[CostCurvePoint]


class BacktestSummaryResponse(BaseModel):
    """Response for GET /backtest-summary."""

    backtest_summary: dict[str, Any]
    model_benchmark: dict[str, Any]
    shap_summary: dict[str, Any]
