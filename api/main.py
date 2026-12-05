"""Phase 5: Hardened FastAPI Application with CORS, slowapi rate limiting, and sanitized errors."""

from __future__ import annotations

import logging
import os
from contextlib import asynccontextmanager
from typing import AsyncIterator

from dotenv import load_dotenv
from fastapi import FastAPI, HTTPException, Request
from fastapi.exceptions import RequestValidationError
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from slowapi import Limiter
from slowapi.errors import RateLimitExceeded
from slowapi.util import get_remote_address

from api.dependencies import PROJECT_ROOT, service
from api.schemas import (
    BacktestSummaryResponse,
    ForecastRequest,
    ForecastResponse,
    HealthResponse,
    MetadataResponse,
    OptimizeReorderRequest,
    OptimizeReorderResponse,
)

load_dotenv(PROJECT_ROOT / ".env")

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(message)s",
)
logger = logging.getLogger(__name__)

DEFAULT_CORS_ORIGINS = ["http://localhost:5173", "http://127.0.0.1:5173"]


def _parse_cors_origins() -> list[str]:
    raw = os.getenv("CORS_ORIGINS", "")
    parsed = [origin.strip() for origin in raw.split(",") if origin.strip()]
    if not parsed:
        return list(DEFAULT_CORS_ORIGINS)
    for default_origin in DEFAULT_CORS_ORIGINS:
        if default_origin not in parsed:
            parsed.append(default_origin)
    return parsed


RATE_LIMIT_STR = os.getenv("API_RATE_LIMIT", "60/minute")
limiter = Limiter(key_func=get_remote_address)


@asynccontextmanager
async def lifespan(app: FastAPI) -> AsyncIterator[None]:
    """Load ML artifacts, residual stats, and DB pool once at startup."""
    service.startup()
    try:
        yield
    finally:
        service.shutdown()


app = FastAPI(
    title="Retail Demand Forecasting & Inventory Optimisation API",
    version="1.0.0",
    lifespan=lifespan,
)
app.state.limiter = limiter

app.add_middleware(
    CORSMiddleware,
    allow_origins=_parse_cors_origins(),
    allow_credentials=False,
    allow_methods=["GET", "POST", "OPTIONS"],
    allow_headers=["Content-Type", "Authorization"],
)


@app.exception_handler(RateLimitExceeded)
async def rate_limit_handler(request: Request, exc: RateLimitExceeded) -> JSONResponse:
    """Return uniform HTTP 429 envelope when slowapi rate limit is exceeded."""
    return JSONResponse(
        status_code=429,
        content={
            "error": {
                "code": "RATE_LIMIT_EXCEEDED",
                "message": "Too many requests. Please slow down and try again shortly.",
            }
        },
    )


@app.exception_handler(RequestValidationError)
async def validation_exception_handler(
    request: Request, exc: RequestValidationError
) -> JSONResponse:
    """Return uniform HTTP 422 envelope for Pydantic validation failures."""
    sanitized_details = [
        {
            "loc": list(err.get("loc", [])),
            "msg": str(err.get("msg", "Invalid value")),
            "type": str(err.get("type", "value_error")),
        }
        for err in exc.errors()
    ]
    return JSONResponse(
        status_code=422,
        content={
            "error": {
                "code": "VALIDATION_ERROR",
                "message": "Request validation failed.",
                "details": sanitized_details,
            }
        },
    )


@app.exception_handler(HTTPException)
async def http_exception_handler(request: Request, exc: HTTPException) -> JSONResponse:
    """Return uniform error envelope for expected HTTP errors (400, 404, etc.)."""
    return JSONResponse(
        status_code=exc.status_code,
        content={
            "error": {
                "code": f"HTTP_{exc.status_code}",
                "message": str(exc.detail),
            }
        },
    )


@app.exception_handler(Exception)
async def unhandled_exception_handler(request: Request, exc: Exception) -> JSONResponse:
    """Strip raw stack traces and SQL internals from HTTP 500 responses."""
    logger.exception("Unhandled error on %s %s", request.method, request.url.path)
    return JSONResponse(
        status_code=500,
        content={
            "error": {
                "code": "INTERNAL_SERVER_ERROR",
                "message": "An unexpected internal error occurred.",
            }
        },
    )


@app.get("/health", response_model=HealthResponse)
def get_health() -> HealthResponse | JSONResponse:
    """Return database connectivity and cached artifact readiness (HTTP 503 when degraded)."""
    health = service.check_health()
    if health["status"] != "ok":
        return JSONResponse(status_code=503, content=health)
    return HealthResponse(**health)


@app.get("/metadata", response_model=MetadataResponse)
def get_metadata() -> MetadataResponse:
    """Return active stores, product families, and default inventory policy parameters."""
    return MetadataResponse(**service.get_metadata())


@app.get("/backtest-summary", response_model=BacktestSummaryResponse)
def get_backtest_summary() -> BacktestSummaryResponse:
    """Return verified 60-day backtest KPIs, CV model benchmarks, and SHAP feature importances."""
    return BacktestSummaryResponse(**service.get_backtest_summary())


@app.post("/forecast", response_model=ForecastResponse)
@limiter.limit(RATE_LIMIT_STR)
def post_forecast(request: Request, payload: ForecastRequest) -> ForecastResponse:
    """Return trailing 30-day demand history and clamped multi-day LightGBM forecast."""
    result = service.generate_forecast(
        store_id=payload.store_id,
        sku_id=payload.sku_id,
        horizon_days=payload.horizon_days,
    )
    result.pop("_pair_policy", None)
    return ForecastResponse(**result)


@app.post("/optimize-reorder", response_model=OptimizeReorderResponse)
@limiter.limit(RATE_LIMIT_STR)
def post_optimize_reorder(
    request: Request, payload: OptimizeReorderRequest
) -> OptimizeReorderResponse:
    """Return clamped forecast, Safety Stock, ROP, EOQ, order trigger, and 8-point cost curve."""
    result = service.optimize_pair_reorder(
        store_id=payload.store_id,
        sku_id=payload.sku_id,
        horizon_days=payload.horizon_days,
        service_level=payload.service_level,
        lead_time_override=payload.lead_time_override,
        current_stock_override=payload.current_stock,
    )
    return OptimizeReorderResponse(**result)
