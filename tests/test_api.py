"""Phase 5 Exit Gate tests: FastAPI schemas, live DB inference, latency, CORS, 422/500 hardening."""

from __future__ import annotations

import time
from typing import Any

import numpy as np
import pytest
from fastapi.testclient import TestClient

from api.dependencies import service
from api.main import app


@pytest.fixture(scope="module")
def client():
    """Run FastAPI lifespan once against live PostgreSQL and cached Phase 3/4 artifacts."""
    with TestClient(app, raise_server_exceptions=False) as tc:
        yield tc


@pytest.fixture(scope="module")
def sample_pairs(client: TestClient) -> dict[str, dict[str, Any]]:
    """Fetch one perishable and one non-perishable real (store_id, sku_id) pair from GET /metadata."""
    resp = client.get("/metadata")
    assert resp.status_code == 200
    pairs = resp.json()["pairs"]
    perishable = next(p for p in pairs if p["perishable"] is True)
    non_perishable = next(p for p in pairs if p["perishable"] is False)
    return {"perishable": perishable, "non_perishable": non_perishable}


def test_health_endpoint(client: TestClient):
    """Verify GET /health returns HTTP 200 with connected DB and loaded model/artifacts."""
    resp = client.get("/health")
    assert resp.status_code == 200
    body = resp.json()
    assert body["status"] == "ok"
    assert body["database_connected"] is True
    assert body["model_loaded"] is True
    assert body["artifacts_loaded"] is True
    assert body["cached_pairs"] > 0


def test_health_returns_503_when_degraded(client: TestClient, monkeypatch: pytest.MonkeyPatch):
    """Verify GET /health returns HTTP 503 when database or artifacts are degraded."""
    monkeypatch.setattr(
        service,
        "check_health",
        lambda: {
            "status": "degraded",
            "database_connected": False,
            "model_loaded": True,
            "artifacts_loaded": True,
            "cached_pairs": 0,
        },
    )
    resp = client.get("/health")
    assert resp.status_code == 503
    assert resp.json()["status"] == "degraded"


def test_metadata_endpoint(client: TestClient):
    """Verify GET /metadata returns 15 active stores and 2,659 real SKU-store policies."""
    resp = client.get("/metadata")
    assert resp.status_code == 200
    body = resp.json()
    assert body["store_count"] == 15
    assert body["pair_count"] == 2659
    assert len(body["stores"]) == 15
    assert len(body["pairs"]) == 2659
    assert len(body["families"]) > 0


def test_backtest_summary_endpoint(client: TestClient):
    """Verify GET /backtest-summary serves real 60-day KPIs, CV benchmarks, and SHAP scores."""
    resp = client.get("/backtest-summary")
    assert resp.status_code == 200
    body = resp.json()
    assert body["backtest_summary"]["status"] == "completed"
    assert body["backtest_summary"]["simulated_pairs"] == 2659
    assert body["model_benchmark"]["wape_reduction_vs_seasonal_naive_pct"] >= 12.0
    assert len(body["shap_summary"]["features"]) == 20


def test_forecast_endpoint_valid_pair(client: TestClient, sample_pairs: dict[str, dict[str, Any]]):
    """Verify POST /forecast returns 30-day history and clamped multi-day LightGBM forecast."""
    pair = sample_pairs["non_perishable"]
    resp = client.post(
        "/forecast",
        json={"store_id": pair["store_id"], "sku_id": pair["sku_id"], "horizon_days": 14},
    )
    assert resp.status_code == 200
    body = resp.json()
    assert body["store_id"] == pair["store_id"]
    assert body["sku_id"] == pair["sku_id"]
    assert body["horizon_days"] == 14
    assert body["residual_std"] > 0.0
    assert len(body["historical_30d"]) == 30
    assert len(body["forecast"]) == 14
    assert all(pt["predicted_demand"] >= 0.0 for pt in body["forecast"])


def test_optimize_reorder_endpoint_and_cost_curve(
    client: TestClient, sample_pairs: dict[str, dict[str, Any]]
):
    """Verify POST /optimize-reorder computes SS/ROP/EOQ, order trigger, and 8-point cost curve."""
    pair = sample_pairs["perishable"]
    resp = client.post(
        "/optimize-reorder",
        json={
            "store_id": pair["store_id"],
            "sku_id": pair["sku_id"],
            "horizon_days": 7,
            "service_level": 0.95,
            "lead_time_override": 5,
            "current_stock": 0.0,
        },
    )
    assert resp.status_code == 200
    body = resp.json()
    assert body["perishable"] is True
    assert body["lead_time_days"] == 5
    assert body["service_level"] == pytest.approx(0.95)
    assert body["safety_stock"] > 0.0
    assert body["reorder_point"] >= body["safety_stock"]
    assert body["eoq"] >= 0.0
    assert body["order_triggered"] is True
    assert len(body["forecast"]) == 7

    curve = body["cost_tradeoff_curve"]
    assert len(curve) == 8
    assert curve[0]["service_level"] == pytest.approx(0.85)
    assert curve[-1]["service_level"] == pytest.approx(0.995)
    holding = [pt["annual_holding_cost"] for pt in curve]
    stockout = [pt["expected_stockout_penalty_cost"] for pt in curve]
    assert all(holding[i] < holding[i + 1] for i in range(len(holding) - 1))
    assert all(stockout[i] >= stockout[i + 1] for i in range(len(stockout) - 1))


def test_warm_inference_p95_latency_under_150ms(
    client: TestClient, sample_pairs: dict[str, dict[str, Any]]
):
    """Verify warm p95 latency for POST /forecast and POST /optimize-reorder stays under 150ms."""
    pair = sample_pairs["non_perishable"]
    payload_f = {"store_id": pair["store_id"], "sku_id": pair["sku_id"], "horizon_days": 7}
    payload_o = {
        "store_id": pair["store_id"],
        "sku_id": pair["sku_id"],
        "horizon_days": 7,
        "service_level": 0.95,
    }
    # Warm-up call
    assert client.post("/forecast", json=payload_f).status_code == 200
    assert client.post("/optimize-reorder", json=payload_o).status_code == 200

    latencies_ms: list[float] = []
    for _ in range(15):
        t0 = time.perf_counter()
        r1 = client.post("/forecast", json=payload_f)
        latencies_ms.append((time.perf_counter() - t0) * 1000.0)
        assert r1.status_code == 200

        t1 = time.perf_counter()
        r2 = client.post("/optimize-reorder", json=payload_o)
        latencies_ms.append((time.perf_counter() - t1) * 1000.0)
        assert r2.status_code == 200

    p95_ms = float(np.percentile(latencies_ms, 95))
    assert p95_ms < 150.0, f"Warm p95 latency {p95_ms:.2f}ms exceeded 150ms budget"


@pytest.mark.parametrize(
    "endpoint,payload",
    [
        ("/optimize-reorder", {"store_id": 3, "sku_id": 103665, "service_level": 1.0}),
        ("/optimize-reorder", {"store_id": 3, "sku_id": 103665, "service_level": 0.49}),
        ("/optimize-reorder", {"store_id": 3, "sku_id": 103665, "horizon_days": 999}),
        ("/optimize-reorder", {"store_id": 3, "sku_id": 103665, "current_stock": -5.0}),
        ("/optimize-reorder", {"store_id": 3, "sku_id": 103665, "lead_time_override": 0}),
        ("/optimize-reorder", {"store_id": 3, "sku_id": 103665, "lead_time_override": 61}),
        ("/forecast", {"store_id": "1; DROP TABLE daily_sales;--", "sku_id": 103665}),
        ("/forecast", {"store_id": -1, "sku_id": 103665, "horizon_days": 7}),
        ("/forecast", {"store_id": 3, "sku_id": 103665, "horizon_days": 0}),
        ("/forecast", {"store_id": 3, "sku_id": 103665, "unexpected_field": "hack"}),
    ],
)
def test_strict_pydantic_422_rejections(client: TestClient, endpoint: str, payload: dict[str, Any]):
    """Verify out-of-bounds, extra-field, and SQL-injection payloads return HTTP 422."""
    resp = client.post(endpoint, json=payload)
    assert resp.status_code == 422
    body = resp.json()
    assert body["error"]["code"] == "VALIDATION_ERROR"


def test_explicit_cors_headers(client: TestClient):
    """Verify explicit CORS headers allow localhost:5173 / 127.0.0.1:5173 and reject untrusted origins."""
    for allowed in ("http://localhost:5173", "http://127.0.0.1:5173"):
        resp = client.options(
            "/health",
            headers={"Origin": allowed, "Access-Control-Request-Method": "GET"},
        )
        assert resp.status_code == 200
        assert resp.headers.get("access-control-allow-origin") == allowed

    blocked = client.options(
        "/health",
        headers={"Origin": "https://untrusted.example.com", "Access-Control-Request-Method": "GET"},
    )
    assert blocked.headers.get("access-control-allow-origin") is None


def test_not_found_pair_returns_clean_404(client: TestClient):
    """Verify nonexistent (store_id, sku_id) pair returns clean HTTP 404 error envelope."""
    resp = client.post("/forecast", json={"store_id": 999999, "sku_id": 999999, "horizon_days": 7})
    assert resp.status_code == 404
    body = resp.json()
    assert body["error"]["code"] == "HTTP_404"


def test_sanitized_500_hides_tracebacks_and_sql(client: TestClient, monkeypatch: pytest.MonkeyPatch):
    """Verify unhandled internal errors return sanitized HTTP 500 with zero traceback or SQL leakage."""
    def _boom():
        raise RuntimeError("FATAL: password authentication failed for SELECT * FROM daily_sales")

    monkeypatch.setattr(service, "get_backtest_summary", _boom)
    resp = client.get("/backtest-summary")
    assert resp.status_code == 500
    raw_text = resp.text.lower()
    assert "traceback" not in raw_text
    assert "password" not in raw_text
    assert "select *" not in raw_text
    body = resp.json()
    assert body["error"]["code"] == "INTERNAL_SERVER_ERROR"
