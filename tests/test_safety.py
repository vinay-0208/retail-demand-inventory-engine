"""Phase 6 Safety Test Gate: SQL injection defense, ML/OR circuit breakers, CORS/500 & frontend isolation."""

from __future__ import annotations

import ast
import json
import math
import re
import shutil
import subprocess
from pathlib import Path

import numpy as np
import pytest
from fastapi.testclient import TestClient

from api.dependencies import service
from api.main import app
from src.ingestion import PROJECT_ROOT
from src.models import clamp_predictions
from src.optimizer import (
    MAX_SERVICE_LEVEL,
    MIN_SERVICE_LEVEL,
    clamp_service_level,
    compute_z_score,
)

SQL_KEYWORDS = re.compile(r"\b(SELECT|INSERT|UPDATE|DELETE|TRUNCATE|DROP|ALTER|COPY)\b", re.IGNORECASE)


def test_no_fstring_or_format_sql_interpolation_in_src_and_api():
    """Static AST audit: forbid f-strings or .format() inside cursor.execute / SQL strings across src/ and api/."""
    py_files = list((PROJECT_ROOT / "src").rglob("*.py")) + list((PROJECT_ROOT / "api").rglob("*.py"))
    assert len(py_files) >= 8

    violations: list[str] = []
    for path in py_files:
        tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
        for node in ast.walk(tree):
            # 1. Any JoinedStr (f-string) containing SQL keywords
            if isinstance(node, ast.JoinedStr):
                literal_parts = " ".join(
                    v.value for v in node.values if isinstance(v, ast.Constant) and isinstance(v.value, str)
                )
                if SQL_KEYWORDS.search(literal_parts):
                    violations.append(f"{path.relative_to(PROJECT_ROOT)}:{node.lineno} f-string SQL")

            # 2. cursor.execute(...) called with dynamic f-string, BinOp(%), or .format()
            if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute):
                if node.func.attr in {"execute", "copy_expert"} and node.args:
                    first_arg = node.args[0]
                    if isinstance(first_arg, ast.JoinedStr):
                        violations.append(f"{path.relative_to(PROJECT_ROOT)}:{node.lineno} execute(f-string)")
                    elif isinstance(first_arg, ast.BinOp) and isinstance(first_arg.op, (ast.Mod, ast.Add)):
                        violations.append(f"{path.relative_to(PROJECT_ROOT)}:{node.lineno} execute(binop)")
                    elif (
                        isinstance(first_arg, ast.Call)
                        and isinstance(first_arg.func, ast.Attribute)
                        and first_arg.func.attr == "format"
                    ):
                        violations.append(f"{path.relative_to(PROJECT_ROOT)}:{node.lineno} execute(.format)")

    assert not violations, f"Unsafe dynamic SQL detected: {violations}"


def test_api_rejects_sql_injection_and_bounds_violations_with_422():
    """Verify FastAPI rejects SQL-injection and out-of-range numeric payloads with HTTP 422."""
    with TestClient(app, raise_server_exceptions=False) as client:
        malicious_payloads = [
            ("/forecast", {"store_id": "3 OR 1=1", "sku_id": 103665}),
            ("/forecast", {"store_id": 3, "sku_id": "103665; DROP TABLE stores;--"}),
            ("/optimize-reorder", {"store_id": 3, "sku_id": 103665, "service_level": 1.0}),
            ("/optimize-reorder", {"store_id": 3, "sku_id": 103665, "service_level": 0.49}),
            ("/optimize-reorder", {"store_id": 3, "sku_id": 103665, "horizon_days": 999}),
            ("/optimize-reorder", {"store_id": 3, "sku_id": 103665, "current_stock": -5}),
            ("/optimize-reorder", {"store_id": 3, "sku_id": 103665, "lead_time_override": 0}),
        ]
        for endpoint, payload in malicious_payloads:
            resp = client.post(endpoint, json=payload)
            assert resp.status_code == 422, f"{endpoint} accepted {payload} with HTTP {resp.status_code}"


def test_model_clamping_and_service_level_circuit_breakers():
    """Verify prediction clamping [0, 3 * rolling_max_30] and service_level [0.50, 0.999] circuit breakers."""
    raw = np.array([-100.0, np.nan, np.inf, -np.inf, 45.0, 9999.0], dtype=np.float32)
    rmax = np.array([10.0, 10.0, 10.0, 10.0, 20.0, 15.0], dtype=np.float32)
    l7 = np.array([5.0, 5.0, 5.0, 5.0, 10.0, 10.0], dtype=np.float32)

    clamped = clamp_predictions(raw, rmax, l7)
    assert np.isfinite(clamped).all()
    assert (clamped >= 0.0).all()
    assert (clamped <= 3.0 * rmax + 1e-4).all()
    assert clamped[4] == pytest.approx(45.0)
    assert clamped[5] == pytest.approx(45.0)

    for bad_alpha in (-10.0, 0.0, 0.49, 1.0, 1.5, float("inf"), float("-inf"), float("nan")):
        clamped_sl = clamp_service_level(bad_alpha)
        assert MIN_SERVICE_LEVEL <= clamped_sl <= MAX_SERVICE_LEVEL
        z = compute_z_score(bad_alpha)
        assert math.isfinite(z) and z >= 0.0


def test_sanitized_500_and_strict_cors_origin_restrictions(monkeypatch: pytest.MonkeyPatch):
    """Verify HTTP 500 strips tracebacks/SQL internals and CORS rejects untrusted origins."""
    with TestClient(app, raise_server_exceptions=False) as client:
        # Allowed origins
        for origin in ("http://localhost:5173", "http://127.0.0.1:5173"):
            r = client.options("/health", headers={"Origin": origin, "Access-Control-Request-Method": "GET"})
            assert r.headers.get("access-control-allow-origin") == origin

        # Disallowed origin must be rejected (no wildcard *)
        r_bad = client.options(
            "/health",
            headers={"Origin": "https://attacker.invalid", "Access-Control-Request-Method": "GET"},
        )
        allow_origin = r_bad.headers.get("access-control-allow-origin")
        assert allow_origin is None and allow_origin != "*"

        # Simulated DB error must never leak internals
        def _crash():
            raise RuntimeError("psycopg2.OperationalError: postgresql://retail_user:secret@db:5432/retail_demand")

        monkeypatch.setattr(service, "get_metadata", _crash)
        r500 = client.get("/metadata")
        assert r500.status_code == 500
        body_text = r500.text.lower()
        assert "postgresql://" not in body_text
        assert "secret" not in body_text
        assert "traceback" not in body_text
        assert r500.json()["error"]["code"] == "INTERNAL_SERVER_ERROR"


def test_frontend_secret_isolation_xss_prevention_and_csv_sanitization():
    """Verify frontend exposes no DB credentials, prohibits dangerouslySetInnerHTML, and escapes CSV formulas."""
    frontend_dir = PROJECT_ROOT / "frontend"
    assert (frontend_dir / ".env.example").is_file()

    # 1. Check frontend/.env and frontend/.env.example contain ONLY VITE_API_BASE_URL (no DB credentials)
    forbidden_secret_keys = ("POSTGRES_", "DATABASE_URL", "DB_PASSWORD", "KAGGLE_KEY")
    for env_name in (".env.example", ".env"):
        env_path = frontend_dir / env_name
        if env_path.is_file():
            content = env_path.read_text(encoding="utf-8")
            assert "VITE_API_BASE_URL=" in content
            for key in forbidden_secret_keys:
                assert key not in content, f"Forbidden secret key '{key}' found in frontend/{env_name}"

    # 2. Check all frontend/src files for zero dangerouslySetInnerHTML and zero DB credentials
    src_files = list((frontend_dir / "src").rglob("*.ts")) + list((frontend_dir / "src").rglob("*.tsx"))
    assert len(src_files) >= 6
    for path in src_files:
        text = path.read_text(encoding="utf-8")
        assert "dangerouslySetInnerHTML" not in text, f"XSS sink found in {path}"
        for key in forbidden_secret_keys:
            assert key not in text, f"DB credential reference '{key}' found in {path}"

    # 3. Behavioral execution of CSV formula-injection sanitizer in frontend/src/api/client.ts
    client_path = (frontend_dir / "src" / "api" / "client.ts").resolve()
    node_bin = shutil.which("node")
    assert node_bin is not None, "node binary required to execute frontend CSV sanitizer tests"

    js_probe = (
        f"import({json.dumps(client_path.as_uri())}).then(m => {{"
        "const cases = {"
        "eq: m.sanitizeCsvCell('=CMD()'),"
        "plus: m.sanitizeCsvCell('+1+1'),"
        "minus: m.sanitizeCsvCell('-2+3'),"
        "at: m.sanitizeCsvCell('@SUM(A1)'),"
        "ws_eq: m.sanitizeCsvCell(' =1+1'),"
        "quoted: m.sanitizeCsvCell('safe, \"quoted\"'),"
        "csv: m.buildSafeCsv(['col', '=hdr'], [['ok', '+bad']])"
        "};"
        "console.log(JSON.stringify(cases));"
        "});"
    )
    proc = subprocess.run([node_bin, "-e", js_probe], capture_output=True, text=True, check=True)
    results = json.loads(proc.stdout.strip())
    assert results["eq"] == "'=CMD()"
    assert results["plus"] == "'+1+1"
    assert results["minus"] == "'-2+3"
    assert results["at"] == "'@SUM(A1)"
    assert results["ws_eq"] == "' =1+1"
    assert results["quoted"] == '"safe, ""quoted"""'
    assert results["csv"] == "col,'=hdr\r\nok,'+bad"


def test_rate_limit_429_enforcement(monkeypatch: pytest.MonkeyPatch):
    """Verify slowapi enforces rate limits and returns HTTP 429 with RATE_LIMIT_EXCEEDED."""
    from api.main import limiter

    limiter._storage.reset()
    try:
        with TestClient(app, raise_server_exceptions=False) as client:
            meta = client.get("/metadata")
            assert meta.status_code == 200
            pair = meta.json()["pairs"][0]
            payload = {"store_id": pair["store_id"], "sku_id": pair["sku_id"], "horizon_days": 7}

            statuses: list[int] = []
            for _ in range(65):
                r = client.post("/forecast", json=payload)
                statuses.append(r.status_code)
                if r.status_code == 429:
                    assert r.json()["error"]["code"] == "RATE_LIMIT_EXCEEDED"
                    break
            assert 429 in statuses, "Expected slowapi to return HTTP 429 after exceeding 60/minute"
    finally:
        limiter._storage.reset()


def test_zip_slip_sibling_prefix_blocked(tmp_path: Path):
    """Verify _safe_extract_zip blocks sibling-directory prefix bypasses like ../raw_evil/pwn.txt."""
    import zipfile
    from src.ingestion import _safe_extract_zip

    target_dir = tmp_path / "raw"
    target_dir.mkdir()
    zip_path = tmp_path / "evil.zip"
    with zipfile.ZipFile(zip_path, "w") as zf:
        zf.writestr("../raw_evil/pwn.txt", "evil")

    with pytest.raises(ValueError, match="Unsafe zip member path"):
        _safe_extract_zip(zip_path, target_dir)
