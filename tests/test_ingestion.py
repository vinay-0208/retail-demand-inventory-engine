"""Phase 1 Exit Gate tests: real CSV presence, PostgreSQL counts, CHECK constraints & seeding."""

from __future__ import annotations

import json
from decimal import Decimal
from pathlib import Path

import pandas as pd
import psycopg2
import pytest

from src.ingestion import (
    MANIFEST_PATH,
    RAW_DIR,
    REQUIRED_CSV_COLUMNS,
    get_postgres_uri,
    seed_inventory_policies,
    seed_product_economics,
)


@pytest.fixture(scope="module")
def db_conn():
    """Yield a PostgreSQL connection for Phase 1 verification tests."""
    conn = psycopg2.connect(get_postgres_uri())
    try:
        yield conn
    finally:
        conn.close()


def test_real_kaggle_csvs_present_and_valid():
    """Verify all 5 required Kaggle CSV files exist in data/raw/ with expected headers."""
    for filename, expected_cols in REQUIRED_CSV_COLUMNS.items():
        path = RAW_DIR / filename
        assert path.is_file(), f"Missing real Kaggle CSV: {path}"
        assert path.stat().st_size > 0, f"Raw CSV is empty: {path}"
        header = set(pd.read_csv(path, nrows=0).columns)
        assert expected_cols.issubset(header), (
            f"{filename} missing columns: {expected_cols - header}"
        )


def test_ingestion_manifest_checkpoint():
    """Verify 01_ingested_manifest.json exists, completed cleanly, and stayed under 4 GB RAM."""
    assert MANIFEST_PATH.is_file(), f"Missing manifest checkpoint: {MANIFEST_PATH}"
    manifest = json.loads(MANIFEST_PATH.read_text(encoding="utf-8"))
    assert manifest["status"] == "completed"
    assert manifest["peak_ram_mb"] < 4096.0
    for table in ("stores", "products", "daily_sales", "inventory_policies"):
        assert manifest["table_row_counts"][table] > 0


def test_all_four_tables_populated_from_real_records(db_conn):
    """Verify all 4 PostgreSQL tables are populated and aligned with real source counts."""
    manifest = json.loads(MANIFEST_PATH.read_text(encoding="utf-8"))
    expected_stores = len(pd.read_csv(RAW_DIR / "stores.csv"))
    expected_products = len(pd.read_csv(RAW_DIR / "items.csv"))

    with db_conn.cursor() as cur:
        cur.execute("SELECT COUNT(*) FROM stores;")
        stores_count = cur.fetchone()[0]
        cur.execute("SELECT COUNT(*) FROM products;")
        products_count = cur.fetchone()[0]
        cur.execute("SELECT COUNT(*) FROM daily_sales;")
        sales_count = cur.fetchone()[0]
        cur.execute("SELECT COUNT(*) FROM inventory_policies;")
        policies_count = cur.fetchone()[0]
        cur.execute("SELECT COUNT(DISTINCT (store_id, sku_id)) FROM daily_sales;")
        distinct_pairs = cur.fetchone()[0]
        cur.execute("SELECT COUNT(DISTINCT store_id) FROM daily_sales;")
        distinct_stores = cur.fetchone()[0]

    assert stores_count == expected_stores
    assert products_count == expected_products
    assert sales_count == manifest["table_row_counts"]["daily_sales"]
    assert sales_count > 10_000
    assert policies_count == distinct_pairs
    assert distinct_stores == len(manifest["slice_config"]["selected_store_ids"])


def test_composite_index_exists(db_conn):
    """Verify composite index idx_sales_store_sku_date exists on daily_sales."""
    with db_conn.cursor() as cur:
        cur.execute(
            "SELECT indexdef FROM pg_indexes "
            "WHERE tablename = %s AND indexname = %s;",
            ("daily_sales", "idx_sales_store_sku_date"),
        )
        row = cur.fetchone()
    assert row is not None, "Missing composite index idx_sales_store_sku_date"
    indexdef = row[0].lower()
    assert "(store_id, sku_id, sale_date)" in indexdef


def test_zero_null_or_invalid_values(db_conn):
    """Verify zero NULLs, zero negative costs/units, and valid ranges across all tables."""
    with db_conn.cursor() as cur:
        # Products bounds and exact margin / holding rate rules
        cur.execute(
            """
            SELECT COUNT(*) FROM products
            WHERE family IS NULL
               OR perishable IS NULL
               OR unit_cost IS NULL OR unit_cost < 2.00 OR unit_cost > 45.00
               OR selling_price IS NULL OR ABS(selling_price - ROUND(unit_cost * 1.35, 2)) > 0.01
               OR holding_cost_rate IS NULL
               OR (perishable = TRUE AND holding_cost_rate <> 0.3500)
               OR (perishable = FALSE AND holding_cost_rate <> 0.2000);
            """
        )
        assert cur.fetchone()[0] == 0

        # Daily sales non-null and non-negative
        cur.execute(
            """
            SELECT COUNT(*) FROM daily_sales
            WHERE sale_date IS NULL
               OR store_id IS NULL
               OR sku_id IS NULL
               OR units_sold IS NULL OR units_sold < 0
               OR on_promotion IS NULL;
            """
        )
        assert cur.fetchone()[0] == 0

        # Inventory policies bounds
        cur.execute(
            """
            SELECT COUNT(*) FROM inventory_policies
            WHERE current_stock IS NULL OR current_stock < 0
               OR supplier_lead_time_days IS NULL
               OR supplier_lead_time_days < 2 OR supplier_lead_time_days > 10
               OR ordering_cost IS NULL
               OR ordering_cost < 15.00 OR ordering_cost > 50.00;
            """
        )
        assert cur.fetchone()[0] == 0


def test_postgres_check_constraints_enforced(db_conn):
    """Verify PostgreSQL CHECK constraints reject negative costs, sales, and invalid lead times."""
    with db_conn.cursor() as cur:
        # Fetch valid existing keys for FK-safe constraint tests
        cur.execute("SELECT store_id, sku_id FROM inventory_policies LIMIT 1;")
        valid_store, valid_sku = cur.fetchone()

        # 1. products.unit_cost > 0
        cur.execute("SAVEPOINT sp_unit_cost;")
        with pytest.raises(psycopg2.errors.CheckViolation):
            cur.execute(
                """
                INSERT INTO products (sku_id, family, perishable, unit_cost, selling_price, holding_cost_rate)
                VALUES (%s, %s, %s, %s, %s, %s);
                """,
                (999_999_999, "TEST", False, Decimal("-5.00"), Decimal("10.00"), Decimal("0.20")),
            )
        cur.execute("ROLLBACK TO SAVEPOINT sp_unit_cost;")

        # 2. daily_sales.units_sold >= 0
        cur.execute("SAVEPOINT sp_units_sold;")
        with pytest.raises(psycopg2.errors.CheckViolation):
            cur.execute(
                """
                INSERT INTO daily_sales (sale_date, store_id, sku_id, units_sold, on_promotion)
                VALUES (%s, %s, %s, %s, %s);
                """,
                ("1999-01-01", valid_store, valid_sku, Decimal("-1.000"), False),
            )
        cur.execute("ROLLBACK TO SAVEPOINT sp_units_sold;")

        # 3. inventory_policies.supplier_lead_time_days >= 1
        cur.execute("SAVEPOINT sp_lead_time;")
        with pytest.raises(psycopg2.errors.CheckViolation):
            cur.execute(
                """
                UPDATE inventory_policies
                SET supplier_lead_time_days = %s
                WHERE store_id = %s AND sku_id = %s;
                """,
                (0, valid_store, valid_sku),
            )
        cur.execute("ROLLBACK TO SAVEPOINT sp_lead_time;")

        # 4. inventory_policies.ordering_cost > 0
        cur.execute("SAVEPOINT sp_ordering_cost;")
        with pytest.raises(psycopg2.errors.CheckViolation):
            cur.execute(
                """
                UPDATE inventory_policies
                SET ordering_cost = %s
                WHERE store_id = %s AND sku_id = %s;
                """,
                (Decimal("0.00"), valid_store, valid_sku),
            )
        cur.execute("ROLLBACK TO SAVEPOINT sp_ordering_cost;")

    db_conn.rollback()


def test_deterministic_seeding_reproducibility():
    """Verify product economics and inventory policy seeding are 100% deterministic."""
    sample_items = pd.DataFrame(
        {
            "item_nbr": [103665, 105574, 105575],
            "family": ["BREAD/BAKERY", "GROCERY I", "PRODUCE"],
            "perishable": [1, 0, 1],
        }
    )
    first = seed_product_economics(sample_items)
    second = seed_product_economics(sample_items)
    pd.testing.assert_frame_equal(first, second)
    assert (first["unit_cost"] >= 2.0).all() and (first["unit_cost"] <= 45.0).all()
    assert first.loc[0, "holding_cost_rate"] == pytest.approx(0.35)
    assert first.loc[1, "holding_cost_rate"] == pytest.approx(0.20)

    velocity = {(1, 103665): 12.5, (1, 105574): 4.2}
    pol_first = seed_inventory_policies(velocity)
    pol_second = seed_inventory_policies(velocity)
    pd.testing.assert_frame_equal(pol_first, pol_second)
    assert (pol_first["supplier_lead_time_days"] >= 2).all()
    assert (pol_first["supplier_lead_time_days"] <= 10).all()
    assert (pol_first["ordering_cost"] >= 15.0).all()
    assert (pol_first["ordering_cost"] <= 50.0).all()
