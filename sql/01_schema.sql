-- Phase 1: Hardened PostgreSQL 16 Schema for Retail Demand Forecasting & Inventory Optimisation
-- Idempotent DDL with strict primary keys, foreign keys, CHECK constraints, and composite indexes.

CREATE TABLE IF NOT EXISTS stores (
    store_id   INT PRIMARY KEY CHECK (store_id > 0),
    city       VARCHAR(100) NOT NULL,
    state      VARCHAR(100) NOT NULL,
    store_type CHAR(1) NOT NULL,
    cluster    INT NOT NULL CHECK (cluster >= 0)
);

CREATE TABLE IF NOT EXISTS products (
    sku_id            INT PRIMARY KEY CHECK (sku_id > 0),
    family            VARCHAR(100) NOT NULL,
    perishable        BOOLEAN NOT NULL,
    unit_cost         NUMERIC(10, 2) NOT NULL CHECK (unit_cost > 0),
    selling_price     NUMERIC(10, 2) NOT NULL CHECK (selling_price > 0 AND selling_price >= unit_cost),
    holding_cost_rate NUMERIC(5, 4) NOT NULL CHECK (holding_cost_rate > 0 AND holding_cost_rate <= 1)
);

CREATE TABLE IF NOT EXISTS daily_sales (
    sale_date    DATE NOT NULL,
    store_id     INT NOT NULL REFERENCES stores(store_id) ON DELETE RESTRICT,
    sku_id       INT NOT NULL REFERENCES products(sku_id) ON DELETE RESTRICT,
    units_sold   NUMERIC(12, 3) NOT NULL CHECK (units_sold >= 0),
    on_promotion BOOLEAN NOT NULL DEFAULT FALSE,
    PRIMARY KEY (sale_date, store_id, sku_id)
);

CREATE INDEX IF NOT EXISTS idx_sales_store_sku_date
    ON daily_sales (store_id, sku_id, sale_date);

CREATE TABLE IF NOT EXISTS inventory_policies (
    store_id                INT NOT NULL REFERENCES stores(store_id) ON DELETE RESTRICT,
    sku_id                  INT NOT NULL REFERENCES products(sku_id) ON DELETE RESTRICT,
    current_stock           NUMERIC(12, 3) NOT NULL CHECK (current_stock >= 0),
    supplier_lead_time_days INT NOT NULL CHECK (supplier_lead_time_days >= 1),
    ordering_cost           NUMERIC(10, 2) NOT NULL CHECK (ordering_cost > 0),
    PRIMARY KEY (store_id, sku_id)
);
