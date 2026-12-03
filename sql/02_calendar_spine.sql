-- Phase 2: Parameterized Store-Level Calendar Spine Query
-- Cross-joins the dense daily calendar [min_date, max_date] with active (store_id, sku_id)
-- pairs for a single store, coalescing missing sales to 0 and on_promotion to FALSE.

WITH date_bounds AS (
    SELECT
        MIN(sale_date) AS min_date,
        MAX(sale_date) AS max_date
    FROM daily_sales
),
calendar AS (
    SELECT gs::date AS sale_date
    FROM date_bounds,
         generate_series(date_bounds.min_date, date_bounds.max_date, INTERVAL '1 day') AS gs
),
active_skus AS (
    SELECT store_id, sku_id
    FROM inventory_policies
    WHERE store_id = %(store_id)s
)
SELECT
    c.sale_date,
    a.store_id,
    a.sku_id,
    COALESCE(ds.units_sold, 0)::numeric(12, 3) AS units_sold,
    COALESCE(ds.on_promotion, FALSE) AS on_promotion,
    p.family,
    p.perishable,
    s.city,
    s.state,
    s.cluster
FROM active_skus a
CROSS JOIN calendar c
INNER JOIN products p
    ON p.sku_id = a.sku_id
INNER JOIN stores s
    ON s.store_id = a.store_id
LEFT JOIN daily_sales ds
    ON ds.sale_date = c.sale_date
   AND ds.store_id = a.store_id
   AND ds.sku_id = a.sku_id
ORDER BY a.store_id, a.sku_id, c.sale_date;
