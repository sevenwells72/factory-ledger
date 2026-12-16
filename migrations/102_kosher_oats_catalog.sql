-- Kosher oats catalog data (owner decisions 2026-12-01). CATALOG DATA, not schema:
-- apply only with Michael's approval, AFTER 101, as the table owner, port 5432,
-- one transaction (ON_ERROR_STOP, BEGIN, SET LOCAL lock_timeout='5s',
-- SET LOCAL statement_timeout='60s', SET LOCAL search_path=public, COMMIT).
-- STAGING FIRST.
--
--   1. Batch 295 "Batch SS Chocolate Chip Granola #2 — TRIAL" gets brand Sunshine,
--      so it must use extra-kosher oats like every other Sunshine batch.
--   2. New batch "Batch Vanilla Crisp Granola #16 (no almonds) — EXTRA-KOSHER (SS)":
--      extra_kosher, brand Setton, the same recipe as batch 112 (batch_formulas
--      copied row for row) and the same production line.
--   3. Setton French Vanilla 25 LB (133) is packed from that new batch, and
--      Setton Good Ol 25 LB (129) from 283 "Batch Classic Granola #9 —
--      EXTRA-KOSHER (SS)" (products.parent_batch_product_id).
--
-- Every statement is guarded by id AND exact name, so it does nothing on a
-- database where those products differ (local tests, a renamed product).
-- Safe to rerun. No lot, transaction or stock is touched.

UPDATE products SET brand = 'Sunshine'
 WHERE id = 295 AND name = 'Batch SS Chocolate Chip Granola #2 — TRIAL' AND brand IS DISTINCT FROM 'Sunshine';

INSERT INTO products (name, type, default_batch_lb, active, uom, yield_25lb_cases, yield_10lb_cases,
        yield_retail_cases, yield_retail_bags, retail_bag_oz, bags_per_case, brand, verification_status,
        verification_notes, created_via, production_context, has_bom, bom_status, product_category,
        pack_size_lbs, units_per_case, shelf_life_days, storage_type, default_case_weight_lb,
        verification_notes_es, label_type, yield_multiplier, case_size_lb, is_service, is_copack,
        no_production, pack_format, low_stock_threshold, kosher_tier)
SELECT 'Batch Vanilla Crisp Granola #16 (no almonds) — EXTRA-KOSHER (SS)', type, default_batch_lb, true, uom,
        yield_25lb_cases, yield_10lb_cases, yield_retail_cases, yield_retail_bags, retail_bag_oz, bags_per_case,
        'Setton', verification_status, verification_notes, 'migration_102', production_context, has_bom,
        bom_status, product_category, pack_size_lbs, units_per_case, shelf_life_days, storage_type,
        default_case_weight_lb, verification_notes_es, label_type, yield_multiplier, case_size_lb, is_service,
        is_copack, no_production, pack_format, low_stock_threshold, 'extra_kosher'
  FROM products
 WHERE id = 112 AND name = 'Batch Vanilla Crisp Granola #16(no almonds)' AND type = 'batch'
ON CONFLICT (name) DO NOTHING;

INSERT INTO batch_formulas (product_id, ingredient_product_id, quantity_lb, exclude_from_inventory)
SELECT ek.id, bf.ingredient_product_id, bf.quantity_lb, bf.exclude_from_inventory
  FROM products ek
  JOIN products src ON src.id = 112 AND src.name = 'Batch Vanilla Crisp Granola #16(no almonds)'
  JOIN batch_formulas bf ON bf.product_id = src.id
 WHERE ek.name = 'Batch Vanilla Crisp Granola #16 (no almonds) — EXTRA-KOSHER (SS)'
   AND NOT EXISTS (SELECT 1 FROM batch_formulas x WHERE x.product_id = ek.id)
 ORDER BY bf.id;

INSERT INTO product_line_assignments (product_id, line_id)
SELECT ek.id, pla.line_id
  FROM products ek
  JOIN product_line_assignments pla ON pla.product_id = 112
 WHERE ek.name = 'Batch Vanilla Crisp Granola #16 (no almonds) — EXTRA-KOSHER (SS)'
   AND NOT EXISTS (SELECT 1 FROM product_line_assignments x WHERE x.product_id = ek.id AND x.line_id = pla.line_id);

UPDATE products f SET parent_batch_product_id = ek.id
  FROM products ek
 WHERE f.id = 133 AND f.name = 'Granola Setton French Vanilla 25 LB'
   AND ek.name = 'Batch Vanilla Crisp Granola #16 (no almonds) — EXTRA-KOSHER (SS)'
   AND f.parent_batch_product_id IS DISTINCT FROM ek.id;

UPDATE products f SET parent_batch_product_id = 283
 WHERE f.id = 129 AND f.name = 'Granola Setton Good Ol 25 LB'
   AND EXISTS (SELECT 1 FROM products b WHERE b.id = 283 AND b.name = 'Batch Classic Granola #9 — EXTRA-KOSHER (SS)')
   AND f.parent_batch_product_id IS DISTINCT FROM 283;

INSERT INTO migration_markers(name) VALUES ('102_kosher_oats_catalog') ON CONFLICT (name) DO NOTHING;
