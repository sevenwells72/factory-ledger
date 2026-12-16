-- Reverts 102 catalog data. Points 129 and 133 back at their CNS batches and puts
-- 295's brand back to blank. The Vanilla Crisp #16 EK batch is removed only while
-- nothing references it (no lot, ledger line, order line or other product);
-- otherwise it is deactivated, never deleted.
UPDATE products SET parent_batch_product_id = 107
 WHERE id = 129 AND name = 'Granola Setton Good Ol 25 LB' AND parent_batch_product_id = 283;
UPDATE products f SET parent_batch_product_id = 112
  FROM products ek
 WHERE f.id = 133 AND f.name = 'Granola Setton French Vanilla 25 LB'
   AND ek.name = 'Batch Vanilla Crisp Granola #16 (no almonds) — EXTRA-KOSHER (SS)'
   AND f.parent_batch_product_id = ek.id;
UPDATE products SET brand = NULL
 WHERE id = 295 AND name = 'Batch SS Chocolate Chip Granola #2 — TRIAL' AND brand = 'Sunshine';
DO $$ DECLARE ek integer; BEGIN
    SELECT id INTO ek FROM products WHERE name = 'Batch Vanilla Crisp Granola #16 (no almonds) — EXTRA-KOSHER (SS)';
    IF ek IS NULL THEN RETURN; END IF;
    IF EXISTS (SELECT 1 FROM lots WHERE product_id = ek)
       OR EXISTS (SELECT 1 FROM transaction_lines WHERE product_id = ek)
       OR EXISTS (SELECT 1 FROM sales_order_lines WHERE product_id = ek)
       OR EXISTS (SELECT 1 FROM products WHERE parent_batch_product_id = ek)
       OR EXISTS (SELECT 1 FROM production_runs WHERE product_id = ek) THEN
        UPDATE products SET active = false WHERE id = ek;
    ELSE
        DELETE FROM product_line_assignments WHERE product_id = ek;
        DELETE FROM batch_formulas WHERE product_id = ek;
        DELETE FROM products WHERE id = ek;
    END IF;
END $$;
DELETE FROM migration_markers WHERE name = '102_kosher_oats_catalog';
