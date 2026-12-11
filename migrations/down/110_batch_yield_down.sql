-- Reverts 110. Removing the marker first switches the rule off in the
-- application. Yield difference adjustments already posted stay in the ledger
-- (append-only); only their link rows are kept if any exist, so the table is
-- dropped only while it is empty (its append-only trigger goes with it). The products' factors are cleared.
DELETE FROM migration_markers WHERE name = '110_batch_yield';
UPDATE products SET batch_yield_factor = NULL WHERE batch_yield_factor IS NOT NULL;
DO $$ BEGIN
    IF to_regclass('public.batch_yield_differences') IS NOT NULL
       AND NOT EXISTS (SELECT 1 FROM batch_yield_differences) THEN
        DROP TABLE batch_yield_differences;
    END IF;
END $$;
DELETE FROM correction_reasons c WHERE c.code = 'yield_difference'
   AND NOT EXISTS (SELECT 1 FROM transactions t WHERE t.reason_code = 'yield_difference');
