-- Confirm a shipped lot by the supplier lot number on the bag (Michael, 2026-12-17, issue 386).
-- Explicit apply only, as the app/table owner, port 5432, BEFORE the page offers the choice:
-- BEGIN; SET LOCAL lock_timeout='5s'; SET LOCAL search_path=public;
-- run this file with ON_ERROR_STOP; COMMIT. Requires 090. STAGING FIRST.
-- 1. transaction_lot_confirmations.method gains 'supplier_lot': the person typed the
--    supplier's lot number printed on the bag, and exactly one CNS lot of that product
--    carries it. Existing methods unchanged. No data rewrite.
-- 2. A new column, matched_supplier_lot: the supplier lot number on file that the typed
--    value matched. `value` stays what the person typed. Filled for 'supplier_lot' only.
-- Until the marker exists, FL refuses this method (SUPPLIER_LOT_CONFIRMATION_UNAVAILABLE,
-- nothing posts) and no draft offers it, so a code deploy without this file changes nothing.
-- Every other method must leave matched_supplier_lot NULL (not blank text).
-- Lock and time: the column and both CHECKs are one ALTER TABLE statement, so the table is
-- locked (ACCESS EXCLUSIVE) once and its rows are read once to validate both CHECKs together.
-- Production had 929 rows (144 kB) on 2026-12-17, counted read-only: the scan takes a moment,
-- so NOT VALID plus a later VALIDATE is not worth a second step. The nullable column needs no rewrite.
-- No ledger row (transactions, transaction_lines) is read or written. Safe to rerun.
DO $$ BEGIN
    IF NOT EXISTS (SELECT 1 FROM migration_markers WHERE name='090_make_lot_selection') THEN
        RAISE EXCEPTION '132 needs migration 090_make_lot_selection first';
    END IF;
END $$;
ALTER TABLE transaction_lot_confirmations
    ADD COLUMN IF NOT EXISTS matched_supplier_lot text,
    DROP CONSTRAINT IF EXISTS transaction_lot_confirmations_method_check,
    DROP CONSTRAINT IF EXISTS transaction_lot_confirmations_supplier_lot_check,
    ADD CONSTRAINT transaction_lot_confirmations_method_check
        CHECK (method IN ('last4','full_code','scan','pallet','selected','supplier_lot')),
    ADD CONSTRAINT transaction_lot_confirmations_supplier_lot_check
        CHECK ((method = 'supplier_lot' AND matched_supplier_lot IS NOT NULL AND btrim(matched_supplier_lot) <> '')
            OR (method <> 'supplier_lot' AND matched_supplier_lot IS NULL));
INSERT INTO migration_markers(name) VALUES ('132_confirm_by_supplier_lot') ON CONFLICT DO NOTHING;
