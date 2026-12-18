-- Removing the marker alone switches the choice off; the code then behaves as before 132.
-- Refuses to narrow the table while any 'supplier_lot' evidence exists
-- (append-only evidence is never rewritten): then only the marker may be removed by hand.
DO $$ BEGIN
    IF EXISTS (SELECT 1 FROM transaction_lot_confirmations WHERE method='supplier_lot') THEN
        RAISE EXCEPTION 'supplier_lot confirmations exist; keep migration 132';
    END IF;
END $$;
DELETE FROM migration_markers WHERE name='132_confirm_by_supplier_lot';
ALTER TABLE transaction_lot_confirmations DROP CONSTRAINT IF EXISTS transaction_lot_confirmations_supplier_lot_check;
ALTER TABLE transaction_lot_confirmations DROP CONSTRAINT IF EXISTS transaction_lot_confirmations_method_check;
ALTER TABLE transaction_lot_confirmations ADD CONSTRAINT transaction_lot_confirmations_method_check
    CHECK (method IN ('last4','full_code','scan','pallet','selected'));
ALTER TABLE transaction_lot_confirmations DROP COLUMN IF EXISTS matched_supplier_lot;
