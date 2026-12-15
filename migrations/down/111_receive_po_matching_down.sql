-- Reverts 111. Refuses once any delivery was recorded under it, any order was
-- marked Regular/Yoshon, or a RECEIVE_PHOTO_MISSING item exists: those are
-- records of what happened at the dock. Without 111 receiving matches the
-- oldest open order again.
DO $$ BEGIN
    IF to_regclass('public.receive_matches') IS NOT NULL AND EXISTS (SELECT 1 FROM receive_matches) THEN
        RAISE EXCEPTION '111 has deliveries on record; keep it';
    END IF;
    IF EXISTS (SELECT 1 FROM information_schema.columns WHERE table_name='expected_receipts' AND column_name='oats_kind')
       AND EXISTS (SELECT 1 FROM expected_receipts WHERE oats_kind IS NOT NULL) THEN
        RAISE EXCEPTION '111 has orders marked Regular/Yoshon; keep it';
    END IF;
    IF EXISTS (SELECT 1 FROM exceptions WHERE kind='RECEIVE_PHOTO_MISSING') THEN
        RAISE EXCEPTION '111 has photo-missing items; keep it';
    END IF;
END $$;
DELETE FROM migration_markers WHERE name = '111_receive_po_matching';
DROP INDEX IF EXISTS exceptions_one_receive_photo_idx;
DROP TABLE IF EXISTS receive_order_links;
DROP TABLE IF EXISTS receive_matches;
ALTER TABLE expected_receipts DROP CONSTRAINT IF EXISTS expected_receipts_oats_kind_check;
ALTER TABLE expected_receipts DROP COLUMN IF EXISTS oats_kind;
