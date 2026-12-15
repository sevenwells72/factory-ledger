-- Reverts 111. Refuses once any delivery was recorded under it, any order was
-- marked Regular/Yoshon, or a RECEIVE_PHOTO_MISSING item exists: those are
-- records of what happened at the dock. Without 111 receiving matches the
-- oldest open order again.
--
-- Run in one transaction. The tables are locked (ACCESS EXCLUSIVE) BEFORE the
-- emptiness checks and the locks are held through the teardown, so a delivery
-- being saved at the same moment either commits first (and the check refuses)
-- or waits for the rollback; its records are never dropped. Every reference to
-- a 111 object is guarded and run through EXECUTE, so a second run after a
-- finished rollback is a no-op. No top-level DROP statement.
DO $$
DECLARE
    has_matches boolean := to_regclass('public.receive_matches') IS NOT NULL;
    has_links   boolean := to_regclass('public.receive_order_links') IS NOT NULL;
    has_mark    boolean := EXISTS (SELECT 1 FROM information_schema.columns WHERE table_schema = 'public'
                                     AND table_name = 'expected_receipts' AND column_name = 'oats_kind');
    found       boolean;
BEGIN
    IF has_matches THEN EXECUTE 'LOCK TABLE receive_matches IN ACCESS EXCLUSIVE MODE'; END IF;
    IF has_links THEN EXECUTE 'LOCK TABLE receive_order_links IN ACCESS EXCLUSIVE MODE'; END IF;
    EXECUTE 'LOCK TABLE expected_receipts IN ACCESS EXCLUSIVE MODE';
    EXECUTE 'LOCK TABLE exceptions IN ACCESS EXCLUSIVE MODE';

    IF has_matches THEN
        EXECUTE 'SELECT EXISTS (SELECT 1 FROM receive_matches)' INTO found;
        IF found THEN RAISE EXCEPTION '111 has deliveries on record; keep it'; END IF;
    END IF;
    IF has_links THEN
        EXECUTE 'SELECT EXISTS (SELECT 1 FROM receive_order_links)' INTO found;
        IF found THEN RAISE EXCEPTION '111 has late links on record; keep it'; END IF;
    END IF;
    IF has_mark THEN
        EXECUTE 'SELECT EXISTS (SELECT 1 FROM expected_receipts WHERE oats_kind IS NOT NULL)' INTO found;
        IF found THEN RAISE EXCEPTION '111 has orders marked Regular/Yoshon; keep it'; END IF;
    END IF;
    IF EXISTS (SELECT 1 FROM exceptions WHERE kind = 'RECEIVE_PHOTO_MISSING') THEN
        RAISE EXCEPTION '111 has photo-missing items; keep it';
    END IF;

    -- Teardown, still holding the locks taken above.
    DELETE FROM migration_markers WHERE name = '111_receive_po_matching';
    EXECUTE 'DROP INDEX IF EXISTS exceptions_one_receive_photo_idx';
    EXECUTE 'DROP TABLE IF EXISTS receive_order_links';
    EXECUTE 'DROP TABLE IF EXISTS receive_matches';
    EXECUTE 'ALTER TABLE expected_receipts DROP CONSTRAINT IF EXISTS expected_receipts_oats_kind_check';
    EXECUTE 'ALTER TABLE expected_receipts DROP COLUMN IF EXISTS oats_kind';
    EXECUTE 'ALTER TABLE expected_receipts DROP COLUMN IF EXISTS auto_closed_at';
END $$;
