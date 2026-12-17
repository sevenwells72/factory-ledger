-- Reverts 119. Refuses once any correction placed a hold, reported a shipment or
-- failed to save a hold: holds, their review items and those records are evidence
-- and are never deleted. To switch the rule off and keep the records, delete only
-- the marker; corrections then save without a hold, as with 118 alone, and holds
-- already placed stay until Michael releases them:
--   DELETE FROM migration_markers WHERE name = '119_wrong_lot_holds';
--
-- Run in one transaction. Every reference to a 119 object is guarded, so a second
-- run is a no-op.
DO $$
DECLARE found boolean;
BEGIN
    IF to_regclass('public.wrong_lot_hold_checks') IS NOT NULL THEN
        EXECUTE 'LOCK TABLE wrong_lot_hold_checks IN ACCESS EXCLUSIVE MODE';
        EXECUTE 'SELECT EXISTS (SELECT 1 FROM wrong_lot_hold_checks WHERE outcome <> ''none'')' INTO found;
        IF found THEN RAISE EXCEPTION '119 has holds or failed holds on record; keep it'; END IF;
    END IF;
    LOCK TABLE lot_holds IN ACCESS EXCLUSIVE MODE;
    LOCK TABLE exceptions IN SHARE ROW EXCLUSIVE MODE;
    IF EXISTS (SELECT 1 FROM lot_holds WHERE reason_code = 'WRONG_LOT_CORRECTION')
       OR EXISTS (SELECT 1 FROM exceptions WHERE kind = 'WRONG_LOT_HOLD') THEN
        RAISE EXCEPTION '119 has holds on record; keep it';
    END IF;
    DELETE FROM migration_markers WHERE name = '119_wrong_lot_holds';
    EXECUTE 'DROP TABLE IF EXISTS wrong_lot_hold_checks';
    EXECUTE 'DROP INDEX IF EXISTS exceptions_one_wrong_lot_hold_idx';
    ALTER TABLE lot_holds DROP CONSTRAINT IF EXISTS lot_holds_reason_code_check;
    ALTER TABLE lot_holds ADD CONSTRAINT lot_holds_reason_code_check
        CHECK (reason_code IN ('KOSHER_OATS_NOT_YASHAN', 'OWNER_REHOLD'));
    -- The exceptions kind constraint keeps naming WRONG_LOT_HOLD: a wider check rejects nothing.
    -- The same for the longer notices.
END $$;
