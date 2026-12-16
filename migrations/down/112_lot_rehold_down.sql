-- Reverts 112. Refuses while any re-hold exists (open or released): holds and their
-- LOT_REHOLD exceptions are evidence and are never deleted; keep 112 if any exist.
-- With none on record the application offers no re-hold again.
DO $$ BEGIN
    IF EXISTS (SELECT 1 FROM lot_holds WHERE reason_code = 'OWNER_REHOLD')
       OR EXISTS (SELECT 1 FROM exceptions WHERE kind = 'LOT_REHOLD') THEN
        RAISE EXCEPTION '112 has re-holds on record; keep it';
    END IF;
END $$;
DELETE FROM migration_markers WHERE name = '112_lot_rehold';
DROP INDEX IF EXISTS exceptions_one_lot_rehold_idx;
ALTER TABLE lot_holds DROP CONSTRAINT IF EXISTS lot_holds_reason_code_check;
ALTER TABLE lot_holds ADD CONSTRAINT lot_holds_reason_code_check CHECK (reason_code IN ('KOSHER_OATS_NOT_YASHAN'));
-- The exceptions kind list keeps LOT_REHOLD (harmless; 084/101/105 precedent).
