-- Reverts 118. Refuses once any wrong-lot correction or review item was recorded
-- under it: without the table a recall search could no longer name the lot that was
-- really used. To switch the rules off and keep the records, delete only the
-- marker; Adjust then works as before 118, and recall searches keep showing every
-- correction already recorded:
--   DELETE FROM migration_markers WHERE name = '118_wrong_lot_corrections';
--
-- Run in one transaction. The table is locked (ACCESS EXCLUSIVE) before the checks
-- and the lock is held through the teardown. Every reference to a 118 object is
-- guarded and run through EXECUTE, so a second run is a no-op.
DO $$
DECLARE found boolean;
BEGIN
    -- Same order as a posting: the correction first, then its review item.
    IF to_regclass('public.wrong_lot_corrections') IS NOT NULL THEN
        EXECUTE 'LOCK TABLE wrong_lot_corrections IN ACCESS EXCLUSIVE MODE';
        EXECUTE 'SELECT EXISTS (SELECT 1 FROM wrong_lot_corrections)' INTO found;
        IF found THEN RAISE EXCEPTION '118 has wrong-lot corrections on record; keep it'; END IF;
    END IF;
    EXECUTE 'LOCK TABLE exceptions IN SHARE ROW EXCLUSIVE MODE';
    IF EXISTS (SELECT 1 FROM exceptions WHERE kind = 'WRONG_LOT_REVIEW') THEN
        RAISE EXCEPTION '118 has review items on record; keep it';
    END IF;
    DELETE FROM migration_markers WHERE name = '118_wrong_lot_corrections';
    EXECUTE 'DROP TABLE IF EXISTS wrong_lot_corrections';
    EXECUTE 'DROP INDEX IF EXISTS exceptions_one_open_wrong_lot_idx';
    -- The exceptions kind constraint keeps naming WRONG_LOT_REVIEW: a wider check rejects nothing.
END $$;
