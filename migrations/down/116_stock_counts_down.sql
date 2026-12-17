-- Reverts 116. Refuses once any count was recorded under it, or any posting
-- carries its reason: those are records of what was counted. Without 116 a
-- count is entered on Adjust as a change in pounds, as before.
--
-- Run in one transaction. The table is locked (ACCESS EXCLUSIVE) before the
-- checks and the lock is held through the teardown. Every reference to a 116
-- object is guarded and run through EXECUTE, so a second run is a no-op.
DO $$
DECLARE found boolean;
BEGIN
    EXECUTE 'LOCK TABLE actor_write_audit IN ACCESS EXCLUSIVE MODE';
    IF to_regclass('public.stock_counts') IS NOT NULL THEN
        EXECUTE 'LOCK TABLE stock_counts IN ACCESS EXCLUSIVE MODE';
        EXECUTE 'SELECT EXISTS (SELECT 1 FROM stock_counts)' INTO found;
        IF found THEN RAISE EXCEPTION '116 has counts on record; keep it'; END IF;
    END IF;
    IF EXISTS (SELECT 1 FROM transactions WHERE reason_code = 'stock_count') THEN
        RAISE EXCEPTION '116 has postings with its reason; keep it';
    END IF;
    IF EXISTS (SELECT 1 FROM actor_write_audit WHERE target_table = 'stock_counts') THEN
        RAISE EXCEPTION '116 has audit rows; keep it';
    END IF;
    DELETE FROM migration_markers WHERE name = '116_stock_counts';
    DELETE FROM correction_reasons WHERE code = 'stock_count';
    EXECUTE 'DROP TABLE IF EXISTS stock_counts';
    -- The actor_write_audit constraint keeps naming stock_counts: a wider check rejects nothing.
END $$;
