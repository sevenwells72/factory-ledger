-- Reverts 117. Refuses once any answer is on record. Run in one transaction.
-- The tables are locked before the checks, so an answer being saved at the same
-- moment either commits first (and the check refuses) or waits. A second run is
-- a no-op. No top-level DROP statement.
DO $$ DECLARE found boolean; BEGIN
    EXECUTE 'LOCK TABLE actor_write_audit IN ACCESS EXCLUSIVE MODE';
    IF to_regclass('public.ready_order_checks') IS NOT NULL THEN
        EXECUTE 'LOCK TABLE ready_order_checks IN ACCESS EXCLUSIVE MODE';
        EXECUTE 'SELECT EXISTS (SELECT 1 FROM ready_order_checks)' INTO found;
        IF found THEN RAISE EXCEPTION '117 has ready-order checks on record; keep it'; END IF;
    END IF;
    IF EXISTS (SELECT 1 FROM actor_write_audit WHERE target_table='ready_order_checks') THEN
        RAISE EXCEPTION '117 has audit rows; keep it';
    END IF;
    DELETE FROM migration_markers WHERE name='117_ready_order_checks';
    EXECUTE 'DROP TABLE IF EXISTS ready_order_checks';
    -- The actor_write_audit constraint keeps naming the table: a wider check rejects nothing.
END $$;
