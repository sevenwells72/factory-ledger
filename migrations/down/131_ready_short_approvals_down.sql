-- Reverts 131. Refuses once any "ship as it is" is on record. Run in one
-- transaction, before the way back of 125 (the table points at 125's
-- confirmations). The table is locked before the checks, so a choice being
-- saved at the same moment either commits first (and the check refuses) or
-- waits. A second run is a no-op. No top-level DROP statement.
-- Lock order: order_short_approvals first and actor_write_audit last, the order
-- in which a choice is saved (its own row, then the audit row). The other way
-- round could deadlock with a save in flight and abort it.
DO $$ DECLARE found boolean; BEGIN
    IF to_regclass('public.order_short_approvals') IS NOT NULL THEN
        EXECUTE 'LOCK TABLE order_short_approvals IN ACCESS EXCLUSIVE MODE';
    END IF;
    EXECUTE 'LOCK TABLE actor_write_audit IN ACCESS EXCLUSIVE MODE';
    IF to_regclass('public.order_short_approvals') IS NOT NULL THEN
        EXECUTE 'SELECT EXISTS (SELECT 1 FROM order_short_approvals)' INTO found;
        IF found THEN RAISE EXCEPTION '131 has "ship as it is" choices on record; keep it'; END IF;
    END IF;
    IF EXISTS (SELECT 1 FROM actor_write_audit WHERE target_table = 'order_short_approvals') THEN
        RAISE EXCEPTION '131 has audit rows; keep it';
    END IF;
    DELETE FROM migration_markers WHERE name='131_ready_short_approvals';
    EXECUTE 'DROP TABLE IF EXISTS order_short_approvals';
    -- The actor_write_audit constraint keeps naming the table: a wider check rejects nothing.
END $$;
