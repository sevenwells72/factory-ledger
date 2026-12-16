-- Reverts 114. Refuses once any request was entered, ordered or cancelled under
-- it (requested_by_actor_id, ordered or cancelled set): those are records of who
-- asked for what. Without 114 the Supplies tab's old open/done list works again.
--
-- Run in one transaction. supply_requests is locked (ACCESS EXCLUSIVE) BEFORE
-- the checks and the lock is held through the teardown, so a request being
-- saved at the same moment either commits first (and the check refuses) or
-- waits for the rollback. Every reference to a 114 object is guarded and run
-- through EXECUTE, so a second run after a finished rollback is a no-op.
-- No top-level DROP statement.
DO $$
DECLARE
    has_cols boolean := EXISTS (SELECT 1 FROM information_schema.columns WHERE table_schema = 'public'
                                  AND table_name = 'supply_requests' AND column_name = 'requested_by_actor_id');
    found    boolean;
BEGIN
    EXECUTE 'LOCK TABLE supply_requests IN ACCESS EXCLUSIVE MODE';
    IF has_cols THEN
        EXECUTE $q$SELECT EXISTS (SELECT 1 FROM supply_requests
                                  WHERE requested_by_actor_id IS NOT NULL OR orderer IS NOT NULL
                                     OR status IN ('ordered', 'cancelled'))$q$ INTO found;
        IF found THEN RAISE EXCEPTION '114 has purchase requests on record; keep it'; END IF;
    END IF;

    DELETE FROM migration_markers WHERE name = '114_purchase_requests';
    EXECUTE 'DROP INDEX IF EXISTS idx_supply_requests_order';
    EXECUTE 'ALTER TABLE supply_requests DROP CONSTRAINT IF EXISTS supply_requests_cancelled_check';
    EXECUTE 'ALTER TABLE supply_requests DROP CONSTRAINT IF EXISTS supply_requests_ordered_check';
    EXECUTE 'ALTER TABLE supply_requests DROP CONSTRAINT IF EXISTS supply_requests_orderer_check';
    EXECUTE 'ALTER TABLE supply_requests DROP CONSTRAINT IF EXISTS supply_requests_status_check';
    EXECUTE $q$ALTER TABLE supply_requests ADD CONSTRAINT supply_requests_status_check
                 CHECK (status IN ('open', 'done'))$q$;
    EXECUTE 'ALTER TABLE supply_requests DROP COLUMN IF EXISTS cancel_reason';
    EXECUTE 'ALTER TABLE supply_requests DROP COLUMN IF EXISTS cancelled_by_actor_id';
    EXECUTE 'ALTER TABLE supply_requests DROP COLUMN IF EXISTS cancelled_at';
    EXECUTE 'ALTER TABLE supply_requests DROP COLUMN IF EXISTS ordered_note';
    EXECUTE 'ALTER TABLE supply_requests DROP COLUMN IF EXISTS expected_receipt_id';
    EXECUTE 'ALTER TABLE supply_requests DROP COLUMN IF EXISTS ordered_by_actor_id';
    EXECUTE 'ALTER TABLE supply_requests DROP COLUMN IF EXISTS ordered_at';
    EXECUTE 'ALTER TABLE supply_requests DROP COLUMN IF EXISTS duplicate_ack';
    EXECUTE 'ALTER TABLE supply_requests DROP COLUMN IF EXISTS orderer';
    EXECUTE 'ALTER TABLE supply_requests DROP COLUMN IF EXISTS requested_by_actor_id';
END $$;
