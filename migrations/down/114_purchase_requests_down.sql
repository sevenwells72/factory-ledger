-- Reverts 114. Refuses once any purchase request was entered, linked or
-- cancelled under it: those are records of what the floor asked for. Without
-- 114 the old supply-request queue of 043 works again exactly as before.
--
-- Run in one transaction. supply_requests and actor_write_audit are locked
-- (ACCESS EXCLUSIVE) before the checks and the locks are held through the
-- teardown, so a request being saved at the same moment either commits first
-- (and the check refuses) or waits. Every reference to a 114 object is guarded
-- and run through EXECUTE, so a second run is a no-op. No top-level DROP statement.
DO $$
DECLARE
    has_cols boolean := EXISTS (SELECT 1 FROM information_schema.columns WHERE table_schema = 'public'
                                  AND table_name = 'supply_requests' AND column_name = 'requested_by_actor_id');
    found    boolean;
BEGIN
    EXECUTE 'LOCK TABLE supply_requests IN ACCESS EXCLUSIVE MODE';
    EXECUTE 'LOCK TABLE actor_write_audit IN ACCESS EXCLUSIVE MODE';
    IF has_cols THEN
        EXECUTE $q$SELECT EXISTS (SELECT 1 FROM supply_requests
                   WHERE requested_by_actor_id IS NOT NULL OR order_id IS NOT NULL
                      OR cancelled_at IS NOT NULL OR status = 'cancelled')$q$ INTO found;
        IF found THEN RAISE EXCEPTION '114 has purchase requests on record; keep it'; END IF;
    END IF;
    IF EXISTS (SELECT 1 FROM actor_write_audit WHERE target_table = 'supply_requests') THEN
        RAISE EXCEPTION '114 has purchase-request audit rows; keep it';
    END IF;

    DELETE FROM migration_markers WHERE name = '114_purchase_requests';
    EXECUTE 'DROP INDEX IF EXISTS supply_requests_client_request_idx';
    EXECUTE 'DROP INDEX IF EXISTS supply_requests_open_product_idx';
    EXECUTE 'ALTER TABLE supply_requests DROP CONSTRAINT IF EXISTS supply_requests_cancelled_check';
    EXECUTE 'ALTER TABLE supply_requests DROP CONSTRAINT IF EXISTS supply_requests_link_check';
    EXECUTE 'ALTER TABLE supply_requests DROP CONSTRAINT IF EXISTS supply_requests_client_request_id_check';
    EXECUTE 'ALTER TABLE supply_requests DROP CONSTRAINT IF EXISTS supply_requests_status_check';
    EXECUTE $q$ALTER TABLE supply_requests ADD CONSTRAINT supply_requests_status_check
             CHECK (status IN ('open', 'done'))$q$;
    EXECUTE 'ALTER TABLE supply_requests DROP COLUMN IF EXISTS requested_by_actor_id';
    EXECUTE 'ALTER TABLE supply_requests DROP COLUMN IF EXISTS client_request_id';
    EXECUTE 'ALTER TABLE supply_requests DROP COLUMN IF EXISTS order_id';
    EXECUTE 'ALTER TABLE supply_requests DROP COLUMN IF EXISTS linked_by_actor_id';
    EXECUTE 'ALTER TABLE supply_requests DROP COLUMN IF EXISTS linked_at';
    EXECUTE 'ALTER TABLE supply_requests DROP COLUMN IF EXISTS link_note';
    EXECUTE 'ALTER TABLE supply_requests DROP COLUMN IF EXISTS cancelled_at';
    EXECUTE 'ALTER TABLE supply_requests DROP COLUMN IF EXISTS cancelled_by_actor_id';
    EXECUTE 'ALTER TABLE supply_requests DROP COLUMN IF EXISTS cancel_reason';
    -- The actor_write_audit constraint keeps naming supply_requests: a wider check rejects nothing.
END $$;
