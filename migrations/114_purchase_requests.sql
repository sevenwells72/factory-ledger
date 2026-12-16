-- Purchase requests (owner decisions 2026-12-03 to 2026-12-15; procurement plan,
-- the part left out of pull requests 288 and 291). Apply as the app/table owner,
-- port 5432, in one transaction (ON_ERROR_STOP, BEGIN, SET LOCAL
-- lock_timeout='5s', SET LOCAL statement_timeout='60s', SET LOCAL
-- search_path=public, COMMIT). Needs 043 (supply_requests), 109 (notices) and
-- 111 (receive matching). STAGING FIRST; production only with Michael's approval.
--
-- What it does (the application switches on with the marker):
--   1. supply_requests becomes the purchase request list. A request now records
--      who entered it (the signed-in person), who orders it (Luz for routine
--      items, Michael for major purchases such as coconut), and its life:
--      open (not ordered yet) -> ordered (the order it was placed on, or a typed
--      note when the order is not in FL) or cancelled (who, when, why). It is
--      shown closed once the first delivery for its order is received after it
--      was ordered; the order itself stays open for the rest. The old
--      'done' status stays allowed for rows made before this migration.
--   2. duplicate_ack: what FL showed Arturo (open requests, orders on the way)
--      when he still added the request.
--   3. actor_write_audit may name supply_requests (who entered, ordered or
--      cancelled a request).
--   4. The marker. Before it, the Supplies tab's old request list works as today.
--
-- Safe to rerun. No top-level DROP statement. No ledger row (transactions,
-- transaction_lines, lots) is written.

DO $$ BEGIN
    IF to_regclass('public.supply_requests') IS NULL THEN
        RAISE EXCEPTION '114 needs migration 043 (supply_requests) first';
    END IF;
    IF NOT EXISTS (SELECT 1 FROM migration_markers WHERE name='109_person_notices') THEN
        RAISE EXCEPTION '114 needs migration 109 (notices) first';
    END IF;
    IF NOT EXISTS (SELECT 1 FROM migration_markers WHERE name='111_receive_po_matching') THEN
        RAISE EXCEPTION '114 needs migration 111 (receive matching) first';
    END IF;
END $$;

ALTER TABLE supply_requests ADD COLUMN IF NOT EXISTS requested_by_actor_id integer REFERENCES actors(id);
ALTER TABLE supply_requests ADD COLUMN IF NOT EXISTS orderer text;
ALTER TABLE supply_requests ADD COLUMN IF NOT EXISTS duplicate_ack jsonb;
ALTER TABLE supply_requests ADD COLUMN IF NOT EXISTS ordered_at timestamptz;
ALTER TABLE supply_requests ADD COLUMN IF NOT EXISTS ordered_by_actor_id integer REFERENCES actors(id);
ALTER TABLE supply_requests ADD COLUMN IF NOT EXISTS expected_receipt_id integer REFERENCES expected_receipts(id);
ALTER TABLE supply_requests ADD COLUMN IF NOT EXISTS ordered_note text;
ALTER TABLE supply_requests ADD COLUMN IF NOT EXISTS cancelled_at timestamptz;
ALTER TABLE supply_requests ADD COLUMN IF NOT EXISTS cancelled_by_actor_id integer REFERENCES actors(id);
ALTER TABLE supply_requests ADD COLUMN IF NOT EXISTS cancel_reason text;

DO $$ BEGIN
    -- Status: the old open/done plus ordered and cancelled.
    IF NOT EXISTS (SELECT 1 FROM pg_constraint WHERE conrelid='supply_requests'::regclass
                     AND conname='supply_requests_status_check'
                     AND pg_get_constraintdef(oid) LIKE '%ordered%') THEN
        ALTER TABLE supply_requests DROP CONSTRAINT IF EXISTS supply_requests_status_check;
        ALTER TABLE supply_requests ADD CONSTRAINT supply_requests_status_check
            CHECK (status IN ('open', 'done', 'ordered', 'cancelled'));
    END IF;
    IF NOT EXISTS (SELECT 1 FROM pg_constraint WHERE conrelid='supply_requests'::regclass
                     AND conname='supply_requests_orderer_check') THEN
        ALTER TABLE supply_requests ADD CONSTRAINT supply_requests_orderer_check
            CHECK (orderer IS NULL OR orderer IN ('Luz', 'Michael'));
    END IF;
    -- Ordered: when, by whom, and either the FL order or a typed note.
    IF NOT EXISTS (SELECT 1 FROM pg_constraint WHERE conrelid='supply_requests'::regclass
                     AND conname='supply_requests_ordered_check') THEN
        ALTER TABLE supply_requests ADD CONSTRAINT supply_requests_ordered_check
            CHECK ((status = 'ordered') = (ordered_at IS NOT NULL)
                   AND (status <> 'ordered' OR (ordered_by_actor_id IS NOT NULL
                        AND (expected_receipt_id IS NOT NULL OR btrim(coalesce(ordered_note, '')) <> ''))));
    END IF;
    -- Cancelled: when, by whom and why.
    IF NOT EXISTS (SELECT 1 FROM pg_constraint WHERE conrelid='supply_requests'::regclass
                     AND conname='supply_requests_cancelled_check') THEN
        ALTER TABLE supply_requests ADD CONSTRAINT supply_requests_cancelled_check
            CHECK ((status = 'cancelled') = (cancelled_at IS NOT NULL)
                   AND (status <> 'cancelled' OR (cancelled_by_actor_id IS NOT NULL
                        AND btrim(coalesce(cancel_reason, '')) <> '')));
    END IF;
END $$;

CREATE INDEX IF NOT EXISTS idx_supply_requests_order
    ON supply_requests (expected_receipt_id) WHERE expected_receipt_id IS NOT NULL;

-- Entering, ordering and cancelling are attributed to the named person.
DO $$ DECLARE definition text; BEGIN
    SELECT pg_get_constraintdef(oid) INTO definition FROM pg_constraint
      WHERE conrelid='actor_write_audit'::regclass AND conname='actor_write_audit_target_table_check';
    IF definition IS NULL THEN
        RAISE EXCEPTION 'actor_write_audit target table constraint is missing';
    END IF;
    IF position('supply_requests' in definition)=0 THEN
        ALTER TABLE actor_write_audit DROP CONSTRAINT actor_write_audit_target_table_check;
        EXECUTE 'ALTER TABLE actor_write_audit ADD CONSTRAINT actor_write_audit_target_table_check CHECK (('
            || substring(definition from 8 for length(definition)-8) || ') OR target_table = ''supply_requests'')';
    END IF;
END $$;

ALTER TABLE supply_requests ENABLE ROW LEVEL SECURITY;
REVOKE ALL ON supply_requests FROM PUBLIC;
DO $$ BEGIN
    IF EXISTS (SELECT 1 FROM pg_roles WHERE rolname='anon') THEN
        REVOKE ALL ON supply_requests FROM anon;
    END IF;
    IF EXISTS (SELECT 1 FROM pg_roles WHERE rolname='authenticated') THEN
        REVOKE ALL ON supply_requests FROM authenticated;
    END IF;
END $$;

INSERT INTO migration_markers(name) VALUES ('114_purchase_requests') ON CONFLICT (name) DO NOTHING;
