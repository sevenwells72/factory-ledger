-- Purchase requests (procurement/receiving plan, the part left out of pull
-- requests 288 and 291). Owner decisions 2026-12-03, 2026-12-10, 2026-12-11,
-- 2026-12-14 and 2026-12-16. Apply as the app/table owner, port 5432, in one
-- transaction (ON_ERROR_STOP, BEGIN, SET LOCAL lock_timeout='5s', SET LOCAL
-- statement_timeout='60s', SET LOCAL search_path=public, COMMIT).
-- Needs 043 (supply_requests), 109 (notices) and 111 (receive matching).
-- STAGING FIRST; production only with Michael's approval for that step.
--
-- What it does (the application switches on with the marker):
--   1. The supply-request queue of migration 043 (never used in production)
--      becomes the purchase-request list. Each new request records the person
--      who entered it (Arturo), an optional quantity and note, and a key the
--      form sends so a double tap saves one request, not two.
--   2. A request is "ordered" once an order for its item is placed after it,
--      or once Luz or Michael link it to an order already on the way (who and
--      when are kept). It closes at the first delivery of that order; the
--      order itself stays open for the rest. Both are worked out from the
--      orders and deliveries when read, so a voided delivery or a cancelled
--      order puts the request back where it was.
--   3. A request can be cancelled with a typed reason (who and when are kept).
--   4. actor_write_audit may name supply_requests (who entered, linked or
--      cancelled a request).
--   5. The marker. Before it, /supply-requests works as today; after it, that
--      old route answers that the list moved to Purchase requests, and only
--      Arturo, Luz and Michael can see the list.
--
-- Safe to rerun. No top-level DROP statement. No ledger row (transactions,
-- transaction_lines, lots) is written, and no existing request is changed.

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
ALTER TABLE supply_requests ADD COLUMN IF NOT EXISTS client_request_id text;
-- Luz or Michael say which order already on the way covers this request.
ALTER TABLE supply_requests ADD COLUMN IF NOT EXISTS order_id integer REFERENCES expected_receipts(id);
ALTER TABLE supply_requests ADD COLUMN IF NOT EXISTS linked_by_actor_id integer REFERENCES actors(id);
ALTER TABLE supply_requests ADD COLUMN IF NOT EXISTS linked_at timestamptz;
ALTER TABLE supply_requests ADD COLUMN IF NOT EXISTS link_note text;
ALTER TABLE supply_requests ADD COLUMN IF NOT EXISTS cancelled_at timestamptz;
ALTER TABLE supply_requests ADD COLUMN IF NOT EXISTS cancelled_by_actor_id integer REFERENCES actors(id);
ALTER TABLE supply_requests ADD COLUMN IF NOT EXISTS cancel_reason text;

DO $$ BEGIN
    -- open | done (043, kept for older rows) | cancelled
    IF NOT EXISTS (SELECT 1 FROM pg_constraint WHERE conrelid='supply_requests'::regclass
                     AND conname='supply_requests_status_check'
                     AND position('cancelled' in pg_get_constraintdef(oid)) > 0) THEN
        ALTER TABLE supply_requests DROP CONSTRAINT IF EXISTS supply_requests_status_check;
        ALTER TABLE supply_requests ADD CONSTRAINT supply_requests_status_check
            CHECK (status IN ('open', 'done', 'cancelled'));
    END IF;
    IF NOT EXISTS (SELECT 1 FROM pg_constraint WHERE conrelid='supply_requests'::regclass
                     AND conname='supply_requests_cancelled_check') THEN
        ALTER TABLE supply_requests ADD CONSTRAINT supply_requests_cancelled_check
            CHECK ((status = 'cancelled') = (cancelled_at IS NOT NULL)
                   AND (cancelled_at IS NULL OR (cancelled_by_actor_id IS NOT NULL
                                                 AND char_length(btrim(coalesce(cancel_reason, ''))) BETWEEN 5 AND 1000)));
    END IF;
    IF NOT EXISTS (SELECT 1 FROM pg_constraint WHERE conrelid='supply_requests'::regclass
                     AND conname='supply_requests_link_check') THEN
        ALTER TABLE supply_requests ADD CONSTRAINT supply_requests_link_check
            CHECK ((order_id IS NULL) = (linked_at IS NULL) AND (order_id IS NULL) = (linked_by_actor_id IS NULL)
                   AND (link_note IS NULL OR char_length(link_note) <= 1000));
    END IF;
    IF NOT EXISTS (SELECT 1 FROM pg_constraint WHERE conrelid='supply_requests'::regclass
                     AND conname='supply_requests_client_request_id_check') THEN
        ALTER TABLE supply_requests ADD CONSTRAINT supply_requests_client_request_id_check
            CHECK (client_request_id IS NULL OR char_length(client_request_id) BETWEEN 8 AND 100);
    END IF;
END $$;

CREATE UNIQUE INDEX IF NOT EXISTS supply_requests_client_request_idx
    ON supply_requests(client_request_id) WHERE client_request_id IS NOT NULL;
CREATE INDEX IF NOT EXISTS supply_requests_open_product_idx
    ON supply_requests(product_id) WHERE status = 'open';

-- Who entered, linked or cancelled a request is attributed in actor_write_audit.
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

-- Only the server reads the list (108 closed the Data API; this keeps it closed).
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
