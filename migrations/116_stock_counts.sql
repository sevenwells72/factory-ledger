-- Counts entered as counted (build queue 9, B30 and B58; card 03.3). Owner
-- decisions 2026-12-03 and 2026-12-16. Apply as the app/table owner, port 5432,
-- in one transaction (ON_ERROR_STOP, BEGIN, SET LOCAL lock_timeout='5s',
-- SET LOCAL statement_timeout='60s', SET LOCAL search_path=public, COMMIT).
-- Needs 096 (reasons for removing stock).
-- STAGING FIRST; production only with Michael's approval for that step.
--
-- What it does (the application switches on with the marker):
--   1. stock_counts: one row for each counted lot: the amount on the books, the
--      amount counted, the difference, who, when, the reason in the person's own
--      words, and who reviewed it. A count with a difference points at the
--      posting that corrected the stock; a count that matched has no posting.
--   2. A reason code "stock_count" for those postings. It is used only when a
--      counted amount was entered; nobody can pick it from the list.
--   3. actor_write_audit may name stock_counts (who recorded a matching count,
--      who marked a difference as reviewed).
--   4. The marker.
--
-- Safe to rerun. No top-level DROP statement. No ledger row (transactions,
-- transaction_lines, lots) is written, and no earlier correction is copied in.

DO $$ BEGIN
    IF NOT EXISTS (SELECT 1 FROM migration_markers WHERE name='096_adjust_destinations') THEN
        RAISE EXCEPTION '116 needs migration 096 (reasons for removing stock) first';
    END IF;
END $$;

CREATE TABLE IF NOT EXISTS stock_counts (
    id                    bigint GENERATED ALWAYS AS IDENTITY PRIMARY KEY,
    product_id            integer NOT NULL REFERENCES products(id),
    lot_id                integer NOT NULL REFERENCES lots(id),
    transaction_id        integer UNIQUE REFERENCES transactions(id),
    counted_at            timestamptz NOT NULL,
    entered_at            timestamptz NOT NULL DEFAULT clock_timestamp(),
    expected_lb           numeric(14,4) NOT NULL,
    counted_lb            numeric(14,4) NOT NULL CHECK (counted_lb >= 0),
    difference_lb         numeric(14,4) GENERATED ALWAYS AS (counted_lb - expected_lb) STORED,
    reason                text CHECK (reason IS NULL OR char_length(reason) <= 4000),
    entered_by_actor_id   integer REFERENCES actors(id),
    client_request_id     text UNIQUE CHECK (client_request_id IS NULL OR char_length(client_request_id) BETWEEN 8 AND 100),
    reviewed_at           timestamptz,
    reviewed_by_actor_id  integer REFERENCES actors(id),
    review_note           text CHECK (review_note IS NULL OR char_length(review_note) <= 1000),
    -- Without a posting the count matched the books: FL changed nothing.
    CONSTRAINT stock_counts_match_check CHECK (transaction_id IS NOT NULL OR abs(counted_lb - expected_lb) < 0.01),
    CONSTRAINT stock_counts_review_check CHECK ((reviewed_at IS NULL) = (reviewed_by_actor_id IS NULL)
                                                AND (reviewed_at IS NOT NULL OR review_note IS NULL))
);
CREATE INDEX IF NOT EXISTS stock_counts_product_idx ON stock_counts(product_id, counted_at);
CREATE INDEX IF NOT EXISTS stock_counts_lot_idx ON stock_counts(lot_id);

INSERT INTO correction_reasons
    (code, label_en, label_es, applies_to, adjust_sign, note_required, sort_order,
     removal_allowed, removal_destination, sales_order_required)
VALUES ('stock_count', 'Counted amount entered', 'Cantidad contada registrada',
        ARRAY['adjust'], 'any', true, 160, true, false, false)
ON CONFLICT (code) DO NOTHING;

-- Who recorded a matching count or reviewed a difference is attributed in actor_write_audit.
DO $$ DECLARE definition text; BEGIN
    SELECT pg_get_constraintdef(oid) INTO definition FROM pg_constraint
      WHERE conrelid='actor_write_audit'::regclass AND conname='actor_write_audit_target_table_check';
    IF definition IS NULL THEN
        RAISE EXCEPTION 'actor_write_audit target table constraint is missing';
    END IF;
    IF position('stock_counts' in definition)=0 THEN
        ALTER TABLE actor_write_audit DROP CONSTRAINT actor_write_audit_target_table_check;
        EXECUTE 'ALTER TABLE actor_write_audit ADD CONSTRAINT actor_write_audit_target_table_check CHECK (('
            || substring(definition from 8 for length(definition)-8) || ') OR target_table = ''stock_counts'')';
    END IF;
END $$;

-- Only the server reads the table (108 closed the Data API; this keeps it closed).
ALTER TABLE stock_counts ENABLE ROW LEVEL SECURITY;
REVOKE ALL ON stock_counts FROM PUBLIC;
DO $$ BEGIN
    IF EXISTS (SELECT 1 FROM pg_roles WHERE rolname='anon') THEN
        REVOKE ALL ON stock_counts FROM anon;
    END IF;
    IF EXISTS (SELECT 1 FROM pg_roles WHERE rolname='authenticated') THEN
        REVOKE ALL ON stock_counts FROM authenticated;
    END IF;
END $$;

INSERT INTO migration_markers(name) VALUES ('116_stock_counts') ON CONFLICT (name) DO NOTHING;
