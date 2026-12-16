-- End-of-day check of the Ready orders (build queue 10, B71; audit A7-06.2-08).
-- Owner decisions 2026-12-03 and 2026-12-16. Apply as the app/table owner, port
-- 5432, in one transaction (ON_ERROR_STOP, BEGIN, SET LOCAL lock_timeout='5s',
-- SET LOCAL statement_timeout='60s', SET LOCAL search_path=public, COMMIT).
-- STAGING FIRST; production only with Michael's approval for that step.
--
-- What it does (the application switches on with the marker):
--   1. ready_order_checks: one row for each answer: which order, which New York
--      day, "still in the ready area" or "shipped", who and when. Answers are
--      only added; a later answer on the same day replaces the earlier one on
--      the screen and both stay on record.
--      Changing or deleting an answer is refused by the add-only guard of 039.
--   2. actor_write_audit may name ready_order_checks.
--   3. The marker.
--
-- An answer is only a record. It never ships, closes or changes an order and
-- never moves stock. Safe to rerun. No top-level DROP statement. No ledger row
-- (transactions, transaction_lines, lots) is written.

CREATE TABLE IF NOT EXISTS ready_order_checks (
    id                    bigint GENERATED ALWAYS AS IDENTITY PRIMARY KEY,
    sales_order_id        integer NOT NULL REFERENCES sales_orders(id),
    checked_on            date NOT NULL,
    answer                text NOT NULL CHECK (answer IN ('in_ready_area', 'shipped')),
    checked_at            timestamptz NOT NULL DEFAULT clock_timestamp(),
    checked_by_actor_id   integer NOT NULL REFERENCES actors(id),
    client_request_id     text NOT NULL UNIQUE CHECK (char_length(client_request_id) BETWEEN 8 AND 100)
);
CREATE INDEX IF NOT EXISTS ready_order_checks_day_idx ON ready_order_checks(checked_on, sales_order_id, id);

DO $$ BEGIN
    IF NOT EXISTS (SELECT 1 FROM pg_trigger WHERE tgrelid='ready_order_checks'::regclass
                     AND tgname='ready_order_checks_append_only') THEN
        CREATE TRIGGER ready_order_checks_append_only BEFORE UPDATE OR DELETE ON ready_order_checks
            FOR EACH ROW EXECUTE FUNCTION ledger_block_append_only_change();
    END IF;
END $$;

-- Who answered is attributed in actor_write_audit.
DO $$ DECLARE definition text; BEGIN
    SELECT pg_get_constraintdef(oid) INTO definition FROM pg_constraint
      WHERE conrelid='actor_write_audit'::regclass AND conname='actor_write_audit_target_table_check';
    IF definition IS NULL THEN
        RAISE EXCEPTION 'actor_write_audit target table constraint is missing';
    END IF;
    IF position('ready_order_checks' in definition)=0 THEN
        ALTER TABLE actor_write_audit DROP CONSTRAINT actor_write_audit_target_table_check;
        EXECUTE 'ALTER TABLE actor_write_audit ADD CONSTRAINT actor_write_audit_target_table_check CHECK (('
            || substring(definition from 8 for length(definition)-8) || ') OR target_table = ''ready_order_checks'')';
    END IF;
END $$;

-- Only the server reads the table (108 closed the Data API; this keeps it closed).
ALTER TABLE ready_order_checks ENABLE ROW LEVEL SECURITY;
REVOKE ALL ON ready_order_checks FROM PUBLIC;
DO $$ BEGIN
    IF EXISTS (SELECT 1 FROM pg_roles WHERE rolname='anon') THEN
        REVOKE ALL ON ready_order_checks FROM anon;
    END IF;
    IF EXISTS (SELECT 1 FROM pg_roles WHERE rolname='authenticated') THEN
        REVOKE ALL ON ready_order_checks FROM authenticated;
    END IF;
END $$;

INSERT INTO migration_markers(name) VALUES ('117_ready_order_checks') ON CONFLICT (name) DO NOTHING;
