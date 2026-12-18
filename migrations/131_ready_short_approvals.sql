-- "Ready, short": the office chooses "ship as it is" (card B65).
-- Apply as the app/table owner, port 5432, in one transaction (ON_ERROR_STOP,
-- BEGIN, SET LOCAL lock_timeout='5s', SET LOCAL statement_timeout='60s',
-- SET LOCAL search_path=public, COMMIT).
-- STAGING FIRST; production only with Michael's approval for that step.
-- Needs 125 (pallet entry) and 130 (Ready from the pallets): the rule
-- switches on only when all three markers exist.
--
-- What it does (the application switches on with the marker):
--   1. order_short_approvals: one row when Luz or Michael chooses "ship as it
--      is" for an order that is Ready and going out short: which order, which
--      "going out short" confirmation it answers (at most one approval for a
--      confirmation), who, when and an optional note.
--      Rows are only added: changing or deleting one is refused by the
--      add-only guard of 039. A confirmation belongs to one exact comparison
--      of the pallets with the order, so when either changes the approval no
--      longer applies and a new confirmation needs a new approval.
--   2. actor_write_audit may name the table.
--   3. The marker.
--
-- An approval is only a record. It never ships, closes or changes an order
-- and never moves stock. Until it exists for a "Ready, short" order the
-- packing slip is not printed. Safe to rerun. No top-level DROP statement.
-- No ledger row (transactions, transaction_lines, lots) is written.

CREATE TABLE IF NOT EXISTS order_short_approvals (
    id                    bigint GENERATED ALWAYS AS IDENTITY PRIMARY KEY,
    sales_order_id        integer NOT NULL REFERENCES sales_orders(id),
    confirmation_id       bigint NOT NULL UNIQUE REFERENCES order_pallet_confirmations(id),
    approved_at           timestamptz NOT NULL DEFAULT clock_timestamp(),
    approved_by_actor_id  integer NOT NULL REFERENCES actors(id),
    note                  text CHECK (note IS NULL OR char_length(note) <= 500),
    client_request_id     text NOT NULL UNIQUE CHECK (char_length(client_request_id) BETWEEN 8 AND 100)
);
CREATE INDEX IF NOT EXISTS order_short_approvals_order_idx ON order_short_approvals(sales_order_id, id);

DO $$ BEGIN
    IF NOT EXISTS (SELECT 1 FROM pg_trigger WHERE tgrelid='order_short_approvals'::regclass
                     AND tgname='order_short_approvals_append_only') THEN
        CREATE TRIGGER order_short_approvals_append_only BEFORE UPDATE OR DELETE ON order_short_approvals
            FOR EACH ROW EXECUTE FUNCTION ledger_block_append_only_change();
    END IF;
END $$;

-- Who chose "ship as it is" is attributed in actor_write_audit.
DO $$ DECLARE definition text; BEGIN
    SELECT pg_get_constraintdef(oid) INTO definition FROM pg_constraint
      WHERE conrelid='actor_write_audit'::regclass AND conname='actor_write_audit_target_table_check';
    IF definition IS NULL THEN
        RAISE EXCEPTION 'actor_write_audit target table constraint is missing';
    END IF;
    IF position('''order_short_approvals''' in definition)=0 THEN
        ALTER TABLE actor_write_audit DROP CONSTRAINT actor_write_audit_target_table_check;
        EXECUTE 'ALTER TABLE actor_write_audit ADD CONSTRAINT actor_write_audit_target_table_check CHECK (('
            || substring(definition from 8 for length(definition)-8) || ') OR target_table = ''order_short_approvals'')';
    END IF;
END $$;

-- Only the server reads the table (108 closed the Data API; this keeps it closed).
DO $$ BEGIN
    ALTER TABLE order_short_approvals ENABLE ROW LEVEL SECURITY;
    REVOKE ALL ON order_short_approvals FROM PUBLIC;
    IF EXISTS (SELECT 1 FROM pg_roles WHERE rolname='anon') THEN
        REVOKE ALL ON order_short_approvals FROM anon;
    END IF;
    IF EXISTS (SELECT 1 FROM pg_roles WHERE rolname='authenticated') THEN
        REVOKE ALL ON order_short_approvals FROM authenticated;
    END IF;
END $$;

INSERT INTO migration_markers(name) VALUES ('131_ready_short_approvals') ON CONFLICT (name) DO NOTHING;
