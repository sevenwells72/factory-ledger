-- Wrong-lot corrections: both lots in one entry, and the batch or shipment that
-- was recorded wrong (Michael, 2026-12-16).
-- Apply as the app/table owner, port 5432, in one transaction (ON_ERROR_STOP,
-- BEGIN, SET LOCAL lock_timeout='5s', SET LOCAL statement_timeout='60s',
-- SET LOCAL search_path=public, COMMIT). Needs 096 and 109.
-- STAGING FIRST; production only with Michael's approval for that step.
-- Independent of 098 (retired December 16, 2026): it does not need 098, switch it
-- on, or read its tables.
--
-- What it does (the application switches on with the marker):
--   1. wrong_lot_corrections: one row for each posted "Wrong lot used" adjustment.
--      It names the product, the pounds and, when known, the lot that was recorded
--      wrongly (it gets the pounds back), the lot that was really used (it gives
--      them) and the Make, Pack or Ship that was recorded wrong. Recall searches
--      read the two lots from the CURRENT posted lines of the entry, so a void or a
--      lot merge is followed; this row keeps what was entered.
--      second_transaction_id is only for an older correction that was entered as
--      two adjustments. The application never fills it.
--   2. exceptions gains kind WRONG_LOT_REVIEW (the review list): the other lot or
--      the batch is unknown, the two lots differ in Regular, Yoshon or kosher
--      status, or the entry that was corrected was voided later.
--   3. The marker.
--
-- Safe to rerun. No top-level DROP statement. No ledger row (transactions,
-- transaction_lines, lots) is written, and no earlier correction is linked.

DO $$ BEGIN
    IF NOT EXISTS (SELECT 1 FROM migration_markers WHERE name='096_adjust_destinations') THEN
        RAISE EXCEPTION '118 needs migration 096 (reasons for removing stock) first';
    END IF;
    IF NOT EXISTS (SELECT 1 FROM migration_markers WHERE name='109_person_notices') THEN
        RAISE EXCEPTION '118 needs migration 109 (notices for each person) first';
    END IF;
END $$;

CREATE TABLE IF NOT EXISTS wrong_lot_corrections (
    transaction_id         integer PRIMARY KEY REFERENCES transactions(id),
    second_transaction_id  integer UNIQUE REFERENCES transactions(id),
    product_id             integer NOT NULL REFERENCES products(id),
    recorded_lot_id        integer REFERENCES lots(id),
    used_lot_id            integer REFERENCES lots(id),
    quantity_lb            numeric(14,4) NOT NULL CHECK (quantity_lb > 0),
    entry_transaction_id   integer REFERENCES transactions(id),
    status_differs         boolean NOT NULL DEFAULT false,
    created_at             timestamptz NOT NULL DEFAULT clock_timestamp(),
    CONSTRAINT wrong_lot_corrections_lot_check
        CHECK (recorded_lot_id IS NOT NULL OR used_lot_id IS NOT NULL),
    CONSTRAINT wrong_lot_corrections_two_lots_check
        CHECK (recorded_lot_id IS DISTINCT FROM used_lot_id),
    CONSTRAINT wrong_lot_corrections_second_check
        CHECK (second_transaction_id IS DISTINCT FROM transaction_id)
);
CREATE INDEX IF NOT EXISTS wrong_lot_corrections_entry_idx ON wrong_lot_corrections(entry_transaction_id);
CREATE INDEX IF NOT EXISTS wrong_lot_corrections_product_idx ON wrong_lot_corrections(product_id, created_at);

DO $$ DECLARE definition text; BEGIN
    SELECT pg_get_constraintdef(oid) INTO definition FROM pg_constraint
      WHERE conrelid='exceptions'::regclass AND conname='exceptions_kind_check';
    IF definition IS NULL THEN
        RAISE EXCEPTION 'exceptions kind constraint is missing';
    END IF;
    IF position('WRONG_LOT_REVIEW' in definition)=0 THEN
        ALTER TABLE exceptions DROP CONSTRAINT exceptions_kind_check;
        EXECUTE 'ALTER TABLE exceptions ADD CONSTRAINT exceptions_kind_check CHECK (('
            || substring(definition from 8 for length(definition)-8) || ') OR kind = ''WRONG_LOT_REVIEW'')';
    END IF;
END $$;
-- At most one open review item for a correction.
CREATE UNIQUE INDEX IF NOT EXISTS exceptions_one_open_wrong_lot_idx
    ON exceptions (transaction_id) WHERE kind = 'WRONG_LOT_REVIEW' AND status IN ('open','escalated');

-- Only the server reads the table (108 closed the Data API; this keeps it closed).
ALTER TABLE wrong_lot_corrections ENABLE ROW LEVEL SECURITY;
REVOKE ALL ON wrong_lot_corrections FROM PUBLIC;
DO $$ BEGIN
    IF EXISTS (SELECT 1 FROM pg_roles WHERE rolname='anon') THEN
        REVOKE ALL ON wrong_lot_corrections FROM anon;
    END IF;
    IF EXISTS (SELECT 1 FROM pg_roles WHERE rolname='authenticated') THEN
        REVOKE ALL ON wrong_lot_corrections FROM authenticated;
    END IF;
END $$;

INSERT INTO migration_markers(name) VALUES ('118_wrong_lot_corrections') ON CONFLICT (name) DO NOTHING;
