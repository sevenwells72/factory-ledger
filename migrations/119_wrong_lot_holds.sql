-- Holds after a wrong-lot correction (Michael, 2026-12-16).
-- Apply as the app/table owner, port 5432, in one transaction (ON_ERROR_STOP,
-- BEGIN, SET LOCAL lock_timeout='5s', SET LOCAL statement_timeout='60s',
-- SET LOCAL search_path=public, COMMIT). Requires 105, 106, 112, 113 and 118.
-- STAGING FIRST; production only with Michael's approval for that step.
--
-- What it does:
--   1. lot_holds may carry a third reason, WRONG_LOT_CORRECTION: a correction
--      says a Sunshine, Setton Farms or extra-kosher batch used, or may have
--      used, oats that are not marked Yoshon. One root row per batch; every lot
--      made or packed from it gets a row under that root.
--   2. exceptions gains kind WRONG_LOT_HOLD: one item per held batch on Michael's
--      review list. Resolving it as 'released' releases that batch everywhere.
--   3. wrong_lot_hold_checks: one row per correction saying what the hold check
--      found, so a check that failed or never ran is found and tried again, and
--      an email that could not be recorded is recorded later.
--   4. A notice may have 100,000 characters instead of 8,000, so the one email
--      about a correction can list every shipment.
--   5. The marker. Until it exists no correction places a hold.
--
-- Nothing is held when this runs: only corrections recorded after the marker are
-- checked. No ledger row (transactions, transaction_lines) is read or written.
-- Safe to rerun: guarded DDL / IF NOT EXISTS / ON CONFLICT DO NOTHING.

DO $$ DECLARE needed text; BEGIN
    FOREACH needed IN ARRAY ARRAY['105_lot_holds', '106_yashan_seasons', '112_lot_rehold', '113_owner_press_choice',
                                  '118_wrong_lot_corrections'] LOOP
        IF NOT EXISTS (SELECT 1 FROM migration_markers WHERE name = needed) THEN
            RAISE EXCEPTION '119 needs migration % first', needed;
        END IF;
    END LOOP;
END $$;

-- 1. A third hold reason -----------------------------------------------------------
DO $$ DECLARE name text; BEGIN
    SELECT c.conname INTO name FROM pg_constraint c
      WHERE c.conrelid = 'lot_holds'::regclass AND c.contype = 'c'
        AND pg_get_constraintdef(c.oid) LIKE '%reason_code%'
        AND pg_get_constraintdef(c.oid) NOT LIKE '%WRONG_LOT_CORRECTION%';
    IF name IS NOT NULL THEN
        EXECUTE format('ALTER TABLE lot_holds DROP CONSTRAINT %I', name);
    END IF;
    IF NOT EXISTS (SELECT 1 FROM pg_constraint WHERE conrelid = 'lot_holds'::regclass
                     AND conname = 'lot_holds_reason_code_check') THEN
        ALTER TABLE lot_holds ADD CONSTRAINT lot_holds_reason_code_check
            CHECK (reason_code IN ('KOSHER_OATS_NOT_YASHAN', 'OWNER_REHOLD', 'WRONG_LOT_CORRECTION'));
    END IF;
END $$;

-- 2. Owner review list ------------------------------------------------------------
DO $$ DECLARE definition text; BEGIN
    SELECT pg_get_constraintdef(oid) INTO definition FROM pg_constraint
      WHERE conrelid='exceptions'::regclass AND conname='exceptions_kind_check';
    IF definition IS NULL THEN
        RAISE EXCEPTION 'exceptions kind constraint is missing';
    END IF;
    IF position('WRONG_LOT_HOLD' in definition)=0 THEN
        ALTER TABLE exceptions DROP CONSTRAINT exceptions_kind_check;
        EXECUTE 'ALTER TABLE exceptions ADD CONSTRAINT exceptions_kind_check CHECK (('
            || substring(definition from 8 for length(definition)-8) || ') OR kind = ''WRONG_LOT_HOLD'')';
    END IF;
END $$;
CREATE UNIQUE INDEX IF NOT EXISTS exceptions_one_wrong_lot_hold_idx
    ON exceptions (((detail->>'hold_id')::bigint)) WHERE kind = 'WRONG_LOT_HOLD';

-- 3. What the hold check found for each correction -------------------------------
CREATE TABLE IF NOT EXISTS wrong_lot_hold_checks (
    transaction_id  integer PRIMARY KEY REFERENCES wrong_lot_corrections(transaction_id),
    -- none: nothing to hold. held: holds placed. reported: nothing left to hold, shipments
    -- listed for Michael. failed: the holds could not be saved yet; it is tried again.
    outcome         text NOT NULL CHECK (outcome IN ('none', 'held', 'reported', 'failed')),
    detail          jsonb NOT NULL DEFAULT '{}'::jsonb CHECK (jsonb_typeof(detail) = 'object'),
    told            boolean NOT NULL DEFAULT false,     -- Michael's notice is recorded (or none is needed)
    failed_at       timestamptz,                        -- the first failure, kept after a later success
    checked_at      timestamptz NOT NULL DEFAULT clock_timestamp()
);
CREATE INDEX IF NOT EXISTS wrong_lot_hold_checks_open_idx
    ON wrong_lot_hold_checks (transaction_id) WHERE outcome = 'failed' OR NOT told;

ALTER TABLE wrong_lot_hold_checks ENABLE ROW LEVEL SECURITY;
REVOKE ALL ON wrong_lot_hold_checks FROM PUBLIC;
DO $$ BEGIN
    IF EXISTS (SELECT 1 FROM pg_roles WHERE rolname='anon') THEN
        REVOKE ALL ON wrong_lot_hold_checks FROM anon;
    END IF;
    IF EXISTS (SELECT 1 FROM pg_roles WHERE rolname='authenticated') THEN
        REVOKE ALL ON wrong_lot_hold_checks FROM authenticated;
    END IF;
END $$;

-- 4. One email that lists every shipment ------------------------------------------
-- A notice may be longer than 8,000 characters (checked without rewriting the table).
DO $$ DECLARE c record; BEGIN
    FOR c IN SELECT conname, pg_get_constraintdef(oid) AS def FROM pg_constraint
             WHERE conrelid='notices'::regclass AND contype='c' AND pg_get_constraintdef(oid) LIKE '%char_length(body%<= 8000%' LOOP
        EXECUTE format('ALTER TABLE notices DROP CONSTRAINT %I', c.conname);
        EXECUTE format('ALTER TABLE notices ADD CONSTRAINT %I %s', c.conname, replace(c.def, '8000', '100000'));
    END LOOP;
END $$;

-- 5. Marker -----------------------------------------------------------------------
INSERT INTO migration_markers(name) VALUES ('119_wrong_lot_holds') ON CONFLICT (name) DO NOTHING;
