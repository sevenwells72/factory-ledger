-- Put a released batch back on hold (Michael, 2026-12-15).
-- Apply as the app/table owner, port 5432, in one transaction (ON_ERROR_STOP,
-- BEGIN, SET LOCAL lock_timeout='5s', SET LOCAL statement_timeout='60s',
-- SET LOCAL search_path=public, COMMIT). Requires 105. STAGING FIRST; production
-- only with Michael's approval for that step.
--
-- What it does:
--   1. lot_holds may carry a second reason, OWNER_REHOLD: the owner put a batch
--      back on hold after it had been released, with a required note. Such a
--      hold is a NEW root row on the batch lot; every lot made or packed from the
--      batch gets a row under that root. Released rows stay exactly as they were
--      (the 105 guard still allows only the one release per row).
--   2. exceptions gains kind LOT_REHOLD (Michael's review list; resolving it as
--      'released' with a note releases the re-hold everywhere, as with 105). At
--      most one LOT_REHOLD per root hold.
--   3. The marker. Until it exists the application offers no re-hold.
--
-- The ship guard of 105 refuses a ship line on ANY lot with an open hold, so a
-- re-held lot cannot ship. Nothing already shipped, packed or recorded changes:
-- no ledger row (transactions, transaction_lines) is read or written here.
-- Safe to rerun: guarded DDL / IF NOT EXISTS / ON CONFLICT DO NOTHING.

DO $$ BEGIN
    IF NOT EXISTS (SELECT 1 FROM migration_markers WHERE name = '105_lot_holds') THEN
        RAISE EXCEPTION '112 needs migration 105 first';
    END IF;
END $$;

-- 1. A second hold reason -----------------------------------------------------------
DO $$ DECLARE name text; BEGIN
    SELECT c.conname INTO name FROM pg_constraint c
      WHERE c.conrelid = 'lot_holds'::regclass AND c.contype = 'c'
        AND pg_get_constraintdef(c.oid) LIKE '%reason_code%'
        AND pg_get_constraintdef(c.oid) NOT LIKE '%OWNER_REHOLD%';
    IF name IS NOT NULL THEN
        EXECUTE format('ALTER TABLE lot_holds DROP CONSTRAINT %I', name);
    END IF;
    IF NOT EXISTS (SELECT 1 FROM pg_constraint WHERE conrelid = 'lot_holds'::regclass
                     AND conname = 'lot_holds_reason_code_check') THEN
        ALTER TABLE lot_holds ADD CONSTRAINT lot_holds_reason_code_check
            CHECK (reason_code IN ('KOSHER_OATS_NOT_YASHAN', 'OWNER_REHOLD'));
    END IF;
END $$;

-- 2. Owner review list ------------------------------------------------------------
DO $$ DECLARE definition text; BEGIN
    SELECT pg_get_constraintdef(oid) INTO definition FROM pg_constraint
      WHERE conrelid='exceptions'::regclass AND conname='exceptions_kind_check';
    IF definition IS NULL THEN
        RAISE EXCEPTION 'exceptions kind constraint is missing';
    END IF;
    IF position('LOT_REHOLD' in definition)=0 THEN
        ALTER TABLE exceptions DROP CONSTRAINT exceptions_kind_check;
        EXECUTE 'ALTER TABLE exceptions ADD CONSTRAINT exceptions_kind_check CHECK (('
            || substring(definition from 8 for length(definition)-8) || ') OR kind = ''LOT_REHOLD'')';
    END IF;
END $$;
CREATE UNIQUE INDEX IF NOT EXISTS exceptions_one_lot_rehold_idx
    ON exceptions (((detail->>'hold_id')::bigint)) WHERE kind = 'LOT_REHOLD';

-- 3. Marker -----------------------------------------------------------------------
INSERT INTO migration_markers(name) VALUES ('112_lot_rehold') ON CONFLICT (name) DO NOTHING;
