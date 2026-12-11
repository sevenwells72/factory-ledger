-- Lot holds, first use: a Sunshine/Setton batch made with oats that are not Yashan
-- (requirements review card 02.5, owner decision 2026-12-03; build list B02/B23).
-- Apply as the app/table owner, port 5432, in one transaction (ON_ERROR_STOP,
-- BEGIN, SET LOCAL lock_timeout='5s', SET LOCAL statement_timeout='60s',
-- SET LOCAL search_path=public, COMMIT). Requires 096 and 101. If 104 (PR #255)
-- is applied too, apply 104 BEFORE this file: 104 rebuilds the adjustment_alerts
-- kind list without the kind added here. STAGING FIRST; production only with
-- Michael's approval for that step.
--
-- What it does:
--   1. lot_holds: one row per hold on a lot. A batch made with the wrong oats is
--      saved as it happened and its output lot is held. A make or pack that uses
--      a held lot carries the hold to its own output lot (root_hold_id points at
--      the original hold). Rows are never deleted; the only change allowed is the
--      one release (who, when, a typed note).
--   2. Ship guard: a ship transaction cannot take stock from a lot with an open
--      hold (trigger on transaction_lines; the application refuses first with a
--      plain message, this is the backstop for every ship path).
--   3. exceptions gains kind KOSHER_OATS_HOLD (Michael's review list; resolving
--      it as 'released' releases the hold everywhere it was carried).
--   4. adjustment_alerts (the one-copy-only owner email outbox) gains kind
--      'kosher_oats_hold': Michael is emailed at once.
--   5. The marker. Until it exists the application behaves exactly as before
--      (the wrong-oats batch is refused unless overridden, migration 101).
--
-- Safe to rerun: IF NOT EXISTS / guarded DDL / ON CONFLICT DO NOTHING.
-- No ledger row (transactions, transaction_lines) is read or written.

DO $$ BEGIN
    IF NOT EXISTS (SELECT 1 FROM migration_markers WHERE name = '101_kosher_oats_guard') THEN
        RAISE EXCEPTION '105 needs migration 101 first';
    END IF;
END $$;

-- 1. Holds ------------------------------------------------------------------------
CREATE TABLE IF NOT EXISTS lot_holds (
    id bigint GENERATED ALWAYS AS IDENTITY PRIMARY KEY,
    lot_id integer NOT NULL REFERENCES lots(id),
    reason_code text NOT NULL CHECK (reason_code IN ('KOSHER_OATS_NOT_YASHAN')),
    root_hold_id bigint REFERENCES lot_holds(id),          -- NULL: the original hold; set: carried by make/pack
    transaction_id integer NOT NULL REFERENCES transactions(id),  -- the make/pack that placed it
    detail jsonb NOT NULL DEFAULT '{}'::jsonb CHECK (jsonb_typeof(detail) = 'object'),
    held_by_actor_id integer REFERENCES actors(id),
    held_at timestamptz NOT NULL DEFAULT clock_timestamp(),
    released_at timestamptz,
    released_by_actor_id integer REFERENCES actors(id),
    release_note text,
    CONSTRAINT lot_holds_release_complete CHECK (
        (released_at IS NULL AND released_by_actor_id IS NULL AND release_note IS NULL)
        OR (released_at IS NOT NULL AND released_by_actor_id IS NOT NULL
            AND char_length(btrim(release_note)) >= 5))
);
CREATE UNIQUE INDEX IF NOT EXISTS lot_holds_one_per_root_idx
    ON lot_holds (lot_id, COALESCE(root_hold_id, id));
CREATE INDEX IF NOT EXISTS lot_holds_open_lot_idx ON lot_holds (lot_id) WHERE released_at IS NULL;
CREATE INDEX IF NOT EXISTS lot_holds_root_idx ON lot_holds (root_hold_id);
ALTER TABLE lot_holds ENABLE ROW LEVEL SECURITY;
REVOKE ALL ON lot_holds FROM PUBLIC;

CREATE OR REPLACE FUNCTION lot_holds_guard() RETURNS trigger LANGUAGE plpgsql AS $$
BEGIN
    IF TG_OP = 'DELETE' THEN
        RAISE EXCEPTION 'LOT_HOLD_IMMUTABLE';
    END IF;
    -- The one allowed change: an open hold is released once.
    IF OLD.released_at IS NOT NULL
       OR NEW.released_at IS NULL
       OR (NEW.id, NEW.lot_id, NEW.reason_code, NEW.root_hold_id, NEW.transaction_id, NEW.detail,
           NEW.held_by_actor_id, NEW.held_at)
          IS DISTINCT FROM
          (OLD.id, OLD.lot_id, OLD.reason_code, OLD.root_hold_id, OLD.transaction_id, OLD.detail,
           OLD.held_by_actor_id, OLD.held_at) THEN
        RAISE EXCEPTION 'LOT_HOLD_IMMUTABLE';
    END IF;
    RETURN NEW;
END $$;
DROP TRIGGER IF EXISTS lot_holds_guard ON lot_holds;
CREATE TRIGGER lot_holds_guard BEFORE UPDATE OR DELETE ON lot_holds
    FOR EACH ROW EXECUTE FUNCTION lot_holds_guard();

-- 2. Ship guard (backstop) ------------------------------------------------------------
CREATE OR REPLACE FUNCTION lot_hold_ship_guard() RETURNS trigger LANGUAGE plpgsql AS $$
BEGIN
    IF NEW.quantity_lb < 0 AND NEW.lot_id IS NOT NULL
       AND EXISTS (SELECT 1 FROM lot_holds h WHERE h.lot_id = NEW.lot_id AND h.released_at IS NULL)
       AND EXISTS (SELECT 1 FROM transactions t WHERE t.id = NEW.transaction_id AND t.type = 'ship') THEN
        RAISE EXCEPTION 'LOT_ON_HOLD: lot % is on hold until Michael releases it', NEW.lot_id;
    END IF;
    RETURN NEW;
END $$;
DROP TRIGGER IF EXISTS lot_hold_ship_guard ON transaction_lines;
CREATE TRIGGER lot_hold_ship_guard BEFORE INSERT ON transaction_lines
    FOR EACH ROW EXECUTE FUNCTION lot_hold_ship_guard();

-- 3. Owner review list ------------------------------------------------------------
DO $$ DECLARE definition text; BEGIN
    SELECT pg_get_constraintdef(oid) INTO definition FROM pg_constraint
      WHERE conrelid='exceptions'::regclass AND conname='exceptions_kind_check';
    IF definition IS NULL THEN
        RAISE EXCEPTION 'exceptions kind constraint is missing';
    END IF;
    IF position('KOSHER_OATS_HOLD' in definition)=0 THEN
        ALTER TABLE exceptions DROP CONSTRAINT exceptions_kind_check;
        EXECUTE 'ALTER TABLE exceptions ADD CONSTRAINT exceptions_kind_check CHECK (('
            || substring(definition from 8 for length(definition)-8) || ') OR kind = ''KOSHER_OATS_HOLD'')';
    END IF;
END $$;
CREATE UNIQUE INDEX IF NOT EXISTS exceptions_one_kosher_oats_hold_idx
    ON exceptions(transaction_id) WHERE kind='KOSHER_OATS_HOLD';

-- 4. Owner email outbox: keep every kind already allowed, add this one -------------
DO $$ DECLARE definition text; kinds text[]; BEGIN
    SELECT pg_get_constraintdef(oid) INTO definition FROM pg_constraint
      WHERE conrelid='adjustment_alerts'::regclass AND conname='adjustment_alerts_kind_check';
    IF definition IS NULL THEN
        RAISE EXCEPTION 'adjustment_alerts kind constraint is missing (apply 101 first)';
    END IF;
    IF position('kosher_oats_hold' in definition)=0 THEN
        SELECT array_agg(DISTINCT m[1]) INTO kinds FROM regexp_matches(definition, '''([a-z_]+)''', 'g') AS m;
        kinds := array_append(kinds, 'kosher_oats_hold');
        ALTER TABLE adjustment_alerts DROP CONSTRAINT adjustment_alerts_kind_check;
        EXECUTE 'ALTER TABLE adjustment_alerts ADD CONSTRAINT adjustment_alerts_kind_check CHECK (kind IN ('
            || (SELECT string_agg(quote_literal(k), ', ' ORDER BY k) FROM unnest(kinds) AS k) || '))';
    END IF;
END $$;

-- 5. Marker -----------------------------------------------------------------------
INSERT INTO migration_markers(name) VALUES ('105_lot_holds') ON CONFLICT (name) DO NOTHING;
