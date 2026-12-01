-- Kosher oats guard (owner decisions 2026-12-01, kosher_tiers.py "Kosher oats").
-- Apply as the app/table owner, port 5432, in one transaction (ON_ERROR_STOP,
-- BEGIN, SET LOCAL lock_timeout='5s', SET LOCAL statement_timeout='60s',
-- SET LOCAL search_path=public, COMMIT). STAGING FIRST; production only with
-- Michael's approval for that step.
--
-- What it does:
--   1. products.kosher_controlled: an ingredient whose lots are split by kosher
--      tier. Only Oats (odoo 11032) is set. Sunshine/Setton/extra-kosher batches
--      may use ONLY extra-kosher lots of a controlled ingredient; every other
--      batch may NEVER use them. Blocked picks need a typed override.
--   2. lot_kosher_tier_guard: lot tiers stay immutable EXCEPT one move — a
--      regular lot of a controlled ingredient may become extra_kosher once,
--      together with the owner's attestation (POST /lots/{id}/kosher-upgrade).
--      Never back, never for batches or finished goods.
--   3. lot_events gains 'kosher_upgrade' and 'kosher_override'.
--   4. kosher_overrides: one row per make/pack that used an override.
--   5. exceptions gains kind KOSHER_OVERRIDE (owner review list).
--   6. adjustment_alerts (the owner email outbox, 096) gains `kind` so a kosher
--      override emails Michael through the same one-copy-only sender.
--   7. The marker. Until it exists the application behaves exactly as before.
--
-- Catalog data (batch 295 brand, the Vanilla Crisp #16 EK batch, the Setton
-- pack sources) is NOT here: it is migrations/102_kosher_oats_catalog.sql,
-- applied separately with owner approval. No lot is upgraded by this file:
-- lot 26-11-25-QUAL-002 is upgraded only by Michael through the endpoint.
--
-- Safe to rerun: IF NOT EXISTS / ON CONFLICT DO NOTHING / guarded DDL.
-- No ledger row (transactions, transaction_lines) is read or written.

-- 1. Controlled ingredients ---------------------------------------------------
ALTER TABLE products ADD COLUMN IF NOT EXISTS kosher_controlled boolean NOT NULL DEFAULT false;
UPDATE products SET kosher_controlled = true
 WHERE odoo_code = '11032' AND type = 'ingredient' AND NOT kosher_controlled;

-- 2. Tier guard: one owner-attested upgrade for controlled ingredient lots -----
CREATE OR REPLACE FUNCTION lot_kosher_tier_guard() RETURNS trigger LANGUAGE plpgsql AS $$
BEGIN
    IF TG_OP='INSERT' THEN
        SELECT kosher_tier INTO NEW.kosher_tier FROM products WHERE id=NEW.product_id;
    ELSIF NEW.kosher_tier IS DISTINCT FROM OLD.kosher_tier THEN
        -- The only allowed change (migration 101): regular -> extra_kosher on a
        -- lot of a kosher-controlled ingredient, attested in the same UPDATE.
        IF NOT (OLD.kosher_tier = 'regular' AND NEW.kosher_tier = 'extra_kosher'
                AND OLD.kosher_attested_by_actor_id IS NULL
                AND NEW.kosher_attested_by_actor_id IS NOT NULL
                AND NEW.kosher_attested_at IS NOT NULL
                AND NEW.product_id = OLD.product_id
                AND EXISTS (SELECT 1 FROM products p WHERE p.id = NEW.product_id
                             AND p.type = 'ingredient' AND p.kosher_controlled)) THEN
            RAISE EXCEPTION 'LOT_KOSHER_TIER_IMMUTABLE';
        END IF;
        RETURN NEW;
    END IF;
    IF TG_OP='UPDATE' AND OLD.kosher_attested_by_actor_id IS NOT NULL
       AND (NEW.kosher_attested_by_actor_id IS DISTINCT FROM OLD.kosher_attested_by_actor_id
            OR NEW.kosher_attested_at IS DISTINCT FROM OLD.kosher_attested_at) THEN
        RAISE EXCEPTION 'LOT_KOSHER_ATTESTATION_IMMUTABLE';
    END IF;
    RETURN NEW;
END $$;

-- 3. Lot events -----------------------------------------------------------------
DO $$ DECLARE c record; BEGIN
    FOR c IN SELECT conname, pg_get_constraintdef(oid) AS def FROM pg_constraint
              WHERE conrelid = 'lot_events'::regclass AND contype = 'c'
                AND pg_get_constraintdef(oid) LIKE '%kosher_downgrade%'
                AND pg_get_constraintdef(oid) NOT LIKE '%kosher_upgrade%' LOOP
        EXECUTE format('ALTER TABLE lot_events DROP CONSTRAINT %I', c.conname);
        EXECUTE format('ALTER TABLE lot_events ADD CONSTRAINT %I CHECK (event IN (''rename'',''supplier_lot'',''identified'',''move'',''ownership'',''kosher_downgrade'',''kosher_upgrade'',''kosher_override''))', c.conname);
    END LOOP;
END $$;
CREATE UNIQUE INDEX IF NOT EXISTS lot_events_one_kosher_upgrade_idx
    ON lot_events(lot_id) WHERE event = 'kosher_upgrade';

-- 4. Override records -------------------------------------------------------------
CREATE TABLE IF NOT EXISTS kosher_overrides (
    id bigint GENERATED ALWAYS AS IDENTITY PRIMARY KEY,
    transaction_id integer NOT NULL UNIQUE REFERENCES transactions(id),
    action text NOT NULL CHECK (action IN ('make', 'pack')),
    product_id integer NOT NULL REFERENCES products(id),        -- the batch made / the product packed
    output_lot_id integer REFERENCES lots(id),
    rules text[] NOT NULL CHECK (cardinality(rules) > 0),       -- error codes the override set aside
    violations jsonb NOT NULL CHECK (jsonb_typeof(violations) = 'array'),
    overridden_lb numeric(14,4) NOT NULL DEFAULT 0,
    reason text NOT NULL CHECK (char_length(btrim(reason)) >= 5),
    actor_id integer NOT NULL REFERENCES actors(id),
    operator_id text,
    ticket_id bigint REFERENCES write_tickets(id),
    receipt_number text,
    created_at timestamptz NOT NULL DEFAULT clock_timestamp()
);
CREATE INDEX IF NOT EXISTS kosher_overrides_created_idx ON kosher_overrides(created_at);
ALTER TABLE kosher_overrides ENABLE ROW LEVEL SECURITY;
REVOKE ALL ON kosher_overrides FROM PUBLIC;

-- 5. Owner review list ------------------------------------------------------------
DO $$ DECLARE definition text; BEGIN
    SELECT pg_get_constraintdef(oid) INTO definition FROM pg_constraint
      WHERE conrelid='exceptions'::regclass AND conname='exceptions_kind_check';
    IF definition IS NULL THEN
        RAISE EXCEPTION 'exceptions kind constraint is missing';
    END IF;
    IF position('KOSHER_OVERRIDE' in definition)=0 THEN
        ALTER TABLE exceptions DROP CONSTRAINT exceptions_kind_check;
        EXECUTE 'ALTER TABLE exceptions ADD CONSTRAINT exceptions_kind_check CHECK (('
            || substring(definition from 8 for length(definition)-8) || ') OR kind = ''KOSHER_OVERRIDE'')';
    END IF;
END $$;
CREATE UNIQUE INDEX IF NOT EXISTS exceptions_one_kosher_override_idx
    ON exceptions(transaction_id) WHERE kind='KOSHER_OVERRIDE';

-- 6. Owner email outbox -----------------------------------------------------------
ALTER TABLE adjustment_alerts ADD COLUMN IF NOT EXISTS kind text NOT NULL DEFAULT 'large_adjustment';
DO $$ DECLARE c record; BEGIN
    IF NOT EXISTS (SELECT 1 FROM pg_constraint WHERE conrelid='adjustment_alerts'::regclass
                    AND conname='adjustment_alerts_kind_check') THEN
        ALTER TABLE adjustment_alerts ADD CONSTRAINT adjustment_alerts_kind_check
            CHECK (kind IN ('large_adjustment', 'kosher_override'));
    END IF;
    FOR c IN SELECT conname FROM pg_constraint
              WHERE conrelid='adjustment_alerts'::regclass AND contype='c'
                AND pg_get_constraintdef(oid) LIKE '%action%found%'
                AND pg_get_constraintdef(oid) NOT LIKE '%pack%' LOOP
        EXECUTE format('ALTER TABLE adjustment_alerts DROP CONSTRAINT %I', c.conname);
        ALTER TABLE adjustment_alerts ADD CONSTRAINT adjustment_alerts_action_check
            CHECK (action IN ('adjust', 'found', 'make', 'pack'));
    END LOOP;
END $$;

-- 7. Marker -----------------------------------------------------------------------
INSERT INTO migration_markers(name) VALUES ('101_kosher_oats_guard') ON CONFLICT (name) DO NOTHING;
