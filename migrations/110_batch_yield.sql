-- Coconut batch yield rule (owner decisions 2026-12-10, replaces card A06
-- "mandatory weighed output"). Code: batch_yield.py.
-- Apply as the app/table owner, port 5432, in one transaction (ON_ERROR_STOP,
-- BEGIN, SET LOCAL lock_timeout='5s', SET LOCAL statement_timeout='60s',
-- SET LOCAL search_path=public, COMMIT). STAGING FIRST; production only with
-- the owner's approval for that step. The number 110 is provisional: 103-107
-- are claimed by open pull requests; renumber at merge if another takes it.
--
-- What it does:
--   1. products.batch_yield_factor: a product with a factor follows the rule.
--      A Make books number of batches x the formula's ingredient total (water
--      included) x the factor, unless a weighed output is typed. At Pack the
--      batch lot is settled to the packed pounds and the difference is posted
--      as a yield difference on the lot (batch_yield_differences).
--      Set ONLY on the six coconut batch products (granola is out of scope):
--        sweetened Fancy / Flake / Medium   0.935  (389.5 lb x 0.935 = 364.18 lb per batch)
--        toasted Flake / Medium / Macaroon  1.0    (312 lb per batch)
--   2. correction_reasons gains 'yield_difference' (inactive: never offered to
--      people; only Factory Ledger posts it, from a Pack).
--   3. batch_yield_differences: one row per yield difference posting, linked to
--      the Pack that caused it and to the adjustment that posted it.
--   4. The marker. Until it exists the application behaves exactly as before.
--
-- Safe to rerun: IF NOT EXISTS / ON CONFLICT DO NOTHING / guarded updates.
-- No ledger row (transactions, transaction_lines) is read or written, and no
-- product's default_batch_lb (the planning pan weight) changes.

-- 1. Products that follow the rule --------------------------------------------
ALTER TABLE products ADD COLUMN IF NOT EXISTS batch_yield_factor numeric(6,4);
DO $$ BEGIN
    IF NOT EXISTS (SELECT 1 FROM pg_constraint WHERE conname = 'products_batch_yield_factor_check') THEN
        ALTER TABLE products ADD CONSTRAINT products_batch_yield_factor_check
            CHECK (batch_yield_factor IS NULL OR (batch_yield_factor > 0 AND batch_yield_factor <= 1.5));
    END IF;
END $$;

UPDATE products SET batch_yield_factor = 0.935
 WHERE type = 'batch' AND batch_yield_factor IS NULL
   AND name IN ('Batch Coconut Sweetened Fancy', 'Batch Coconut Sweetened Flake',
                'Batch Coconut Sweetened Medium');
UPDATE products SET batch_yield_factor = 1.0
 WHERE type = 'batch' AND batch_yield_factor IS NULL
   AND name IN ('Batch Coconut Toasted Sweetened Flake', 'Batch Coconut Toasted Sweetened Medium',
                'Batch Coconut Toasted Sweetened Macaroon');
DO $$ DECLARE n integer; BEGIN
    SELECT count(*) INTO n FROM products WHERE batch_yield_factor IS NOT NULL;
    IF n <> 6 THEN
        RAISE EXCEPTION 'Expected the 6 coconut batch products to carry batch_yield_factor, found %', n;
    END IF;
END $$;

-- 2. The reason on the posted adjustment ---------------------------------------
INSERT INTO correction_reasons(code, label_en, label_es, applies_to, adjust_sign, note_required, active, sort_order)
VALUES ('yield_difference', 'Batch yield difference', 'Diferencia de rendimiento del lote',
        ARRAY['adjust'], 'any', false, false, 160)
ON CONFLICT (code) DO NOTHING;

-- 3. One row per yield difference posting ---------------------------------------
CREATE TABLE IF NOT EXISTS batch_yield_differences (
    id bigint GENERATED ALWAYS AS IDENTITY PRIMARY KEY,
    lot_id integer NOT NULL REFERENCES lots(id),
    product_id integer NOT NULL REFERENCES products(id),
    pack_transaction_id integer NOT NULL REFERENCES transactions(id),
    -- The adjustment that posted the difference; NULL when the batch was finished
    -- with nothing left over (the row then only records that it was finished).
    yield_transaction_id integer UNIQUE REFERENCES transactions(id),
    kind text NOT NULL CHECK (kind IN ('finished', 'over_pack')),
    booked_lb numeric(14,4) NOT NULL,          -- the Make output booked on the lot
    difference_lb numeric(14,4) NOT NULL,      -- this posting: + more packed, - less packed
    total_difference_lb numeric(14,4) NOT NULL,-- every posted difference on the lot, this one included
    difference_pct numeric(8,3) NOT NULL,      -- total_difference_lb / booked_lb x 100
    highlighted boolean NOT NULL,              -- over 3% AND over 25 lb: on the owner's weekly view
    entered_by_actor_id integer REFERENCES actors(id),
    operator_id text,
    created_at timestamptz NOT NULL DEFAULT clock_timestamp(),
    CHECK (kind = 'finished' OR yield_transaction_id IS NOT NULL)
);
CREATE INDEX IF NOT EXISTS batch_yield_differences_lot_idx ON batch_yield_differences(lot_id);
CREATE INDEX IF NOT EXISTS batch_yield_differences_pack_idx ON batch_yield_differences(pack_transaction_id);
ALTER TABLE batch_yield_differences ENABLE ROW LEVEL SECURITY;
-- Evidence rows are append-only, like transaction_substitutions (063).
DO $$ BEGIN
    IF NOT EXISTS (SELECT 1 FROM pg_trigger WHERE tgrelid='batch_yield_differences'::regclass AND tgname='a5_evidence_append_only') THEN
        CREATE TRIGGER a5_evidence_append_only BEFORE UPDATE OR DELETE ON batch_yield_differences
            FOR EACH ROW EXECUTE FUNCTION ledger_block_append_only_change();
    END IF;
END $$;
REVOKE ALL ON batch_yield_differences FROM PUBLIC;

-- 4. Marker ------------------------------------------------------------------------
INSERT INTO migration_markers(name) VALUES ('110_batch_yield') ON CONFLICT (name) DO NOTHING;
