-- Yoshon receiving (owner decision 2026-12-01). Apply as the app/table owner, port 5432,
-- one transaction (ON_ERROR_STOP, BEGIN, SET LOCAL lock_timeout='5s',
-- SET LOCAL statement_timeout='60s', SET LOCAL search_path=public, COMMIT).
-- STAGING FIRST; production only with Michael's approval. Requires 101.
--
-- Receiving a kosher-controlled ingredient (Oats) now needs an explicit choice,
-- "Regular" or "Yoshon" (no default). A Yoshon receipt creates its lot as
-- extra_kosher directly. This file lets the lot tier trigger keep that one value
-- on INSERT; every other insert still takes its product's tier, and every later
-- change keeps the 101 rule (one attested regular -> extra_kosher upgrade).
-- Until the marker exists the application ignores the choice and behaves as 101.
-- No row in any table is read or written except the marker.

DO $$ BEGIN
    IF NOT EXISTS (SELECT 1 FROM migration_markers WHERE name = '101_kosher_oats_guard') THEN
        RAISE EXCEPTION '103 needs migration 101 first';
    END IF;
END $$;

CREATE OR REPLACE FUNCTION lot_kosher_tier_guard() RETURNS trigger LANGUAGE plpgsql AS $$
BEGIN
    IF TG_OP='INSERT' THEN
        -- 103: a Yoshon receipt of a kosher-controlled ingredient keeps extra_kosher.
        IF NOT (NEW.kosher_tier = 'extra_kosher'
                AND EXISTS (SELECT 1 FROM products p WHERE p.id = NEW.product_id
                             AND p.type = 'ingredient' AND p.kosher_controlled)) THEN
            SELECT kosher_tier INTO NEW.kosher_tier FROM products WHERE id=NEW.product_id;
        END IF;
    ELSIF NEW.kosher_tier IS DISTINCT FROM OLD.kosher_tier THEN
        -- 101: the only allowed change is regular -> extra_kosher on a lot of a
        -- kosher-controlled ingredient, attested in the same UPDATE.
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

INSERT INTO migration_markers(name) VALUES ('103_yoshon_receiving') ON CONFLICT (name) DO NOTHING;
