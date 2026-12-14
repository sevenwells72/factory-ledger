-- Reverts 103: the trigger goes back to the 101 version (INSERT always takes the
-- product's tier). Lots already received as Yoshon keep their tier: it is evidence.
DELETE FROM migration_markers WHERE name = '103_yoshon_receiving';
CREATE OR REPLACE FUNCTION lot_kosher_tier_guard() RETURNS trigger LANGUAGE plpgsql AS $$
BEGIN
    IF TG_OP='INSERT' THEN
        SELECT kosher_tier INTO NEW.kosher_tier FROM products WHERE id=NEW.product_id;
    ELSIF NEW.kosher_tier IS DISTINCT FROM OLD.kosher_tier THEN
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
