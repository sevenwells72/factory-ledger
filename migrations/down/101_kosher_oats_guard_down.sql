-- Reverts 101 schema. Refuses while any history depends on it: an upgraded lot,
-- an override record, a KOSHER_OVERRIDE exception or a kosher-override email.
-- Those are evidence and are never deleted; keep 101 if any exist.
DO $$ BEGIN
    IF EXISTS (SELECT 1 FROM lot_events WHERE event IN ('kosher_upgrade', 'kosher_override'))
       OR (to_regclass('public.kosher_overrides') IS NOT NULL AND EXISTS (SELECT 1 FROM kosher_overrides))
       OR EXISTS (SELECT 1 FROM exceptions WHERE kind = 'KOSHER_OVERRIDE')
       OR EXISTS (SELECT 1 FROM adjustment_alerts WHERE kind <> 'large_adjustment') THEN
        RAISE EXCEPTION '101 has history (upgrades or overrides); keep it';
    END IF;
END $$;
DELETE FROM migration_markers WHERE name = '101_kosher_oats_guard';
DROP TABLE IF EXISTS kosher_overrides;
DROP INDEX IF EXISTS exceptions_one_kosher_override_idx;
DROP INDEX IF EXISTS lot_events_one_kosher_upgrade_idx;
ALTER TABLE adjustment_alerts DROP CONSTRAINT IF EXISTS adjustment_alerts_kind_check;
ALTER TABLE adjustment_alerts DROP COLUMN IF EXISTS kind;
ALTER TABLE adjustment_alerts DROP CONSTRAINT IF EXISTS adjustment_alerts_action_check;
ALTER TABLE adjustment_alerts ADD CONSTRAINT adjustment_alerts_action_check CHECK (action IN ('adjust', 'found'));
ALTER TABLE lot_events DROP CONSTRAINT IF EXISTS lot_events_event_check;
ALTER TABLE lot_events ADD CONSTRAINT lot_events_event_check
    CHECK (event IN ('rename','supplier_lot','identified','move','ownership','kosher_downgrade'));
-- The exceptions kind list keeps KOSHER_OVERRIDE (harmless; 084 precedent).
CREATE OR REPLACE FUNCTION lot_kosher_tier_guard() RETURNS trigger LANGUAGE plpgsql AS $$
BEGIN
    IF TG_OP='INSERT' THEN
        SELECT kosher_tier INTO NEW.kosher_tier FROM products WHERE id=NEW.product_id;
    ELSIF NEW.kosher_tier IS DISTINCT FROM OLD.kosher_tier THEN
        RAISE EXCEPTION 'LOT_KOSHER_TIER_IMMUTABLE';
    END IF;
    IF TG_OP='UPDATE' AND OLD.kosher_attested_by_actor_id IS NOT NULL
       AND (NEW.kosher_attested_by_actor_id IS DISTINCT FROM OLD.kosher_attested_by_actor_id
            OR NEW.kosher_attested_at IS DISTINCT FROM OLD.kosher_attested_at) THEN
        RAISE EXCEPTION 'LOT_KOSHER_ATTESTATION_IMMUTABLE';
    END IF;
    RETURN NEW;
END $$;
ALTER TABLE products DROP COLUMN IF EXISTS kosher_controlled;
