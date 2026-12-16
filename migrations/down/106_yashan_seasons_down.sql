-- Reverts 106. Refuses once Michael has changed the dates (a row he set is
-- history); the two seeded rows alone may be dropped. Without 106 the kosher
-- oats rule applies all year again.
DO $$ BEGIN
    IF to_regclass('public.yashan_seasons') IS NOT NULL THEN
        IF EXISTS (SELECT 1 FROM yashan_seasons WHERE set_by_actor_id IS NOT NULL OR replaced_at IS NOT NULL) THEN
            RAISE EXCEPTION '106 has owner-set season dates; keep it';
        END IF;
    END IF;
END $$;
DELETE FROM migration_markers WHERE name = '106_yashan_seasons';
DROP TABLE IF EXISTS yashan_seasons;
DROP FUNCTION IF EXISTS yashan_seasons_guard();
