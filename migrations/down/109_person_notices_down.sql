-- Reverts 109. Refuses once any notice exists (a notice is a record that a
-- person was told something). Without 109 FL records no notices; Michael's
-- existing emails are not affected either way.
DO $$ BEGIN
    IF to_regclass('public.notices') IS NOT NULL AND EXISTS (SELECT 1 FROM notices) THEN
        RAISE EXCEPTION '109 has notices on record; keep it';
    END IF;
END $$;
DELETE FROM migration_markers WHERE name = '109_person_notices';
DROP TABLE IF EXISTS notices;
DROP TABLE IF EXISTS notice_people;
