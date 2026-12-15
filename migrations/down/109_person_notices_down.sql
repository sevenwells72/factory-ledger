-- Reverts 109. Refuses once any notice exists (a notice is a record that a
-- person was told something). Without 109 FL records no notices; Michael's
-- existing emails are not affected either way.
-- Run it in ONE transaction: the lock below is held until COMMIT, so a notice
-- recorded by the running app cannot slip in between the check and the drop.
DO $$ BEGIN
    IF to_regclass('public.notices') IS NOT NULL THEN
        EXECUTE 'LOCK TABLE notices IN ACCESS EXCLUSIVE MODE';
    END IF;
    IF to_regclass('public.notices') IS NOT NULL AND EXISTS (SELECT 1 FROM notices) THEN
        RAISE EXCEPTION '109 has notices on record; keep it';
    END IF;
END $$;
DELETE FROM migration_markers WHERE name = '109_person_notices';
DROP TABLE IF EXISTS notices;
DROP TABLE IF EXISTS notice_people;
