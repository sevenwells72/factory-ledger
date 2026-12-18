DO $$ BEGIN
 LOCK TABLE ingredient_staging IN ACCESS EXCLUSIVE MODE;
 IF EXISTS (SELECT FROM ingredient_staging s WHERE to_jsonb(s)->>'bag_label' IS NOT NULL)
 THEN RAISE EXCEPTION 'Keep recorded coconut labels'; END IF;
 ALTER TABLE ingredient_staging DROP COLUMN IF EXISTS bag_label;
 DROP TABLE IF EXISTS staging_exposure;
 DROP INDEX IF EXISTS ingredient_staging_batch;
END $$;
DELETE FROM migration_markers WHERE name='162_staged_coconut';
