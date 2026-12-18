DO $$ BEGIN
 LOCK TABLE ingredient_staging IN ACCESS EXCLUSIVE MODE;
 IF to_regclass('staging_counts') IS NOT NULL THEN
  LOCK TABLE staging_counts IN ACCESS EXCLUSIVE MODE;
  IF EXISTS (SELECT FROM staging_counts) OR EXISTS (SELECT FROM ingredient_staging WHERE happened_at IS NOT NULL)
    THEN RAISE EXCEPTION 'Keep the counts and backdated staging evidence'; END IF;
  ALTER TABLE ingredient_staging DROP COLUMN count_id, DROP COLUMN happened_at;
  DROP TABLE IF EXISTS staging_corrections;
  DROP TABLE staging_counts;
 END IF;
END $$;
DELETE FROM migration_markers WHERE name='161_staging_counts';
