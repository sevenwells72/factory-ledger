DELETE FROM migration_markers WHERE name='161_staging_counts';
DO $$ BEGIN
 IF to_regclass('staging_counts') IS NOT NULL THEN
  LOCK TABLE ingredient_staging, staging_counts, staging_corrections IN ACCESS EXCLUSIVE MODE;
  IF EXISTS (SELECT FROM staging_counts) OR EXISTS (SELECT FROM ingredient_staging)
     OR EXISTS (SELECT FROM staging_corrections) THEN
   RAISE NOTICE '161 disabled. Retaining counts and staging evidence.';
  ELSE
   ALTER TABLE ingredient_staging DROP COLUMN count_id, DROP COLUMN happened_at;
   DROP TABLE staging_corrections;
   DROP TABLE staging_counts;
  END IF;
 END IF;
END $$;
