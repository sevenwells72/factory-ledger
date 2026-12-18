DO $$ BEGIN
 IF to_regclass('ingredient_staging') IS NOT NULL THEN
  LOCK TABLE ingredient_staging IN ACCESS EXCLUSIVE MODE;
  IF EXISTS (SELECT FROM ingredient_staging) THEN
   RAISE EXCEPTION 'Staging history must be preserved';
  END IF;
  IF to_regclass('staging_differences') IS NOT NULL THEN
   LOCK TABLE staging_differences IN ACCESS EXCLUSIVE MODE;
   IF EXISTS (SELECT FROM staging_differences) THEN
    RAISE EXCEPTION 'Staging history must be preserved';
   END IF;
   DROP TABLE staging_differences;
  END IF;
  DROP TABLE ingredient_staging;
 END IF;
END $$;
DELETE FROM migration_markers WHERE name='160_ingredient_staging';
