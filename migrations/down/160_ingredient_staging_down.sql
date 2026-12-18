-- Disable without erasing evidence. Run the lane's undos in reverse order.
DELETE FROM migration_markers WHERE name='160_ingredient_staging';
DO $$ DECLARE has_history boolean := false; BEGIN
 IF to_regclass('ingredient_staging') IS NOT NULL THEN
  LOCK TABLE ingredient_staging IN ACCESS EXCLUSIVE MODE;
  IF to_regclass('staging_faults') IS NOT NULL THEN
   LOCK TABLE staging_faults IN ACCESS EXCLUSIVE MODE;
   SELECT EXISTS (SELECT FROM staging_faults) INTO has_history;
  END IF;
  IF to_regclass('staging_differences') IS NOT NULL THEN
   LOCK TABLE staging_differences IN ACCESS EXCLUSIVE MODE;
   has_history := has_history OR EXISTS (SELECT FROM staging_differences);
  END IF;
  IF EXISTS (SELECT FROM ingredient_staging)
     OR has_history THEN
   RAISE NOTICE '160 disabled. Retaining staging history and tables.';
  ELSE
   DROP TABLE IF EXISTS staging_faults;
   DROP TABLE IF EXISTS staging_differences;
   DROP TABLE ingredient_staging;
  END IF;
 END IF;
END $$;
