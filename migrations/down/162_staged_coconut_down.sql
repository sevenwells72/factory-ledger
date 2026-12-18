DELETE FROM migration_markers WHERE name='162_staged_coconut';
DO $$ DECLARE has_history boolean := false; BEGIN
 IF to_regclass('ingredient_staging') IS NOT NULL THEN
  LOCK TABLE ingredient_staging IN ACCESS EXCLUSIVE MODE;
  IF to_regclass('staging_exposure') IS NOT NULL THEN
   LOCK TABLE staging_exposure IN ACCESS EXCLUSIVE MODE;
   SELECT EXISTS (SELECT FROM staging_exposure) INTO has_history;
  END IF;
  IF EXISTS (SELECT FROM ingredient_staging) OR has_history THEN
   RAISE NOTICE '162 disabled. Retaining labels and batch exposure history.';
  ELSE
   ALTER TABLE ingredient_staging DROP COLUMN IF EXISTS bag_label;
   DROP TABLE IF EXISTS staging_exposure;
   DROP INDEX IF EXISTS ingredient_staging_batch;
  END IF;
 END IF;
END $$;
