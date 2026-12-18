DELETE FROM migration_markers WHERE name='163_coconut_containers';
DO $$ BEGIN
 IF to_regclass('coconut_containers') IS NOT NULL THEN
  LOCK TABLE coconut_containers, coconut_arrivals IN ACCESS EXCLUSIVE MODE;
  IF EXISTS (SELECT FROM coconut_containers) OR EXISTS (SELECT FROM coconut_arrivals) THEN
   RAISE NOTICE '163 disabled. Retaining coconut container history.';
  ELSE
   DROP TABLE coconut_arrivals;
   DROP TABLE coconut_containers;
  END IF;
 END IF;
END $$;
