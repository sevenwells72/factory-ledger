DO $$ BEGIN
 IF to_regclass('coconut_containers') IS NOT NULL THEN
  LOCK TABLE coconut_containers IN ACCESS EXCLUSIVE MODE;
  IF EXISTS(SELECT FROM coconut_containers) THEN RAISE EXCEPTION 'Keep coconut container history'; END IF;
  DROP TABLE coconut_arrivals;
  DROP TABLE coconut_containers;
 END IF;
END $$;
DELETE FROM migration_markers WHERE name='163_coconut_containers';
