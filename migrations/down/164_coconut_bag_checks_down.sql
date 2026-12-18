DO $$ BEGIN
 IF to_regclass('coconut_bag_checks') IS NOT NULL THEN
  LOCK TABLE coconut_bag_checks IN ACCESS EXCLUSIVE MODE;
  IF EXISTS(SELECT FROM coconut_bag_checks) THEN RAISE EXCEPTION 'Keep coconut bag history'; END IF;
  DROP TABLE coconut_bag_checks;
 END IF;
END $$;
DELETE FROM migration_markers WHERE name='164_coconut_bag_checks';
