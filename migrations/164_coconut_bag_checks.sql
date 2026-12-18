-- One record per physical move, even if a return spans several placements.
CREATE TABLE IF NOT EXISTS coconut_bag_checks (
 movement_id bigint PRIMARY KEY REFERENCES ingredient_staging(id),
 lot_id integer NOT NULL REFERENCES lots(id),
 code text NOT NULL,
 bags integer CHECK (bags>0),
 net_bags bigint NOT NULL CHECK (net_bags>=0),
 arrived_bags integer,
 warning text CHECK (warning IN ('unlisted','excess'))
);
CREATE INDEX IF NOT EXISTS coconut_bag_history ON coconut_bag_checks(lot_id, lower(code), movement_id DESC);
ALTER TABLE coconut_bag_checks ENABLE ROW LEVEL SECURITY;
REVOKE ALL ON coconut_bag_checks FROM PUBLIC;
DO $$ DECLARE r text; BEGIN
 FOREACH r IN ARRAY ARRAY['anon','authenticated'] LOOP
  IF EXISTS(SELECT FROM pg_roles WHERE rolname=r) THEN
   EXECUTE format('REVOKE ALL ON coconut_bag_checks FROM %I',r);
  END IF;
 END LOOP;
END $$;
INSERT INTO migration_markers(name) VALUES ('164_coconut_bag_checks') ON CONFLICT DO NOTHING;
