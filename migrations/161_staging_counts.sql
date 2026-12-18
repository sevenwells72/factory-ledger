DO $$ BEGIN IF NOT EXISTS (SELECT 1 FROM migration_markers WHERE name='116_stock_counts') THEN RAISE EXCEPTION 'Apply 116 before weekly staging counts'; END IF; END $$;
CREATE TABLE IF NOT EXISTS staging_counts (
 id bigint GENERATED ALWAYS AS IDENTITY PRIMARY KEY,
 request_id uuid NOT NULL UNIQUE,
 actor_id integer NOT NULL REFERENCES actors(id),
 recorded_at timestamptz NOT NULL DEFAULT clock_timestamp(),
 expected jsonb NOT NULL,
 submission jsonb NOT NULL
);
ALTER TABLE staging_counts ENABLE ROW LEVEL SECURITY;
REVOKE ALL ON staging_counts FROM PUBLIC;
DO $$ DECLARE r text; BEGIN
 FOREACH r IN ARRAY ARRAY['anon','authenticated'] LOOP
  IF EXISTS(SELECT FROM pg_roles WHERE rolname=r) THEN
   EXECUTE format('REVOKE ALL ON staging_counts FROM %I',r);
  END IF;
 END LOOP;
END $$;
ALTER TABLE ingredient_staging ADD COLUMN IF NOT EXISTS happened_at timestamptz;
ALTER TABLE ingredient_staging ADD COLUMN IF NOT EXISTS count_id bigint REFERENCES staging_counts(id);
INSERT INTO migration_markers(name) VALUES ('161_staging_counts') ON CONFLICT DO NOTHING;
CREATE TABLE IF NOT EXISTS staging_corrections (
 count_id bigint NOT NULL REFERENCES staging_counts(id),
 lot_id integer NOT NULL REFERENCES lots(id),
 transaction_id integer NOT NULL UNIQUE REFERENCES transactions(id),
 PRIMARY KEY(count_id,lot_id)
);
ALTER TABLE staging_corrections ENABLE ROW LEVEL SECURITY;
REVOKE ALL ON staging_corrections FROM PUBLIC;
