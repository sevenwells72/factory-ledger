-- One physical area. A positive row is one placement. A draw points to
-- that placement and, for consumption, the Make whose status governs it.
CREATE TABLE IF NOT EXISTS ingredient_staging (
 id bigint GENERATED ALWAYS AS IDENTITY PRIMARY KEY,
 lot_id integer NOT NULL REFERENCES lots(id),
 kind text NOT NULL CHECK (kind IN ('stage','return','use')),
 pounds numeric(14,4) NOT NULL CHECK (pounds > 0),
 placement bigint REFERENCES ingredient_staging(id),
 transaction_id integer REFERENCES transactions(id),
 actor_id integer REFERENCES actors(id),
 request_id uuid,
 requested_lb numeric(14,4),
 recorded_at timestamptz NOT NULL DEFAULT clock_timestamp(),
 CHECK (kind='return' OR (kind='stage') = (placement IS NULL)),
 CHECK ((kind='use') = (transaction_id IS NOT NULL)),
 CHECK (kind='use' OR actor_id IS NOT NULL)
);
CREATE INDEX IF NOT EXISTS ingredient_staging_source ON ingredient_staging(placement);
CREATE UNIQUE INDEX IF NOT EXISTS ingredient_staging_request ON ingredient_staging(request_id);
ALTER TABLE ingredient_staging ENABLE ROW LEVEL SECURITY;
REVOKE ALL ON ingredient_staging FROM PUBLIC;
DO $$ DECLARE r text; BEGIN
 FOREACH r IN ARRAY ARRAY['anon','authenticated'] LOOP
  IF EXISTS(SELECT FROM pg_roles WHERE rolname=r) THEN
   EXECUTE format('REVOKE ALL ON ingredient_staging FROM %I',r);
  END IF;
 END LOOP;
END $$;

-- Failed staging work is evidence only. The Make's stock and trace still commit.
CREATE TABLE IF NOT EXISTS staging_faults (
 id bigint GENERATED ALWAYS AS IDENTITY PRIMARY KEY,
 transaction_id integer NOT NULL UNIQUE REFERENCES transactions(id),
 inputs jsonb NOT NULL,
 make_at timestamptz NOT NULL,
 possible_labels jsonb,
 error text NOT NULL,
 recorded_at timestamptz NOT NULL DEFAULT clock_timestamp(),
 resolved_at timestamptz
);
ALTER TABLE staging_faults ENABLE ROW LEVEL SECURITY;
REVOKE ALL ON staging_faults FROM PUBLIC;
DO $$ DECLARE r text; BEGIN
 FOREACH r IN ARRAY ARRAY['anon','authenticated'] LOOP
  IF EXISTS(SELECT FROM pg_roles WHERE rolname=r) THEN
   EXECUTE format('REVOKE ALL ON staging_faults FROM %I',r);
  END IF;
 END LOOP;
END $$;
INSERT INTO migration_markers(name) VALUES ('160_ingredient_staging') ON CONFLICT DO NOTHING;
DO $$ DECLARE definition text; BEGIN
    SELECT pg_get_constraintdef(oid) INTO definition FROM pg_constraint
      WHERE conrelid='actor_write_audit'::regclass AND conname='actor_write_audit_target_table_check';
    IF definition IS NULL THEN
        RAISE EXCEPTION 'actor_write_audit target table constraint is missing';
    END IF;
    IF position('ingredient_staging' in definition)=0 THEN
        ALTER TABLE actor_write_audit DROP CONSTRAINT actor_write_audit_target_table_check;
        EXECUTE 'ALTER TABLE actor_write_audit ADD CONSTRAINT actor_write_audit_target_table_check CHECK (('
            || substring(definition from 8 for length(definition)-8) || ') OR target_table = ''ingredient_staging'')';
    END IF;
END $$;

CREATE INDEX IF NOT EXISTS ingredient_staging_lot ON ingredient_staging(lot_id,kind);
-- A review record, never a second deduction. Exactly one source per observation.
CREATE TABLE IF NOT EXISTS staging_differences (
 id bigint GENERATED ALWAYS AS IDENTITY PRIMARY KEY,
 lot_id integer NOT NULL REFERENCES lots(id),
 movement_id bigint UNIQUE REFERENCES ingredient_staging(id),
 transaction_id integer REFERENCES transactions(id),
 expected_lb numeric NOT NULL,
 actual_lb numeric NOT NULL,
 recorded_at timestamptz NOT NULL DEFAULT clock_timestamp(),
 CHECK (num_nonnulls(movement_id,transaction_id)=1),
 CHECK (actual_lb>expected_lb)
);
CREATE INDEX IF NOT EXISTS staging_differences_lot ON staging_differences(lot_id,recorded_at);
ALTER TABLE staging_differences ENABLE ROW LEVEL SECURITY;
REVOKE ALL ON staging_differences FROM PUBLIC;
DO $$ DECLARE r text; BEGIN
 FOREACH r IN ARRAY ARRAY['anon','authenticated'] LOOP
  IF EXISTS(SELECT FROM pg_roles WHERE rolname=r) THEN
   EXECUTE format('REVOKE ALL ON staging_differences FROM %I',r);
  END IF;
 END LOOP;
END $$;
