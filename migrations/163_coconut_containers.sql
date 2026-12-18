-- Paperwork alone is not stock. One receipt ticket links a container to one new CNS lot.
CREATE TABLE IF NOT EXISTS coconut_containers (
 id bigint GENERATED ALWAYS AS IDENTITY PRIMARY KEY,
 request_id uuid UNIQUE NOT NULL,
 expected_id integer NOT NULL REFERENCES expected_receipts(id),
 product_id integer NOT NULL REFERENCES products(id),
 reference text NOT NULL CHECK (trim(reference)<>''),
 pounds numeric(14,4) NOT NULL CHECK (pounds>0),
 labels jsonb NOT NULL CHECK (jsonb_array_length(labels)>0),
 prepared_by integer NOT NULL REFERENCES actors(id),
 prepared_at timestamptz NOT NULL DEFAULT clock_timestamp()
);
-- Keep the old arrival after a void. Only posted transactions count.
CREATE TABLE IF NOT EXISTS coconut_arrivals (
 container_id bigint NOT NULL REFERENCES coconut_containers(id),
 transaction_id integer PRIMARY KEY REFERENCES transactions(id),
 lot_id integer NOT NULL UNIQUE REFERENCES lots(id)
);
CREATE UNIQUE INDEX IF NOT EXISTS coconut_container_reference
 ON coconut_containers(expected_id, lower(reference));
ALTER TABLE coconut_arrivals ENABLE ROW LEVEL SECURITY;
ALTER TABLE coconut_containers ENABLE ROW LEVEL SECURITY;
REVOKE ALL ON coconut_containers,coconut_arrivals FROM PUBLIC;
DO $$ DECLARE r text; BEGIN
 FOREACH r IN ARRAY ARRAY['anon','authenticated'] LOOP
  IF EXISTS(SELECT FROM pg_roles WHERE rolname=r) THEN
   EXECUTE format('REVOKE ALL ON coconut_containers,coconut_arrivals FROM %I',r);
  END IF;
 END LOOP;
END $$;
DO $$ DECLARE definition text; BEGIN
    SELECT pg_get_constraintdef(oid) INTO definition FROM pg_constraint
      WHERE conrelid='actor_write_audit'::regclass AND conname='actor_write_audit_target_table_check';
    IF definition IS NULL THEN
        RAISE EXCEPTION 'actor_write_audit target table constraint is missing';
    END IF;
    IF position('coconut_containers' in definition)=0 THEN
        ALTER TABLE actor_write_audit DROP CONSTRAINT actor_write_audit_target_table_check;
        EXECUTE 'ALTER TABLE actor_write_audit ADD CONSTRAINT actor_write_audit_target_table_check CHECK (('
            || substring(definition from 8 for length(definition)-8) || ') OR target_table = ''coconut_containers'')';
    END IF;
END $$;
INSERT INTO migration_markers(name) VALUES ('163_coconut_containers') ON CONFLICT DO NOTHING;
