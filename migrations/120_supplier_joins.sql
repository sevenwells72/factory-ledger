-- Apply in one transaction with ON_ERROR_STOP. No existing supplier or ledger row is edited.
CREATE TABLE IF NOT EXISTS supplier_join_events (
 id bigint GENERATED ALWAYS AS IDENTITY PRIMARY KEY,
 keep_id integer NOT NULL REFERENCES suppliers(id),
 duplicate_id integer NOT NULL REFERENCES suppliers(id),
 undo_of bigint UNIQUE REFERENCES supplier_join_events(id),
 before_values jsonb NOT NULL,
 actor_id integer NOT NULL REFERENCES actors(id),
 actor_name text NOT NULL,
 pressed_by text NOT NULL CHECK (pressed_by IN ('michael','assistant')),
 go_ahead_words text,
 reason text NOT NULL CHECK (btrim(reason)<>''),
 recorded_at timestamptz NOT NULL DEFAULT clock_timestamp(),
 CHECK (keep_id<>duplicate_id),
 CHECK (CASE WHEN pressed_by='assistant' THEN coalesce(btrim(go_ahead_words),'')<>'' ELSE go_ahead_words IS NULL END)
);
ALTER TABLE supplier_join_events ENABLE ROW LEVEL SECURITY;
REVOKE ALL ON supplier_join_events FROM PUBLIC;
DO $$ DECLARE r text; BEGIN
 FOREACH r IN ARRAY ARRAY['anon','authenticated'] LOOP
  IF EXISTS(SELECT FROM pg_roles WHERE rolname=r) THEN
   EXECUTE format('REVOKE ALL ON supplier_join_events FROM %I',r);
  END IF;
 END LOOP;
END $$;
CREATE OR REPLACE FUNCTION fl_join_immutable() RETURNS trigger LANGUAGE plpgsql AS $$
BEGIN RAISE EXCEPTION 'Supplier joins are append only. Record an undo instead.'; END $$;
DROP TRIGGER IF EXISTS supplier_join_append_only ON supplier_join_events;
CREATE TRIGGER supplier_join_append_only BEFORE UPDATE OR DELETE OR TRUNCATE ON supplier_join_events
 FOR EACH STATEMENT EXECUTE FUNCTION fl_join_immutable();
CREATE OR REPLACE VIEW current_supplier_joins WITH (security_invoker=true) AS
 SELECT j.id,j.keep_id,j.duplicate_id FROM supplier_join_events j WHERE j.undo_of IS NULL
 AND NOT EXISTS (SELECT FROM supplier_join_events u WHERE u.undo_of=j.id);
REVOKE ALL ON current_supplier_joins FROM PUBLIC;
DO $$ DECLARE r text; BEGIN
 FOREACH r IN ARRAY ARRAY['anon','authenticated'] LOOP
  IF EXISTS(SELECT FROM pg_roles WHERE rolname=r) THEN
   EXECUTE format('REVOKE ALL ON current_supplier_joins FROM %I',r);
  END IF;
 END LOOP;
END $$;
CREATE OR REPLACE FUNCTION fl_supplier_id(original integer) RETURNS integer
 LANGUAGE sql STABLE STRICT SET search_path=public AS $$
 SELECT coalesce((SELECT keep_id FROM current_supplier_joins WHERE duplicate_id=original),original)
$$;
-- A writer that picked an old ID before the join must refresh its selection.
CREATE OR REPLACE FUNCTION fl_check_supplier() RETURNS trigger LANGUAGE plpgsql SET search_path=public AS $$
BEGIN
 IF NEW.supplier_id IS DISTINCT FROM fl_supplier_id(NEW.supplier_id) THEN
  RAISE EXCEPTION 'Supplier joined. Refresh and choose the kept supplier.';
 END IF;
 RETURN NEW;
END $$;
DO $$ DECLARE t text; BEGIN
 FOREACH t IN ARRAY ARRAY['transactions','lots','lot_supplier_codes','expected_receipts',
                          'receive_matches','supplier_product_aliases','search_aliases'] LOOP
  EXECUTE format('DROP TRIGGER IF EXISTS current_supplier_only ON %I',t);
  EXECUTE format('CREATE TRIGGER current_supplier_only BEFORE INSERT OR UPDATE OF supplier_id ON %I
                  FOR EACH ROW EXECUTE FUNCTION fl_check_supplier()',t);
 END LOOP;
END $$;
INSERT INTO migration_markers(name) VALUES ('120_supplier_joins') ON CONFLICT DO NOTHING;
