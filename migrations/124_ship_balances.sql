-- One transaction after 109. A unique shipment can split once, including retries.
CREATE TABLE IF NOT EXISTS shipment_balances (
 shipment_id integer PRIMARY KEY REFERENCES shipments(id),
 original_id integer NOT NULL REFERENCES sales_orders(id),
 balance_id integer NOT NULL UNIQUE REFERENCES sales_orders(id),
 created_by integer NOT NULL REFERENCES actors(id),
 created_at timestamptz NOT NULL DEFAULT clock_timestamp(),
 before_order jsonb NOT NULL, reviewed jsonb NOT NULL,
 original_snapshot text NOT NULL, balance_snapshot text NOT NULL,
 undone_at timestamptz, undone_by text, undo_reason text,
 CHECK (original_id<>balance_id)
);
CREATE UNIQUE INDEX IF NOT EXISTS one_active_balance_per_order
 ON shipment_balances(original_id) WHERE undone_at IS NULL;
ALTER TABLE shipment_balances ENABLE ROW LEVEL SECURITY;
REVOKE ALL ON shipment_balances FROM PUBLIC;
DO $$ DECLARE r text; BEGIN
 FOREACH r IN ARRAY ARRAY['anon','authenticated'] LOOP
 IF EXISTS(SELECT 1 FROM pg_roles WHERE rolname=r) THEN
 EXECUTE format('REVOKE ALL ON shipment_balances FROM %I',r);
 END IF;
 END LOOP;
END $$;
INSERT INTO migration_markers(name) VALUES ('124_ship_balances') ON CONFLICT DO NOTHING;
