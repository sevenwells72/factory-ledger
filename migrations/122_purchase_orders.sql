-- Run in a single transaction after 091, 101, 103 and 111.
-- The official supplier references stay on expected_receipts. Draft selections
-- are untrusted input and are resolved again against active suppliers at finish.
CREATE TABLE IF NOT EXISTS purchase_orders (
 id uuid PRIMARY KEY, revision int NOT NULL CHECK(revision>0),
 form jsonb NOT NULL, saved_by int NOT NULL REFERENCES actors(id),
 saved_at timestamptz NOT NULL DEFAULT clock_timestamp(),
 finished_at timestamptz
);
CREATE TABLE IF NOT EXISTS purchase_order_items (
 purchase_id uuid NOT NULL REFERENCES purchase_orders(id),
 position int NOT NULL CHECK(position>=0),
 expected_id int UNIQUE NOT NULL REFERENCES expected_receipts(id),
 PRIMARY KEY(purchase_id,position)
);
ALTER TABLE purchase_orders ENABLE ROW LEVEL SECURITY;
ALTER TABLE purchase_order_items ENABLE ROW LEVEL SECURITY;
REVOKE ALL ON purchase_orders,purchase_order_items FROM PUBLIC;
DO $$ DECLARE r text; BEGIN
 FOREACH r IN ARRAY ARRAY['anon','authenticated'] LOOP
 IF EXISTS(SELECT 1 FROM pg_roles WHERE rolname=r) THEN
 EXECUTE format('REVOKE ALL ON purchase_orders,purchase_order_items FROM %I',r);
 END IF;
 END LOOP;
END $$;
INSERT INTO migration_markers(name) VALUES('122_purchase_orders') ON CONFLICT DO NOTHING;
