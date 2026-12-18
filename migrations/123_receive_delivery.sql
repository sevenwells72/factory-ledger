-- Run as one transaction after 111. One upload belongs to the first ticket.
CREATE TABLE IF NOT EXISTS receive_delivery_items (
 delivery_id uuid NOT NULL, position integer NOT NULL CHECK(position>=0),
 ticket_id bigint UNIQUE NOT NULL REFERENCES write_tickets(id),
 transaction_id integer UNIQUE NOT NULL REFERENCES transactions(id),
 request_hash text NOT NULL, PRIMARY KEY(delivery_id,position)
);
ALTER TABLE receive_delivery_items ENABLE ROW LEVEL SECURITY;
REVOKE ALL ON receive_delivery_items FROM PUBLIC;
DO $$ DECLARE r text; BEGIN
 FOREACH r IN ARRAY ARRAY['anon','authenticated'] LOOP
 IF EXISTS(SELECT 1 FROM pg_roles WHERE rolname=r) THEN
 EXECUTE format('REVOKE ALL ON receive_delivery_items FROM %I',r);
 END IF;
 END LOOP;
END $$;
INSERT INTO migration_markers(name) VALUES ('123_receive_delivery') ON CONFLICT DO NOTHING;
