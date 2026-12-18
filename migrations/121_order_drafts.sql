-- Apply in one transaction. No sales order, allocation or inventory changes.
CREATE TABLE IF NOT EXISTS customer_order_drafts (
    id uuid PRIMARY KEY,
    version integer NOT NULL CHECK (version > 0),
    form jsonb NOT NULL,
    created_at timestamptz NOT NULL DEFAULT clock_timestamp(),
    saved_at timestamptz NOT NULL DEFAULT clock_timestamp(),
    saved_by integer NOT NULL REFERENCES actors(id),
    saved_name text NOT NULL,
    original bytea,
    original_type text,
    original_name text,
    sales_order_id integer UNIQUE REFERENCES sales_orders(id),
    discard_reason text CHECK (btrim(discard_reason) <> ''),
    finished_by integer REFERENCES actors(id),
    finished_at timestamptz,
    CHECK (num_nonnulls(sales_order_id, discard_reason) <= 1),
    CHECK ((finished_at IS NOT NULL) = (finished_by IS NOT NULL)),
    CHECK ((finished_at IS NULL) = (sales_order_id IS NULL AND discard_reason IS NULL))
);
CREATE INDEX IF NOT EXISTS unfinished_customer_orders ON customer_order_drafts(saved_at)
    WHERE finished_at IS NULL;

-- Reserve one reviewed attempt before contacting the provider, even across a lost response.
CREATE TABLE IF NOT EXISTS order_confirmation_mail (
    id bigint GENERATED ALWAYS AS IDENTITY PRIMARY KEY,
    sales_order_id integer NOT NULL REFERENCES sales_orders(id),
    actor_id integer NOT NULL REFERENCES actors(id),
    actor_name text NOT NULL,
    preview_hash text UNIQUE NOT NULL,
    envelope jsonb NOT NULL,
    requested_at timestamptz NOT NULL DEFAULT clock_timestamp(),
    status text NOT NULL DEFAULT 'sending' CHECK (status IN ('sending','sent','failed','unknown')),
    sent_at timestamptz,
    provider_id text,
    CHECK ((status='sent') = (sent_at IS NOT NULL))
);
CREATE INDEX IF NOT EXISTS confirmation_history ON order_confirmation_mail(sales_order_id,id DESC);
ALTER TABLE customer_order_drafts ENABLE ROW LEVEL SECURITY;
ALTER TABLE order_confirmation_mail ENABLE ROW LEVEL SECURITY;
REVOKE ALL ON customer_order_drafts, order_confirmation_mail FROM PUBLIC;
DO $$ DECLARE r text; BEGIN
    FOREACH r IN ARRAY ARRAY['anon','authenticated'] LOOP
        IF EXISTS(SELECT FROM pg_roles WHERE rolname=r) THEN
            EXECUTE format('REVOKE ALL ON customer_order_drafts, order_confirmation_mail FROM %I',r);
        END IF;
    END LOOP;
END $$;
INSERT INTO migration_markers(name) VALUES ('121_order_drafts') ON CONFLICT DO NOTHING;
