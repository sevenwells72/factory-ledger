-- Pallet entry for an order (card B28).
-- Apply as the app/table owner, port 5432, in one transaction (ON_ERROR_STOP,
-- BEGIN, SET LOCAL lock_timeout='5s', SET LOCAL statement_timeout='60s',
-- SET LOCAL search_path=public, COMMIT).
-- STAGING FIRST; production only with Michael's approval for that step.
--
-- What it does (the application switches on with the marker):
--   1. order_pallet_entries: one row for each line Arturo enters from a pallet
--      label: which order, pallet number, product, the date on the label (or
--      "No date on label"), how many cases (or pounds), who and when.
--   2. order_pallet_removals: a wrong entry is taken out with a reason. The
--      entry stays on record; it no longer counts. At most one per entry.
--   3. order_pallet_confirmations: "going out short", with the comparison
--      (ordered against on pallets) as it was at that moment, who and when.
--   Rows are only added: changing or deleting one is refused by the add-only
--   guard of 039.
--   4. actor_write_audit may name the three tables.
--   5. The marker.
--
-- A pallet entry is only a record. It never ships, closes or changes an order,
-- never sets the Ready tick and never moves stock. Safe to rerun. No top-level
-- DROP statement. No ledger row (transactions, transaction_lines, lots) is
-- written.

CREATE TABLE IF NOT EXISTS order_pallet_entries (
    id                    bigint GENERATED ALWAYS AS IDENTITY PRIMARY KEY,
    sales_order_id        integer NOT NULL REFERENCES sales_orders(id),
    pallet_number         integer NOT NULL CHECK (pallet_number BETWEEN 1 AND 99),
    product_id            integer NOT NULL REFERENCES products(id),
    label_date            date,
    no_label_date         boolean NOT NULL DEFAULT false,
    quantity              numeric(12,4) NOT NULL CHECK (quantity > 0),
    unit                  text NOT NULL CHECK (unit IN ('cases', 'lb')),
    -- Pounds in one case when the line was entered: a later change to the product's case size
    -- never changes what an entered case weighs.
    case_size_lb          numeric(12,4),
    entered_at            timestamptz NOT NULL DEFAULT clock_timestamp(),
    entered_by_actor_id   integer NOT NULL REFERENCES actors(id),
    client_request_id     text NOT NULL UNIQUE CHECK (char_length(client_request_id) BETWEEN 8 AND 100),
    -- The date read from the label, or the explicit "No date on label": exactly one.
    CONSTRAINT order_pallet_entries_date_or_none CHECK ((label_date IS NOT NULL) <> no_label_date),
    CONSTRAINT order_pallet_entries_case_weight CHECK ((unit = 'cases') = (case_size_lb IS NOT NULL) AND (case_size_lb IS NULL OR case_size_lb > 0))
);
CREATE INDEX IF NOT EXISTS order_pallet_entries_order_idx ON order_pallet_entries(sales_order_id, pallet_number, id);

CREATE TABLE IF NOT EXISTS order_pallet_removals (
    id                    bigint GENERATED ALWAYS AS IDENTITY PRIMARY KEY,
    entry_id              bigint NOT NULL UNIQUE REFERENCES order_pallet_entries(id),
    reason                text NOT NULL CHECK (char_length(btrim(reason)) BETWEEN 3 AND 500),
    removed_at            timestamptz NOT NULL DEFAULT clock_timestamp(),
    removed_by_actor_id   integer NOT NULL REFERENCES actors(id),
    client_request_id     text NOT NULL UNIQUE CHECK (char_length(client_request_id) BETWEEN 8 AND 100)
);

CREATE TABLE IF NOT EXISTS order_pallet_confirmations (
    id                    bigint GENERATED ALWAYS AS IDENTITY PRIMARY KEY,
    sales_order_id        integer NOT NULL REFERENCES sales_orders(id),
    confirmed_at          timestamptz NOT NULL DEFAULT clock_timestamp(),
    confirmed_by_actor_id integer NOT NULL REFERENCES actors(id),
    note                  text CHECK (note IS NULL OR char_length(note) <= 500),
    differences           jsonb NOT NULL,
    client_request_id     text NOT NULL UNIQUE CHECK (char_length(client_request_id) BETWEEN 8 AND 100)
);
CREATE INDEX IF NOT EXISTS order_pallet_confirmations_order_idx ON order_pallet_confirmations(sales_order_id, id);

DO $$ DECLARE t text; BEGIN
    FOREACH t IN ARRAY ARRAY['order_pallet_entries', 'order_pallet_removals', 'order_pallet_confirmations'] LOOP
        IF NOT EXISTS (SELECT 1 FROM pg_trigger WHERE tgrelid=t::regclass AND tgname=t || '_append_only') THEN
            EXECUTE format('CREATE TRIGGER %I BEFORE UPDATE OR DELETE ON %I FOR EACH ROW EXECUTE FUNCTION ledger_block_append_only_change()',
                           t || '_append_only', t);
        END IF;
    END LOOP;
END $$;

-- Who entered, removed or confirmed is attributed in actor_write_audit.
DO $$ DECLARE definition text; t text; BEGIN
    FOREACH t IN ARRAY ARRAY['order_pallet_entries', 'order_pallet_removals', 'order_pallet_confirmations'] LOOP
        SELECT pg_get_constraintdef(oid) INTO definition FROM pg_constraint
          WHERE conrelid='actor_write_audit'::regclass AND conname='actor_write_audit_target_table_check';
        IF definition IS NULL THEN
            RAISE EXCEPTION 'actor_write_audit target table constraint is missing';
        END IF;
        IF position('''' || t || '''' in definition)=0 THEN
            ALTER TABLE actor_write_audit DROP CONSTRAINT actor_write_audit_target_table_check;
            EXECUTE 'ALTER TABLE actor_write_audit ADD CONSTRAINT actor_write_audit_target_table_check CHECK (('
                || substring(definition from 8 for length(definition)-8) || ') OR target_table = ' || quote_literal(t) || ')';
        END IF;
    END LOOP;
END $$;

-- Only the server reads the tables (108 closed the Data API; this keeps it closed).
DO $$ DECLARE t text; BEGIN
    FOREACH t IN ARRAY ARRAY['order_pallet_entries', 'order_pallet_removals', 'order_pallet_confirmations'] LOOP
        EXECUTE format('ALTER TABLE %I ENABLE ROW LEVEL SECURITY', t);
        EXECUTE format('REVOKE ALL ON %I FROM PUBLIC', t);
        IF EXISTS (SELECT 1 FROM pg_roles WHERE rolname='anon') THEN
            EXECUTE format('REVOKE ALL ON %I FROM anon', t);
        END IF;
        IF EXISTS (SELECT 1 FROM pg_roles WHERE rolname='authenticated') THEN
            EXECUTE format('REVOKE ALL ON %I FROM authenticated', t);
        END IF;
    END LOOP;
END $$;

INSERT INTO migration_markers(name) VALUES ('125_order_pallets') ON CONFLICT (name) DO NOTHING;
