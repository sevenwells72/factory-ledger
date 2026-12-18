-- The CNS bill of lading and the record of printed papers (card B29).
-- Apply as the app/table owner, port 5432, in one transaction (ON_ERROR_STOP,
-- BEGIN, SET LOCAL lock_timeout='5s', SET LOCAL statement_timeout='60s',
-- SET LOCAL search_path=public, COMMIT).
-- STAGING FIRST; production only with Michael's approval for that step.
-- Needs 125 (pallet entry): the bill of lading lists the pallets, so it
-- switches on only when both markers exist.
--
-- What it does (the application switches on with the marker):
--   1. order_paper_prints: one row each time a bill of lading is printed, and
--      each time a named person opens the packing slip of an open order:
--      which order, which document, its version (counts up for each order and
--      document), the pallet comparison of that moment (empty for an order
--      without pallets), a short mark of what the paper showed (the order's
--      lines and quantities, the ship-to address, the pallets), the carrier's
--      name typed at printing (bill of lading only), how many copies, when
--      and who.
--      Rows are only added: changing or deleting one is refused by the
--      add-only guard of 039.
--   2. actor_write_audit may name the table.
--   3. The marker.
--
-- A print record is only a record. It never ships, closes or changes an
-- order, never moves stock and blocks nothing. Safe to rerun. No top-level
-- DROP statement. No ledger row (transactions, transaction_lines, lots) is
-- written.

CREATE TABLE IF NOT EXISTS order_paper_prints (
    id                    bigint GENERATED ALWAYS AS IDENTITY PRIMARY KEY,
    sales_order_id        integer NOT NULL REFERENCES sales_orders(id),
    document              text NOT NULL CHECK (document IN ('bill_of_lading', 'packing_slip')),
    version               integer NOT NULL CHECK (version >= 1),
    pallet_version        text CHECK (pallet_version IS NULL OR char_length(pallet_version) BETWEEN 1 AND 64),
    order_fingerprint     text NOT NULL CHECK (char_length(order_fingerprint) BETWEEN 8 AND 64),
    carrier               text CHECK (carrier IS NULL OR (char_length(carrier) BETWEEN 1 AND 80 AND carrier = btrim(carrier))),
    copies                integer NOT NULL CHECK (copies BETWEEN 1 AND 9),
    printed_at            timestamptz NOT NULL DEFAULT clock_timestamp(),
    printed_by_actor_id   integer NOT NULL REFERENCES actors(id),
    client_request_id     text NOT NULL UNIQUE CHECK (char_length(client_request_id) BETWEEN 8 AND 100),
    -- The carrier is typed for a bill of lading and only for it.
    CONSTRAINT order_paper_prints_carrier_bill_only CHECK ((document = 'bill_of_lading') = (carrier IS NOT NULL)),
    CONSTRAINT order_paper_prints_version_key UNIQUE (sales_order_id, document, version)
);

-- What a bill of lading's record keeps of the load it lists (owner's decision of 2026-12-18, issue 419):
-- {"covered": "complete" | "approved" | "door" | null, "products": [{product_id, unit, ordered, on_pallets}]}.
-- A later "going out short" is a correction at the door only when a bill is on record that covered a load
-- ready to go and listed more than what was confirmed (ready_short.at_door). NULL (a packing slip, or a
-- record from before this column) is no evidence. Added here so that a database that already ran the
-- first form of this file gets it when the file is run again.
ALTER TABLE order_paper_prints ADD COLUMN IF NOT EXISTS load jsonb;

DO $$ BEGIN
    IF NOT EXISTS (SELECT 1 FROM pg_trigger WHERE tgrelid='order_paper_prints'::regclass
                     AND tgname='order_paper_prints_append_only') THEN
        CREATE TRIGGER order_paper_prints_append_only BEFORE UPDATE OR DELETE ON order_paper_prints
            FOR EACH ROW EXECUTE FUNCTION ledger_block_append_only_change();
    END IF;
END $$;

-- Who printed is attributed in actor_write_audit.
DO $$ DECLARE definition text; BEGIN
    SELECT pg_get_constraintdef(oid) INTO definition FROM pg_constraint
      WHERE conrelid='actor_write_audit'::regclass AND conname='actor_write_audit_target_table_check';
    IF definition IS NULL THEN
        RAISE EXCEPTION 'actor_write_audit target table constraint is missing';
    END IF;
    IF position('''order_paper_prints''' in definition)=0 THEN
        ALTER TABLE actor_write_audit DROP CONSTRAINT actor_write_audit_target_table_check;
        EXECUTE 'ALTER TABLE actor_write_audit ADD CONSTRAINT actor_write_audit_target_table_check CHECK (('
            || substring(definition from 8 for length(definition)-8) || ') OR target_table = ''order_paper_prints'')';
    END IF;
END $$;

-- Only the server reads the table (108 closed the Data API; this keeps it closed).
DO $$ BEGIN
    ALTER TABLE order_paper_prints ENABLE ROW LEVEL SECURITY;
    REVOKE ALL ON order_paper_prints FROM PUBLIC;
    IF EXISTS (SELECT 1 FROM pg_roles WHERE rolname='anon') THEN
        REVOKE ALL ON order_paper_prints FROM anon;
    END IF;
    IF EXISTS (SELECT 1 FROM pg_roles WHERE rolname='authenticated') THEN
        REVOKE ALL ON order_paper_prints FROM authenticated;
    END IF;
END $$;

INSERT INTO migration_markers(name) VALUES ('133_shipping_papers') ON CONFLICT (name) DO NOTHING;
