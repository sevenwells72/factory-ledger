-- Receiving: PO number matching, unmatched deliveries, late links, paperwork photo
-- (owner decisions 2026-12-10, 2026-12-11 and 2026-12-14; procurement/receiving
-- plan, pull request 2). Apply as the app/table owner, port 5432, in one
-- transaction (ON_ERROR_STOP, BEGIN, SET LOCAL lock_timeout='5s', SET LOCAL
-- statement_timeout='60s', SET LOCAL search_path=public, COMMIT).
-- Needs 074 (attachments), 103 (Yoshon receiving) and 109 (notices).
-- STAGING FIRST; production only with Michael's approval for that step.
--
-- What it does (the application switches on with the marker):
--   1. expected_receipts.oats_kind: an oats order is marked Regular or Yoshon.
--      For a notice only: when it differs from Arturo's choice at the dock,
--      Luz and Michael are told. The delivery is never changed by it.
--      expected_receipts.auto_closed_at: set when FL closes an order because
--      enough arrived, so undoing a late link can reopen it.
--   2. receive_matches: one row per delivery recorded after this migration.
--      The PO number Arturo typed (and its forgiving form: no spaces, dashes or
--      capitals), how the order was found (PO number, picked from the list,
--      "none of these", no PO, or an older route), the order it matched at the
--      dock, and the paperwork: BOL photo, "No paperwork came" (photo of the
--      pallet or label and a note) or photo missing.
--   3. receive_order_links: Luz or Michael link an unmatched delivery to its
--      order later, and can undo a wrong link (who, when, why). A delivery has
--      at most one live link. The receive posting itself is never changed
--      (transactions stay append-only); the order's received pounds count the
--      deliveries linked at the dock and the live late links.
--   4. exceptions gains kind RECEIVE_PHOTO_MISSING: a delivery saved without
--      its photo. It is Arturo's to close by attaching the photo; only Michael
--      may waive it. One per delivery.
--   5. actor_write_audit may name receive_order_links (who linked or undid).
--   6. The marker. Before it, receiving matches the oldest open order as today.
--
-- Safe to rerun. No top-level DROP statement. No ledger row (transactions,
-- transaction_lines, lots) is written.

DO $$ BEGIN
    IF to_regclass('public.attachments') IS NULL THEN
        RAISE EXCEPTION '111 needs migration 074 first';
    END IF;
    IF NOT EXISTS (SELECT 1 FROM migration_markers WHERE name='109_person_notices') THEN
        RAISE EXCEPTION '111 needs migration 109 (notices) first';
    END IF;
END $$;

ALTER TABLE expected_receipts ADD COLUMN IF NOT EXISTS oats_kind text;
-- When FL closed the order itself because enough arrived (not Luz by hand).
-- An undone link reopens an order only while this is set and it is short again.
ALTER TABLE expected_receipts ADD COLUMN IF NOT EXISTS auto_closed_at timestamptz;
DO $$ BEGIN
    IF NOT EXISTS (SELECT 1 FROM pg_constraint WHERE conrelid='expected_receipts'::regclass
                     AND conname='expected_receipts_oats_kind_check') THEN
        ALTER TABLE expected_receipts ADD CONSTRAINT expected_receipts_oats_kind_check
            CHECK (oats_kind IS NULL OR oats_kind IN ('regular','yoshon'));
    END IF;
END $$;

CREATE TABLE IF NOT EXISTS receive_matches (
    transaction_id      integer PRIMARY KEY REFERENCES transactions(id),
    ticket_id           bigint,
    product_id          integer NOT NULL REFERENCES products(id),
    supplier_id         integer REFERENCES suppliers(id),
    po_number           text CHECK (po_number IS NULL OR char_length(po_number) BETWEEN 1 AND 100),
    po_number_norm      text,
    match_how           text NOT NULL CHECK (match_how IN ('po_number','picked','none_of_these','no_po','older_route')),
    expected_receipt_id integer REFERENCES expected_receipts(id),
    paperwork           text NOT NULL CHECK (paperwork IN ('bol_photo','no_paperwork','photo_missing')),
    no_paperwork_note   text CHECK (no_paperwork_note IS NULL OR char_length(btrim(no_paperwork_note)) >= 5),
    oats_kind           text CHECK (oats_kind IS NULL OR oats_kind IN ('regular','yoshon')),
    entered_by_actor_id integer REFERENCES actors(id),
    created_at          timestamptz NOT NULL DEFAULT clock_timestamp()
);
CREATE INDEX IF NOT EXISTS receive_matches_unmatched_idx
    ON receive_matches(created_at) WHERE expected_receipt_id IS NULL;

CREATE TABLE IF NOT EXISTS receive_order_links (
    id                  bigint GENERATED ALWAYS AS IDENTITY PRIMARY KEY,
    transaction_id      integer NOT NULL REFERENCES receive_matches(transaction_id),
    expected_receipt_id integer NOT NULL REFERENCES expected_receipts(id),
    linked_by_actor_id  integer NOT NULL REFERENCES actors(id),
    linked_at           timestamptz NOT NULL DEFAULT clock_timestamp(),
    link_note           text,
    closed_order        boolean NOT NULL DEFAULT false,
    -- Owner decision 2026-12-15: Luz or Michael may link to an order that was already
    -- closed. It stays closed, and undoing that link leaves it closed too.
    order_was_closed    boolean NOT NULL DEFAULT false,
    undone_at           timestamptz,
    undone_by_actor_id  integer REFERENCES actors(id),
    undo_note           text,
    reopened_order      boolean NOT NULL DEFAULT false,
    CONSTRAINT receive_order_links_undo_complete CHECK (
        (undone_at IS NULL AND undone_by_actor_id IS NULL AND undo_note IS NULL)
        OR (undone_at IS NOT NULL AND undone_by_actor_id IS NOT NULL
            AND char_length(btrim(undo_note)) >= 5))
);
ALTER TABLE receive_order_links ADD COLUMN IF NOT EXISTS order_was_closed boolean NOT NULL DEFAULT false;
CREATE UNIQUE INDEX IF NOT EXISTS receive_order_links_one_live_idx
    ON receive_order_links(transaction_id) WHERE undone_at IS NULL;
CREATE INDEX IF NOT EXISTS receive_order_links_order_idx
    ON receive_order_links(expected_receipt_id) WHERE undone_at IS NULL;

DO $$ DECLARE definition text; BEGIN
    SELECT pg_get_constraintdef(oid) INTO definition FROM pg_constraint
      WHERE conrelid='exceptions'::regclass AND conname='exceptions_kind_check';
    IF definition IS NULL THEN
        RAISE EXCEPTION 'exceptions kind constraint is missing';
    END IF;
    IF position('RECEIVE_PHOTO_MISSING' in definition)=0 THEN
        ALTER TABLE exceptions DROP CONSTRAINT exceptions_kind_check;
        EXECUTE 'ALTER TABLE exceptions ADD CONSTRAINT exceptions_kind_check CHECK (('
            || substring(definition from 8 for length(definition)-8) || ') OR kind = ''RECEIVE_PHOTO_MISSING'')';
    END IF;
END $$;
-- Late link and undo are attributed to the named person in actor_write_audit.
DO $$ DECLARE definition text; BEGIN
    SELECT pg_get_constraintdef(oid) INTO definition FROM pg_constraint
      WHERE conrelid='actor_write_audit'::regclass AND conname='actor_write_audit_target_table_check';
    IF definition IS NULL THEN
        RAISE EXCEPTION 'actor_write_audit target table constraint is missing';
    END IF;
    IF position('receive_order_links' in definition)=0 THEN
        ALTER TABLE actor_write_audit DROP CONSTRAINT actor_write_audit_target_table_check;
        EXECUTE 'ALTER TABLE actor_write_audit ADD CONSTRAINT actor_write_audit_target_table_check CHECK (('
            || substring(definition from 8 for length(definition)-8) || ') OR target_table = ''receive_order_links'')';
    END IF;
END $$;
CREATE UNIQUE INDEX IF NOT EXISTS exceptions_one_receive_photo_idx
    ON exceptions(transaction_id) WHERE kind='RECEIVE_PHOTO_MISSING';

ALTER TABLE receive_matches ENABLE ROW LEVEL SECURITY;
ALTER TABLE receive_order_links ENABLE ROW LEVEL SECURITY;
REVOKE ALL ON receive_matches, receive_order_links FROM PUBLIC;
DO $$ BEGIN
    IF EXISTS (SELECT 1 FROM pg_roles WHERE rolname='anon') THEN
        REVOKE ALL ON receive_matches, receive_order_links FROM anon;
    END IF;
    IF EXISTS (SELECT 1 FROM pg_roles WHERE rolname='authenticated') THEN
        REVOKE ALL ON receive_matches, receive_order_links FROM authenticated;
    END IF;
END $$;

INSERT INTO migration_markers(name) VALUES ('111_receive_po_matching') ON CONFLICT (name) DO NOTHING;
