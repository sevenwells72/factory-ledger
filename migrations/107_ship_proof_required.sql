-- Signed paperwork photo required before Shipped (requirements card 06.2;
-- build list B05). Apply as the app/table owner, port 5432, in one transaction
-- (ON_ERROR_STOP, BEGIN, SET LOCAL lock_timeout='5s', SET LOCAL
-- statement_timeout='60s', SET LOCAL search_path=public, COMMIT). Requires 074.
-- STAGING FIRST; production only with Michael's approval for that step.
--
-- What it does (the application switches on with the marker):
--   1. shipments.proof_status gains 'no_signed_copy', and shipments gains
--      no_signed_copy_note: the set choice Arturo picks when there is no signed
--      paper at all, with what happened in his own words.
--   2. exceptions gains kind NO_SIGNED_COPY: the shipment shows on Luz's review
--      list (her notice until per-person messages exist), one per shipment.
--   3. The marker. With it, a ship ticket cannot post without a signed paper
--      photo or the "no signed copy" choice, and the older direct ship routes
--      (Floor GPT commitShipOrder, /ship, /sales/orders/{id}/ship) refuse to
--      record a shipment. Before it, nothing changes.
--
-- Safe to rerun. No ledger row (transactions, transaction_lines) is read or written.

DO $$ DECLARE c record; BEGIN
    IF to_regclass('public.attachments') IS NULL THEN
        RAISE EXCEPTION '107 needs migration 074 first';
    END IF;
    FOR c IN SELECT conname, pg_get_constraintdef(oid) AS def FROM pg_constraint
              WHERE conrelid='shipments'::regclass AND contype='c'
                AND pg_get_constraintdef(oid) LIKE '%proof_status%' LOOP
        IF position('no_signed_copy' in c.def)=0 THEN
            EXECUTE format('ALTER TABLE shipments DROP CONSTRAINT %I', c.conname);
        END IF;
    END LOOP;
    IF NOT EXISTS (SELECT 1 FROM pg_constraint WHERE conrelid='shipments'::regclass AND contype='c'
                     AND pg_get_constraintdef(oid) LIKE '%no_signed_copy%') THEN
        ALTER TABLE shipments ADD CONSTRAINT shipments_proof_status_check
            CHECK (proof_status IN ('complete','photo_pending','no_signed_copy'));
    END IF;
END $$;
ALTER TABLE shipments ADD COLUMN IF NOT EXISTS no_signed_copy_note text;
DO $$ BEGIN
    IF NOT EXISTS (SELECT 1 FROM pg_constraint WHERE conrelid='shipments'::regclass
                     AND conname='shipments_no_signed_copy_note_check') THEN
        ALTER TABLE shipments ADD CONSTRAINT shipments_no_signed_copy_note_check CHECK (
            (proof_status IS DISTINCT FROM 'no_signed_copy' AND no_signed_copy_note IS NULL)
            OR (proof_status = 'no_signed_copy' AND coalesce(char_length(btrim(no_signed_copy_note)), 0) >= 5));
    END IF;
END $$;

DO $$ DECLARE definition text; BEGIN
    SELECT pg_get_constraintdef(oid) INTO definition FROM pg_constraint
      WHERE conrelid='exceptions'::regclass AND conname='exceptions_kind_check';
    IF definition IS NULL THEN
        RAISE EXCEPTION 'exceptions kind constraint is missing';
    END IF;
    IF position('NO_SIGNED_COPY' in definition)=0 THEN
        ALTER TABLE exceptions DROP CONSTRAINT exceptions_kind_check;
        EXECUTE 'ALTER TABLE exceptions ADD CONSTRAINT exceptions_kind_check CHECK (('
            || substring(definition from 8 for length(definition)-8) || ') OR kind = ''NO_SIGNED_COPY'')';
    END IF;
END $$;
CREATE UNIQUE INDEX IF NOT EXISTS exceptions_one_no_signed_copy_idx
    ON exceptions(shipment_id) WHERE kind='NO_SIGNED_COPY';

INSERT INTO migration_markers(name) VALUES ('107_ship_proof_required') ON CONFLICT (name) DO NOTHING;
