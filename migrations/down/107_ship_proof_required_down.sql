-- Reverts 107. Refuses once any shipment was recorded with "no signed copy":
-- that note is the shipment's proof record and is never deleted.
DO $$ BEGIN
    IF EXISTS (SELECT 1 FROM shipments WHERE proof_status='no_signed_copy')
       OR EXISTS (SELECT 1 FROM exceptions WHERE kind='NO_SIGNED_COPY') THEN
        RAISE EXCEPTION '107 has no-signed-copy shipments; keep it';
    END IF;
END $$;
DELETE FROM migration_markers WHERE name = '107_ship_proof_required';
DROP INDEX IF EXISTS exceptions_one_no_signed_copy_idx;
ALTER TABLE shipments DROP CONSTRAINT IF EXISTS shipments_no_signed_copy_note_check;
ALTER TABLE shipments DROP COLUMN IF EXISTS no_signed_copy_note;
ALTER TABLE shipments DROP CONSTRAINT IF EXISTS shipments_proof_status_check;
ALTER TABLE shipments ADD CONSTRAINT shipments_proof_status_check CHECK (proof_status IN ('complete','photo_pending'));
-- The exceptions kind list keeps NO_SIGNED_COPY (harmless; 084/101 precedent).
