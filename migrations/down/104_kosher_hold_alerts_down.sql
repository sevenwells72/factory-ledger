-- Reverts 104. Refuses while any hold email exists: it is evidence that the owner
-- was told, and is never deleted. Keep 104 if any exist.
DO $$ BEGIN
    IF EXISTS (SELECT 1 FROM adjustment_alerts WHERE kind = 'kosher_hold') THEN
        RAISE EXCEPTION '104 has history (kosher hold emails); keep it';
    END IF;
END $$;
DELETE FROM migration_markers WHERE name = '104_kosher_hold_alerts';
DROP INDEX IF EXISTS adjustment_alerts_one_kosher_hold_idx;
ALTER TABLE adjustment_alerts DROP CONSTRAINT IF EXISTS adjustment_alerts_one_subject;
ALTER TABLE adjustment_alerts DROP CONSTRAINT IF EXISTS adjustment_alerts_kind_check;
ALTER TABLE adjustment_alerts ADD CONSTRAINT adjustment_alerts_kind_check
    CHECK (kind IN ('large_adjustment', 'kosher_override'));
ALTER TABLE adjustment_alerts ALTER COLUMN transaction_id SET NOT NULL;
ALTER TABLE adjustment_alerts DROP COLUMN IF EXISTS ticket_id;
