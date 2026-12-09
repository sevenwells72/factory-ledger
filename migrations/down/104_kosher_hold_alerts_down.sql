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
-- Remove only 'kosher_hold'; every other kind (105's 'kosher_oats_hold' too) stays.
DO $$ DECLARE definition text; kinds text[]; BEGIN
    SELECT pg_get_constraintdef(oid) INTO definition FROM pg_constraint
      WHERE conrelid='adjustment_alerts'::regclass AND conname='adjustment_alerts_kind_check';
    IF definition IS NOT NULL THEN
        SELECT array_agg(DISTINCT m[1]) INTO kinds FROM regexp_matches(definition, '''([a-z_]+)''', 'g') AS m;
        IF 'kosher_hold' = ANY(kinds) THEN
            kinds := array_remove(kinds, 'kosher_hold');
            ALTER TABLE adjustment_alerts DROP CONSTRAINT adjustment_alerts_kind_check;
            EXECUTE 'ALTER TABLE adjustment_alerts ADD CONSTRAINT adjustment_alerts_kind_check CHECK (kind IN ('
                || (SELECT string_agg(quote_literal(k), ', ' ORDER BY k) FROM unnest(kinds) AS k) || '))';
        END IF;
    END IF;
END $$;
ALTER TABLE adjustment_alerts ALTER COLUMN transaction_id SET NOT NULL;
ALTER TABLE adjustment_alerts DROP COLUMN IF EXISTS ticket_id;
