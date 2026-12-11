-- Reverts 105 schema. Refuses while any hold exists (open or released): holds,
-- their KOSHER_OATS_HOLD exceptions and their emails are evidence and are never
-- deleted; keep 105 if any exist. With no hold on record the application goes
-- back to refusing a wrong-oats kosher batch unless overridden (101).
DO $$ BEGIN
    IF (to_regclass('public.lot_holds') IS NOT NULL AND EXISTS (SELECT 1 FROM lot_holds))
       OR EXISTS (SELECT 1 FROM exceptions WHERE kind = 'KOSHER_OATS_HOLD')
       OR EXISTS (SELECT 1 FROM adjustment_alerts WHERE kind = 'kosher_oats_hold') THEN
        RAISE EXCEPTION '105 has holds on record; keep it';
    END IF;
END $$;
DELETE FROM migration_markers WHERE name = '105_lot_holds';
DROP TRIGGER IF EXISTS lot_hold_ship_guard ON transaction_lines;
DROP FUNCTION IF EXISTS lot_hold_ship_guard();
DROP TABLE IF EXISTS lot_holds;
DROP FUNCTION IF EXISTS lot_holds_guard();
DROP INDEX IF EXISTS exceptions_one_kosher_oats_hold_idx;
-- The exceptions kind list keeps KOSHER_OATS_HOLD (harmless; 084/101 precedent).
DO $$ DECLARE kinds text[]; BEGIN
    SELECT array_agg(DISTINCT m[1]) INTO kinds
      FROM pg_constraint c, regexp_matches(pg_get_constraintdef(c.oid), '''([a-z_]+)''', 'g') AS m
     WHERE c.conrelid='adjustment_alerts'::regclass AND c.conname='adjustment_alerts_kind_check'
       AND m[1] <> 'kosher_oats_hold';
    IF kinds IS NOT NULL THEN
        ALTER TABLE adjustment_alerts DROP CONSTRAINT adjustment_alerts_kind_check;
        EXECUTE 'ALTER TABLE adjustment_alerts ADD CONSTRAINT adjustment_alerts_kind_check CHECK (kind IN ('
            || (SELECT string_agg(quote_literal(k), ', ' ORDER BY k) FROM unnest(kinds) AS k) || '))';
    END IF;
END $$;
