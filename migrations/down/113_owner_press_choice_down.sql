-- Reverts 113. Refuses once any owner button has been pressed with the choice: those
-- rows are evidence and are never deleted. With only the exception 144 label on
-- record the table goes and the application stops asking for (and showing) the choice.
DO $$ BEGIN
    IF EXISTS (SELECT 1 FROM owner_decision_presses WHERE source = 'button') THEN
        RAISE EXCEPTION '113 has recorded button choices; keep it';
    END IF;
END $$;
DELETE FROM migration_markers WHERE name = '113_owner_press_choice';
DROP TABLE IF EXISTS owner_decision_presses;
