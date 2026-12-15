-- Reverts 113. Refuses once any owner button has been pressed with the choice: those
-- rows are evidence and are never deleted. With only the exception 144 label on
-- record the table goes and the application stops asking for (and showing) the choice.
-- Apply in one transaction, like 113. Safe to rerun.
DO $$ BEGIN
    IF to_regclass('owner_decision_presses') IS NOT NULL THEN
        -- Decisions in progress finish first and new ones wait, so none can slip in after the check.
        LOCK TABLE exceptions IN EXCLUSIVE MODE;
        LOCK TABLE owner_decision_presses IN ACCESS EXCLUSIVE MODE;
        IF EXISTS (SELECT 1 FROM owner_decision_presses WHERE source = 'button') THEN
            RAISE EXCEPTION '113 has recorded button choices; keep it';
        END IF;
    END IF;
END $$;
DELETE FROM migration_markers WHERE name = '113_owner_press_choice';
DROP TABLE IF EXISTS owner_decision_presses;
