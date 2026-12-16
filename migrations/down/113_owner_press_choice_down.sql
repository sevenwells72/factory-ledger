-- Reverts 113. Refuses once any owner button has been pressed with the choice: those
-- rows are evidence and are never deleted. With only the exception 144 label on
-- record the table goes and the application stops asking for (and showing) the choice.
-- Apply in one transaction, like 113. Safe to rerun.
DO $$ BEGIN
    IF to_regclass('owner_decision_presses') IS NOT NULL THEN
        -- Everything the DROP below needs, taken at once and without waiting: no choice can slip
        -- in after the check, and this never waits while holding a lock, so it cannot deadlock
        -- with a decision or a shift confirmation. If someone is using FL at that moment it
        -- stops (lock_not_available) with nothing changed; run it again.
        LOCK TABLE exceptions, actors, owner_decision_presses IN ACCESS EXCLUSIVE MODE NOWAIT;
        IF EXISTS (SELECT 1 FROM owner_decision_presses WHERE source = 'button') THEN
            RAISE EXCEPTION '113 has recorded button choices; keep it';
        END IF;
    END IF;
END $$;
DELETE FROM migration_markers WHERE name = '113_owner_press_choice';
DROP TABLE IF EXISTS owner_decision_presses;
