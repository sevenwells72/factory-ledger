-- B15, #439 and #441. Apply as table owner in a single transaction after 109.
-- The existing add-only table retains the actor and timestamp. For a notice_people
-- edit target_id is the recipient's actor id. No existing address is copied.
ALTER TABLE actor_write_audit
    ADD COLUMN IF NOT EXISTS previous_email text,
    ADD COLUMN IF NOT EXISTS new_email text;

-- Preserve every previously permitted audit target, including other release groups.
DO $$ DECLARE definition text; BEGIN
    SELECT pg_get_constraintdef(oid) INTO definition FROM pg_constraint
      WHERE conrelid='actor_write_audit'::regclass AND conname='actor_write_audit_target_table_check';
    IF definition IS NULL THEN
        RAISE EXCEPTION 'actor_write_audit target table constraint is missing';
    END IF;
    IF position('notice_people' in definition)=0 THEN
        ALTER TABLE actor_write_audit DROP CONSTRAINT actor_write_audit_target_table_check;
        EXECUTE 'ALTER TABLE actor_write_audit ADD CONSTRAINT actor_write_audit_target_table_check CHECK (('
            || substring(definition from 8 for length(definition)-8) || ') OR target_table = ''notice_people'')';
    END IF;
END $$;

INSERT INTO migration_markers(name) VALUES ('182_contact_audit') ON CONFLICT (name) DO NOTHING;
