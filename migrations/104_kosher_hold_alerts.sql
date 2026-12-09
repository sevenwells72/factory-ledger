-- Owner email when an extra-kosher entry is HELD for Michael's approval
-- (owner decision 2026-12-03: Arturo's held Make MK-261203-002 sat unseen).
-- Apply as the app/table owner, port 5432, in one transaction (ON_ERROR_STOP,
-- BEGIN, SET LOCAL lock_timeout='5s', SET LOCAL statement_timeout='60s',
-- SET LOCAL search_path=public, COMMIT). Requires 096 and 101. STAGING FIRST;
-- production only with Michael's approval for that step.
--
-- What it does:
--   1. adjustment_alerts (the one-copy-only owner email outbox, 096/101) gains
--      `ticket_id`: a held entry has no ledger transaction yet, so its alert
--      names the held write ticket instead. transaction_id becomes nullable,
--      and a CHECK keeps exactly one subject per kind:
--        kosher_hold          -> ticket_id set, transaction_id NULL
--        every other kind     -> transaction_id set (unchanged rows qualify)
--   2. kind gains 'kosher_hold' (added to whatever kinds exist, so 105's
--      'kosher_oats_hold' survives in either order); one alert per held ticket.
--   3. The marker. Until it exists the application queues no hold emails
--      (adjustment_alerts.queue_kosher_hold) and behaves exactly as before.
--
-- Safe to rerun: IF NOT EXISTS / guarded DDL / ON CONFLICT DO NOTHING.
-- No ledger row (transactions, transaction_lines) is read or written.

ALTER TABLE adjustment_alerts ADD COLUMN IF NOT EXISTS ticket_id bigint;
ALTER TABLE adjustment_alerts ALTER COLUMN transaction_id DROP NOT NULL;

-- The kind list is extended, never rebuilt from a fixed list: migration 105
-- (PR #258) adds 'kosher_oats_hold' to the same constraint, so 104 and 105 may be
-- applied in either order, and either may be rerun, without losing a kind.
DO $$ DECLARE definition text; kinds text[]; BEGIN
    SELECT pg_get_constraintdef(oid) INTO definition FROM pg_constraint
      WHERE conrelid='adjustment_alerts'::regclass AND conname='adjustment_alerts_kind_check';
    IF definition IS NULL THEN
        RAISE EXCEPTION 'adjustment_alerts kind constraint is missing (apply 096 and 101 first)';
    END IF;
    SELECT array_agg(DISTINCT m[1]) INTO kinds FROM regexp_matches(definition, '''([a-z_]+)''', 'g') AS m;
    IF NOT ('kosher_hold' = ANY(kinds)) THEN
        kinds := array_append(kinds, 'kosher_hold');
        ALTER TABLE adjustment_alerts DROP CONSTRAINT adjustment_alerts_kind_check;
        EXECUTE 'ALTER TABLE adjustment_alerts ADD CONSTRAINT adjustment_alerts_kind_check CHECK (kind IN ('
            || (SELECT string_agg(quote_literal(k), ', ' ORDER BY k) FROM unnest(kinds) AS k) || '))';
    END IF;
END $$;

DO $$ BEGIN
    IF NOT EXISTS (SELECT 1 FROM pg_constraint WHERE conrelid='adjustment_alerts'::regclass
                    AND conname='adjustment_alerts_one_subject') THEN
        ALTER TABLE adjustment_alerts ADD CONSTRAINT adjustment_alerts_one_subject
            CHECK (CASE WHEN kind = 'kosher_hold' THEN ticket_id IS NOT NULL AND transaction_id IS NULL
                        ELSE transaction_id IS NOT NULL AND ticket_id IS NULL END);
    END IF;
END $$;

CREATE UNIQUE INDEX IF NOT EXISTS adjustment_alerts_one_kosher_hold_idx
    ON adjustment_alerts (ticket_id) WHERE kind = 'kosher_hold';

INSERT INTO migration_markers(name) VALUES ('104_kosher_hold_alerts') ON CONFLICT (name) DO NOTHING;
