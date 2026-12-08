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
--   2. kind gains 'kosher_hold'; one alert per held ticket (unique index).
--   3. The marker. Until it exists the application queues no hold emails
--      (adjustment_alerts.queue_kosher_hold) and behaves exactly as before.
--
-- Safe to rerun: IF NOT EXISTS / guarded DDL / ON CONFLICT DO NOTHING.
-- No ledger row (transactions, transaction_lines) is read or written.

ALTER TABLE adjustment_alerts ADD COLUMN IF NOT EXISTS ticket_id bigint;
ALTER TABLE adjustment_alerts ALTER COLUMN transaction_id DROP NOT NULL;

DO $$ BEGIN
    IF EXISTS (SELECT 1 FROM pg_constraint WHERE conrelid='adjustment_alerts'::regclass
                AND conname='adjustment_alerts_kind_check'
                AND pg_get_constraintdef(oid) NOT LIKE '%kosher_hold%') THEN
        ALTER TABLE adjustment_alerts DROP CONSTRAINT adjustment_alerts_kind_check;
    END IF;
    IF NOT EXISTS (SELECT 1 FROM pg_constraint WHERE conrelid='adjustment_alerts'::regclass
                    AND conname='adjustment_alerts_kind_check') THEN
        ALTER TABLE adjustment_alerts ADD CONSTRAINT adjustment_alerts_kind_check
            CHECK (kind IN ('large_adjustment', 'kosher_override', 'kosher_hold'));
    END IF;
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
