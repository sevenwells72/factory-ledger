-- Who pressed an owner-only button (board card A35; Michael, 2026-12-15).
-- Apply as the app/table owner, port 5432, in one transaction (ON_ERROR_STOP,
-- BEGIN, SET LOCAL lock_timeout='5s', SET LOCAL statement_timeout='60s',
-- SET LOCAL search_path=public, COMMIT). Requires 061 and 105. STAGING FIRST;
-- production only with Michael's approval for that step.
--
-- What it does:
--   1. owner_decision_presses: one row for each approved extra-kosher entry
--      (KOSHER_ATTESTATION), each released hold (KOSHER_OATS_HOLD, LOT_REHOLD) and
--      each batch put back on hold (on the LOT_REHOLD item it opens): pressed by Michael himself, or by an assistant on his instruction with his
--      exact go-ahead words, and when. Rows are never changed or deleted.
--   2. Exception 144 only: the label Michael dictated on 2026-12-15. Its words are a
--      summary, stored as one (words_are_summary), next to the time the button was
--      really pressed. The exception, its note, its ticket and its approval are not
--      touched. On a database without that exception nothing is inserted.
--   3. The marker. Until it exists the application neither asks for nor shows the choice.
--
-- Older approvals and releases get no row; the application shows them as
-- "Not recorded (before December 2026 change)".
-- Safe to rerun: IF NOT EXISTS / ON CONFLICT DO NOTHING.

DO $$ BEGIN
    IF NOT EXISTS (SELECT 1 FROM migration_markers WHERE name = '105_lot_holds') THEN
        RAISE EXCEPTION '113 needs migration 105 first';
    END IF;
END $$;

-- Wait for every decision already in progress and hold new ones until this commits: a
-- decision takes ROW SHARE on exceptions before it reads the marker (owner_press._choice).
-- Reading is not blocked. If staff are saving at that moment this stops after 5 seconds
-- with nothing changed; run it again.
-- On a rerun the table is already in use, so its lock is taken together with this one and
-- without waiting: a shift confirmation that is reading choices can never deadlock with it.
DO $$ BEGIN
    IF to_regclass('owner_decision_presses') IS NULL THEN
        LOCK TABLE exceptions IN EXCLUSIVE MODE;
    ELSE
        LOCK TABLE exceptions, owner_decision_presses IN ACCESS EXCLUSIVE MODE NOWAIT;
    END IF;
END $$;

-- 1. The choice --------------------------------------------------------------------
CREATE TABLE IF NOT EXISTS owner_decision_presses (
    id bigint GENERATED ALWAYS AS IDENTITY PRIMARY KEY,
    exception_id bigint NOT NULL REFERENCES exceptions(id),
    decision text NOT NULL CHECK (decision IN ('approved', 'released', 'held_again')),
    pressed_by text NOT NULL CHECK (pressed_by IN ('michael', 'assistant')),
    go_ahead_words text,
    words_are_summary boolean NOT NULL DEFAULT false,
    source text NOT NULL DEFAULT 'button' CHECK (source IN ('button', 'label')),
    actor_id integer REFERENCES actors(id),
    pressed_at timestamptz NOT NULL DEFAULT clock_timestamp(),
    recorded_at timestamptz NOT NULL DEFAULT clock_timestamp(),
    -- A batch put back on hold and released again has both choices on one item.
    CONSTRAINT owner_press_one_per_decision UNIQUE (exception_id, decision),
    CONSTRAINT owner_press_words_check CHECK (
        (pressed_by = 'michael' AND go_ahead_words IS NULL)
        OR (pressed_by = 'assistant' AND go_ahead_words IS NOT NULL
            AND btrim(go_ahead_words, E' \t\r\n') <> '')),
    -- The button always stores exact words; only a label written afterwards may be a summary.
    CONSTRAINT owner_press_summary_check CHECK (NOT words_are_summary OR source = 'label')
);
DO $$ BEGIN
    IF NOT EXISTS (SELECT 1 FROM pg_trigger WHERE tgrelid = 'owner_decision_presses'::regclass
                     AND tgname = 'owner_press_append_only') THEN
        CREATE TRIGGER owner_press_append_only BEFORE UPDATE OR DELETE ON owner_decision_presses
            FOR EACH ROW EXECUTE FUNCTION ledger_block_append_only_change();
    END IF;
END $$;
ALTER TABLE owner_decision_presses ENABLE ROW LEVEL SECURITY;
REVOKE ALL ON owner_decision_presses FROM PUBLIC;
DO $$ BEGIN
    IF EXISTS (SELECT 1 FROM pg_roles WHERE rolname = 'anon') THEN
        REVOKE ALL ON owner_decision_presses FROM anon;
    END IF;
    IF EXISTS (SELECT 1 FROM pg_roles WHERE rolname = 'authenticated') THEN
        REVOKE ALL ON owner_decision_presses FROM authenticated;
    END IF;
END $$;

-- 2. Exception 144 -----------------------------------------------------------------
INSERT INTO owner_decision_presses(exception_id, decision, pressed_by, go_ahead_words, words_are_summary,
                                   source, actor_id, pressed_at)
SELECT id, 'approved', 'assistant',
       'Summary, not exact words: on December 4, 2026 Michael told the assistant in chat that his messenger had turned on the oven.',
       true, 'label', resolved_by_actor_id, resolved_at
  FROM exceptions
 WHERE id = 144 AND kind = 'KOSHER_ATTESTATION' AND status = 'resolved' AND resolution_kind = 'approved'
   AND receipt_number = 'MK-261203-002' AND resolution_receipt_number = 'XR-261204-001'
ON CONFLICT (exception_id, decision) DO NOTHING;

-- 3. Marker ------------------------------------------------------------------------
INSERT INTO migration_markers(name) VALUES ('113_owner_press_choice') ON CONFLICT (name) DO NOTHING;
