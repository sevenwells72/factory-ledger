-- Yashan season dates (requirements cards 02.5-06/-08; build list B04/B25).
-- Apply as the app/table owner, port 5432, in one transaction (ON_ERROR_STOP,
-- BEGIN, SET LOCAL lock_timeout='5s', SET LOCAL statement_timeout='60s',
-- SET LOCAL search_path=public, COMMIT). Requires 101. STAGING FIRST; production
-- only with Michael's approval for that step.
--
-- What it does:
--   1. yashan_seasons: the dates Michael sets each year. In season (from a
--      season's start date up to, not including, its end date) the kosher oats
--      rule applies: Sunshine/Setton/extra-kosher batches need Yashan oats. On
--      and after the end date, until the next start, regular oats are usable
--      for those batches too (they still draw Yashan oats first).
--      A change never edits a row: the new dates are a new row and the old row
--      is marked replaced (who, when), so every past setting stays readable.
--   2. The owner's dates. The current season starts 2026-09-25: decided by
--      the owner on 2026-12-13, not assumed. It ends 2027-04-20 (given
--      2026-12-08, kept 2026-12-13: Apr 20 itself is out of season). The next
--      one starts 2027-09-25 (its end is not set yet, so it runs until
--      Michael sets one).
--   3. The marker. Until it exists the rule applies all year (as with 101).
--
-- Safe to rerun: IF NOT EXISTS / guarded inserts / ON CONFLICT DO NOTHING.
-- No ledger row (transactions, transaction_lines) is read or written.

DO $$ BEGIN
    IF NOT EXISTS (SELECT 1 FROM migration_markers WHERE name = '101_kosher_oats_guard') THEN
        RAISE EXCEPTION '106 needs migration 101 first';
    END IF;
END $$;

CREATE TABLE IF NOT EXISTS yashan_seasons (
    id bigint GENERATED ALWAYS AS IDENTITY PRIMARY KEY,
    starts_on date NOT NULL,
    ends_on date,                                   -- NULL: end not set yet
    note text NOT NULL CHECK (char_length(btrim(note)) >= 5),
    set_by_actor_id integer REFERENCES actors(id),  -- NULL only for the seeded rows
    set_at timestamptz NOT NULL DEFAULT clock_timestamp(),
    replaced_at timestamptz,
    replaced_by_actor_id integer REFERENCES actors(id),
    CONSTRAINT yashan_seasons_order CHECK (ends_on IS NULL OR ends_on > starts_on),
    CONSTRAINT yashan_seasons_replaced_complete CHECK ((replaced_at IS NULL) = (replaced_by_actor_id IS NULL))
);
CREATE INDEX IF NOT EXISTS yashan_seasons_current_idx ON yashan_seasons (starts_on) WHERE replaced_at IS NULL;
ALTER TABLE yashan_seasons ENABLE ROW LEVEL SECURITY;
REVOKE ALL ON yashan_seasons FROM PUBLIC;

CREATE OR REPLACE FUNCTION yashan_seasons_guard() RETURNS trigger LANGUAGE plpgsql AS $$
BEGIN
    IF TG_OP = 'DELETE' THEN
        RAISE EXCEPTION 'YASHAN_SEASON_IMMUTABLE';
    END IF;
    -- The one allowed change: a current row is marked replaced, once.
    IF OLD.replaced_at IS NOT NULL OR NEW.replaced_at IS NULL
       OR (NEW.id, NEW.starts_on, NEW.ends_on, NEW.note, NEW.set_by_actor_id, NEW.set_at)
          IS DISTINCT FROM (OLD.id, OLD.starts_on, OLD.ends_on, OLD.note, OLD.set_by_actor_id, OLD.set_at) THEN
        RAISE EXCEPTION 'YASHAN_SEASON_IMMUTABLE';
    END IF;
    RETURN NEW;
END $$;
DROP TRIGGER IF EXISTS yashan_seasons_guard ON yashan_seasons;
CREATE TRIGGER yashan_seasons_guard BEFORE UPDATE OR DELETE ON yashan_seasons
    FOR EACH ROW EXECUTE FUNCTION yashan_seasons_guard();

INSERT INTO yashan_seasons(starts_on, ends_on, note)
SELECT s.starts_on, s.ends_on, s.note
FROM (VALUES
    (DATE '2026-09-25', DATE '2027-04-20',
     'Owner 2026-12-13: this season starts Sep 25, 2026 (decided by the owner, not assumed) and ends Apr 20, 2027'),
    (DATE '2027-09-25', NULL::date,
     'Owner 2026-12-08: next season starts Sep 25, 2027 (end not set yet)')) AS s(starts_on, ends_on, note)
WHERE NOT EXISTS (SELECT 1 FROM yashan_seasons);

INSERT INTO migration_markers(name) VALUES ('106_yashan_seasons') ON CONFLICT (name) DO NOTHING;
