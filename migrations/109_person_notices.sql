-- Notices for each person (owner decisions 2026-12-09, 2026-12-11 and 2026-12-14;
-- procurement/receiving plan, pull request 1).
-- Apply as the app/table owner, port 5432, in one transaction (ON_ERROR_STOP,
-- BEGIN, SET LOCAL lock_timeout='5s', SET LOCAL statement_timeout='60s',
-- SET LOCAL search_path=public, COMMIT). Needs 091 (person_choices) and 108.
-- STAGING FIRST; production only with Michael's approval for that step.
--
-- What it does:
--   1. notice_people: who gets notices by email. One row per name button:
--        Michael  -> the address that already gets his hold emails (the
--                    service's ALERT_EMAIL_TO setting, read when the email is
--                    first sent; no address is stored here)
--        Luz      -> luz@cnscoinc.com
--        Arturo   -> no email; his notices show only in his list in FL
--      Miriam has no row: she gets no notices.
--   2. notices: one row per notice per person. What happened, a link, when it
--      was read, and the email's one-copy-only send record (same rules as
--      adjustment_alerts: a fixed idempotency key, the whole email fixed at the
--      first attempt, 'unconfirmed' after 23 hours without an answer).
--      A notice that copies one of Michael's existing emails (large correction,
--      kosher override, wrong-oats hold, kosher approval) has email_status
--      'none': that email keeps coming from adjustment_alerts exactly as now.
--   3. The marker. Until it exists FL records no notice and the notices list
--      answers "not switched on yet".
--
-- Safe to rerun: IF NOT EXISTS / ON CONFLICT DO NOTHING. No DROP statement.
-- No ledger row (transactions, transaction_lines, lots) is read or written.

DO $$ BEGIN
    IF to_regclass('public.person_choices') IS NULL THEN
        RAISE EXCEPTION '109 needs migration 091 (person_choices) first';
    END IF;
END $$;

-- 1. Who gets email ---------------------------------------------------------------
CREATE TABLE IF NOT EXISTS notice_people (
    display_name text PRIMARY KEY CHECK (display_name IN ('Michael', 'Luz', 'Arturo')),
    email text CHECK (email IS NULL OR email ~ '^[^@[:space:]]+@[^@[:space:]]+\.[^@[:space:]]+$'),
    use_alert_email_to boolean NOT NULL DEFAULT false,
    updated_at timestamptz NOT NULL DEFAULT clock_timestamp(),
    CONSTRAINT notice_people_one_address CHECK (NOT (use_alert_email_to AND email IS NOT NULL))
);
ALTER TABLE notice_people ENABLE ROW LEVEL SECURITY;
REVOKE ALL ON notice_people FROM PUBLIC;

INSERT INTO notice_people (display_name, email, use_alert_email_to) VALUES
    ('Michael', NULL, true),
    ('Luz', 'luz@cnscoinc.com', false),
    ('Arturo', NULL, false)
ON CONFLICT (display_name) DO NOTHING;

-- 2. Notices ----------------------------------------------------------------------
CREATE TABLE IF NOT EXISTS notices (
    id bigint GENERATED ALWAYS AS IDENTITY PRIMARY KEY,
    recipient_actor_id integer NOT NULL REFERENCES actors(id),
    recipient_name text NOT NULL CHECK (recipient_name IN ('Michael', 'Luz', 'Arturo')),
    kind text NOT NULL CHECK (kind ~ '^[a-z][a-z0-9_]{0,39}$'),
    source_key text NOT NULL CHECK (char_length(source_key) BETWEEN 1 AND 200),
    subject text NOT NULL CHECK (char_length(btrim(subject)) BETWEEN 1 AND 300),
    body text NOT NULL CHECK (char_length(body) <= 8000),
    subject_es text CHECK (subject_es IS NULL OR char_length(btrim(subject_es)) BETWEEN 1 AND 300),
    body_es text CHECK (body_es IS NULL OR char_length(body_es) <= 8000),
    link text CHECK (link IS NULL OR (char_length(link) <= 500 AND link !~ '^[a-zA-Z][a-zA-Z0-9+.-]*:')),
    created_at timestamptz NOT NULL DEFAULT clock_timestamp(),
    read_at timestamptz,
    email_status text NOT NULL CHECK (email_status IN ('none', 'pending', 'sent', 'unconfirmed')),
    idempotency_key text NOT NULL DEFAULT ('fl-notice/' || gen_random_uuid()::text)
        CHECK (char_length(idempotency_key) BETWEEN 1 AND 256),
    message jsonb,
    attempts integer NOT NULL DEFAULT 0 CHECK (attempts >= 0),
    last_attempt_at timestamptz,
    last_error text,
    unconfirmed_since timestamptz,
    sent_at timestamptz,
    email_to text,
    provider_id text,
    CONSTRAINT notices_sent_needs_time CHECK ((email_status = 'sent') = (sent_at IS NOT NULL)),
    CONSTRAINT notices_one_per_source UNIQUE (recipient_actor_id, source_key)
);
CREATE INDEX IF NOT EXISTS notices_recipient_idx ON notices (recipient_actor_id, id DESC);
CREATE INDEX IF NOT EXISTS notices_unread_idx ON notices (recipient_actor_id) WHERE read_at IS NULL;
CREATE INDEX IF NOT EXISTS notices_email_pending_idx ON notices (id) WHERE email_status = 'pending';
ALTER TABLE notices ENABLE ROW LEVEL SECURITY;
REVOKE ALL ON notices FROM PUBLIC;

-- Supabase's Data API roles (108): nothing on either table.
DO $$ DECLARE r text; BEGIN
    FOR r IN SELECT rolname FROM pg_roles WHERE rolname IN ('anon', 'authenticated') LOOP
        EXECUTE format('REVOKE ALL ON notice_people FROM %I', r);
        EXECUTE format('REVOKE ALL ON notices FROM %I', r);
    END LOOP;
END $$;

-- 3. Marker -----------------------------------------------------------------------
INSERT INTO migration_markers(name) VALUES ('109_person_notices') ON CONFLICT (name) DO NOTHING;
