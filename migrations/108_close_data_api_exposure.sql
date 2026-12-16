-- Close the Supabase Data API on the public schema (2026-12-10).
--
-- Why: Supabase serves every table and view in `public` over a web address
-- (the Data API) to the roles `anon` and `authenticated`. Factory Ledger never
-- uses that door: the backend talks to Postgres directly as the table owner.
-- But Supabase grants both roles full rights on every new table by default, so
-- any table whose migration did not switch on row level security was readable
-- and writable through that door by anyone holding the project's public key.
-- On production that was 57 tables (actors, oauth_tokens, customers, suppliers,
-- sales orders, transactions, lots, the nine _backup_20260305_* tables) and all
-- 18 views.
--
-- What this does. Two locks on every object, plus the default that caused it:
--   1. Row level security ON for every table in public that lacks it. Not
--      FORCED: the table owner (the backend's `postgres` login) bypasses it, as
--      it already does on the tables that have had it since migration 056. No
--      policies are added, so every other role sees no rows.
--   2. Every view in public runs with the caller's rights (security_invoker),
--      not its owner's, so a view can never show rows the caller cannot read.
--   3. anon, authenticated and PUBLIC lose every privilege on every table,
--      view and sequence in public, and EXECUTE on Factory Ledger's own
--      functions (pg_trgm's functions are left alone).
--   4. Tables, sequences and functions created from now on by the role that
--      runs this file are no longer granted to anon / authenticated.
--   5. A self-check: if anything in public is still reachable, the whole
--      migration fails and nothing is changed.
--
-- What it does not do: no table is dropped (the _backup_20260305_* tables stay),
-- no row is read or changed, service_role is untouched (Supabase Storage uses
-- it), no view is dropped or recreated (permanent rule 11).
--
-- LATER MIGRATIONS: `CREATE OR REPLACE VIEW` silently clears security_invoker.
-- Write `CREATE OR REPLACE VIEW name WITH (security_invoker = true) AS ...`.
-- tests/test_close_data_api_exposure_108.py checks every later migration.
--
-- Idempotent. Apply with owner approval, as the table owner (postgres), over
-- port 5432, in one transaction. Steps 1 and 2 take a brief exclusive lock on
-- each table and view; the file sets its own 5-second lock_timeout, so if a
-- table is busy it fails cleanly and can simply be run again.
DO $$
DECLARE
    obj record;
    r text;
    api_roles text[] := ARRAY(SELECT rolname::text FROM pg_roles
                              WHERE rolname IN ('anon', 'authenticated') ORDER BY 1);
    leftover text;
BEGIN
    -- Never queue behind the floor: give up (and change nothing) if a table is
    -- busy for 5 seconds. Lasts for this transaction only.
    PERFORM set_config('lock_timeout', '5s', true);

    -- 1. Row level security on every table that lacks it.
    FOR obj IN
        SELECT c.relname FROM pg_class c
        WHERE c.relnamespace = 'public'::regnamespace AND c.relkind IN ('r', 'p')
          AND NOT c.relrowsecurity
          AND NOT EXISTS (SELECT 1 FROM pg_depend d WHERE d.classid = 'pg_class'::regclass
                          AND d.objid = c.oid AND d.deptype = 'e')
        ORDER BY c.relname
    LOOP
        EXECUTE format('ALTER TABLE public.%I ENABLE ROW LEVEL SECURITY', obj.relname);
    END LOOP;

    -- 2. Views run with the caller's rights.
    FOR obj IN
        SELECT c.relname FROM pg_class c
        WHERE c.relnamespace = 'public'::regnamespace AND c.relkind = 'v'
          AND NOT EXISTS (SELECT 1 FROM pg_options_to_table(c.reloptions) o
                          WHERE o.option_name = 'security_invoker' AND o.option_value::boolean)
          AND NOT EXISTS (SELECT 1 FROM pg_depend d WHERE d.classid = 'pg_class'::regclass
                          AND d.objid = c.oid AND d.deptype = 'e')
        ORDER BY c.relname
    LOOP
        EXECUTE format('ALTER VIEW public.%I SET (security_invoker = true)', obj.relname);
    END LOOP;

    -- 3. Nothing for PUBLIC, anon or authenticated. ("ALL TABLES" covers views.)
    REVOKE ALL ON ALL TABLES IN SCHEMA public FROM PUBLIC;
    REVOKE ALL ON ALL SEQUENCES IN SCHEMA public FROM PUBLIC;
    FOREACH r IN ARRAY api_roles LOOP
        EXECUTE format('REVOKE ALL ON ALL TABLES IN SCHEMA public FROM %I', r);
        EXECUTE format('REVOKE ALL ON ALL SEQUENCES IN SCHEMA public FROM %I', r);
        -- 4. Supabase's default: new objects in public are granted to these roles.
        EXECUTE format('ALTER DEFAULT PRIVILEGES IN SCHEMA public REVOKE ALL ON TABLES FROM %I', r);
        EXECUTE format('ALTER DEFAULT PRIVILEGES IN SCHEMA public REVOKE ALL ON SEQUENCES FROM %I', r);
        EXECUTE format('ALTER DEFAULT PRIVILEGES IN SCHEMA public REVOKE ALL ON FUNCTIONS FROM %I', r);
    END LOOP;
    FOR obj IN
        SELECT p.oid::regprocedure::text AS signature FROM pg_proc p
        WHERE p.pronamespace = 'public'::regnamespace
          AND NOT EXISTS (SELECT 1 FROM pg_depend d WHERE d.classid = 'pg_proc'::regclass
                          AND d.objid = p.oid AND d.deptype = 'e')
        ORDER BY 1
    LOOP
        EXECUTE format('REVOKE ALL ON ROUTINE %s FROM PUBLIC', obj.signature);
        FOREACH r IN ARRAY api_roles LOOP
            EXECUTE format('REVOKE ALL ON ROUTINE %s FROM %I', obj.signature, r);
        END LOOP;
    END LOOP;

    -- 5. Self-check. Any failure rolls the whole migration back.
    SELECT string_agg(c.relname, ', ' ORDER BY c.relname) INTO leftover FROM pg_class c
    WHERE c.relnamespace = 'public'::regnamespace AND c.relkind IN ('r', 'p')
      AND NOT c.relrowsecurity
      AND NOT EXISTS (SELECT 1 FROM pg_depend d WHERE d.classid = 'pg_class'::regclass
                      AND d.objid = c.oid AND d.deptype = 'e');
    IF leftover IS NOT NULL THEN
        RAISE EXCEPTION '108: row level security is still off on: %', leftover;
    END IF;

    SELECT string_agg(c.relname, ', ' ORDER BY c.relname) INTO leftover FROM pg_class c
    WHERE c.relnamespace = 'public'::regnamespace AND c.relkind = 'v'
      AND NOT EXISTS (SELECT 1 FROM pg_options_to_table(c.reloptions) o
                      WHERE o.option_name = 'security_invoker' AND o.option_value::boolean)
      AND NOT EXISTS (SELECT 1 FROM pg_depend d WHERE d.classid = 'pg_class'::regclass
                      AND d.objid = c.oid AND d.deptype = 'e');
    IF leftover IS NOT NULL THEN
        RAISE EXCEPTION '108: these views still run with their owner''s rights: %', leftover;
    END IF;

    FOREACH r IN ARRAY api_roles LOOP
        SELECT string_agg(c.relname, ', ' ORDER BY c.relname) INTO leftover FROM pg_class c
        WHERE c.relnamespace = 'public'::regnamespace
          AND NOT EXISTS (SELECT 1 FROM pg_depend d WHERE d.classid = 'pg_class'::regclass
                          AND d.objid = c.oid AND d.deptype = 'e')
          AND CASE
                WHEN c.relkind IN ('r', 'p', 'v', 'm', 'f') THEN has_table_privilege(
                    r, c.oid, 'SELECT,INSERT,UPDATE,DELETE,TRUNCATE,REFERENCES,TRIGGER')
                WHEN c.relkind = 'S' THEN has_sequence_privilege(r, c.oid, 'USAGE,SELECT,UPDATE')
                ELSE false
              END;
        IF leftover IS NOT NULL THEN
            RAISE EXCEPTION '108: role % still has privileges on: %', r, leftover;
        END IF;

        SELECT string_agg(p.oid::regprocedure::text, ', ' ORDER BY p.oid::regprocedure::text) INTO leftover
        FROM pg_proc p
        WHERE p.pronamespace = 'public'::regnamespace
          AND NOT EXISTS (SELECT 1 FROM pg_depend d WHERE d.classid = 'pg_proc'::regclass
                          AND d.objid = p.oid AND d.deptype = 'e')
          AND has_function_privilege(r, p.oid, 'EXECUTE');
        IF leftover IS NOT NULL THEN
            RAISE EXCEPTION '108: role % can still run: %', r, leftover;
        END IF;

        SELECT string_agg(d.defaclobjtype::text, ', ' ORDER BY d.defaclobjtype::text) INTO leftover
        FROM pg_default_acl d, aclexplode(d.defaclacl) a
        WHERE d.defaclnamespace = 'public'::regnamespace
          AND d.defaclrole = (SELECT oid FROM pg_roles WHERE rolname = current_user)
          AND a.grantee = (SELECT oid FROM pg_roles WHERE rolname = r);
        IF leftover IS NOT NULL THEN
            RAISE EXCEPTION '108: new objects made by % would still be granted to % (object types: %)',
                current_user, r, leftover;
        END IF;
    END LOOP;
END $$;
INSERT INTO migration_markers(name) VALUES ('108_close_data_api_exposure') ON CONFLICT(name) DO NOTHING;
