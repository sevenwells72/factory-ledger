"""Migration 108: nothing in `public` is reachable through the Supabase Data API.

Supabase serves the public schema over the web to the roles `anon` and
`authenticated`, and grants both of them every new table by default. The local
test database has neither role, so each test first gives it Supabase's shape
(both roles, full grants, the same default grants) inside the test transaction,
then applies the migration. Everything, the roles included, rolls back with the test.
"""
import re
from pathlib import Path
from uuid import uuid4

import psycopg2
import pytest

ROOT = Path(__file__).parents[1]
UP = ROOT / 'migrations/108_close_data_api_exposure.sql'
DOWN = ROOT / 'migrations/down/108_close_data_api_exposure_down.sql'
MARKER = '108_close_data_api_exposure'
API_ROLES = ('anon', 'authenticated')

NOT_EXTENSION = """NOT EXISTS (SELECT 1 FROM pg_depend d WHERE d.classid = '{catalog}'::regclass
                               AND d.objid = {alias}.oid AND d.deptype = 'e')"""
REL_NOT_EXT = NOT_EXTENSION.format(catalog='pg_class', alias='c')
PROC_NOT_EXT = NOT_EXTENSION.format(catalog='pg_proc', alias='p')


def _supabase_like(cur):
    """Both API roles exist and hold everything, as on a Supabase project.

    The down file runs first so the starting point is the same whether or not the
    test database already carries migration 108.
    """
    cur.execute(DOWN.read_text())
    for role in API_ROLES:
        cur.execute('SELECT 1 FROM pg_roles WHERE rolname = %s', (role,))
        if not cur.fetchone():
            cur.execute(f'CREATE ROLE {role} NOLOGIN NOSUPERUSER NOBYPASSRLS')
        cur.execute(f'GRANT USAGE ON SCHEMA public TO {role}')
        cur.execute(f'GRANT ALL ON ALL TABLES IN SCHEMA public TO {role}')
        cur.execute(f'GRANT ALL ON ALL SEQUENCES IN SCHEMA public TO {role}')
        cur.execute(f'GRANT EXECUTE ON ALL FUNCTIONS IN SCHEMA public TO {role}')
        for kind in ('TABLES', 'SEQUENCES', 'FUNCTIONS'):
            cur.execute(f'ALTER DEFAULT PRIVILEGES IN SCHEMA public GRANT ALL ON {kind} TO {role}')


def _apply(cur, path):
    cur.execute(path.read_text())


def _as(cur, role, sql):
    """Run one statement as `role`; return its rows, or the error it raised."""
    cur.execute('SAVEPOINT as_role')
    try:
        cur.execute(f'SET LOCAL ROLE {role}')
        cur.execute(sql)
        rows = cur.fetchall()
        cur.execute('RESET ROLE')
        cur.execute('RELEASE SAVEPOINT as_role')
        return rows
    except psycopg2.Error as exc:
        cur.execute('ROLLBACK TO SAVEPOINT as_role')
        cur.execute('RELEASE SAVEPOINT as_role')
        cur.execute('RESET ROLE')
        return exc


def _names(cur, sql, args=None):
    cur.execute(sql, args)
    return [row['name'] for row in cur.fetchall()]


def _tables_without_rls(cur):
    return _names(cur, f"""SELECT c.relname AS name FROM pg_class c
        WHERE c.relnamespace = 'public'::regnamespace AND c.relkind IN ('r', 'p')
          AND NOT c.relrowsecurity AND {REL_NOT_EXT} ORDER BY 1""")


def _views_on_owner_rights(cur):
    return _names(cur, f"""SELECT c.relname AS name FROM pg_class c
        WHERE c.relnamespace = 'public'::regnamespace AND c.relkind = 'v' AND {REL_NOT_EXT}
          AND NOT EXISTS (SELECT 1 FROM pg_options_to_table(c.reloptions) o
                          WHERE o.option_name = 'security_invoker' AND o.option_value::boolean)
        ORDER BY 1""")


def _reachable(cur, role):
    """Every table, view, sequence or own function in public the role can touch."""
    relations = _names(cur, f"""SELECT c.relname AS name FROM pg_class c
        WHERE c.relnamespace = 'public'::regnamespace AND {REL_NOT_EXT}
          AND CASE WHEN c.relkind IN ('r', 'p', 'v', 'm', 'f') THEN has_table_privilege(
                        %s, c.oid, 'SELECT,INSERT,UPDATE,DELETE,TRUNCATE,REFERENCES,TRIGGER')
                   WHEN c.relkind = 'S' THEN has_sequence_privilege(%s, c.oid, 'USAGE,SELECT,UPDATE')
                   ELSE false END
        ORDER BY 1""", (role, role))
    functions = _names(cur, f"""SELECT p.oid::regprocedure::text AS name FROM pg_proc p
        WHERE p.pronamespace = 'public'::regnamespace AND {PROC_NOT_EXT}
          AND has_function_privilege(%s, p.oid, 'EXECUTE') ORDER BY 1""", (role,))
    return relations + functions


@pytest.mark.db
def test_the_supabase_shape_really_is_open_before_the_migration(db_cursor):
    # Guards the tests below against passing for nothing.
    _supabase_like(db_cursor)
    assert 'transactions' in _tables_without_rls(db_cursor)
    assert 'lot_balances' in _views_on_owner_rights(db_cursor)
    for role in API_ROLES:
        assert isinstance(_as(db_cursor, role, 'SELECT count(*) AS n FROM transactions'), list)
        assert isinstance(_as(db_cursor, role, 'SELECT count(*) AS n FROM lot_balances'), list)
        assert isinstance(_as(db_cursor, role, "SELECT supplier_name_norm('A') AS n"), list)


@pytest.mark.db
def test_migration_closes_every_table_view_sequence_and_function(db_cursor):
    _supabase_like(db_cursor)
    db_cursor.execute("""SELECT relname AS name FROM pg_class
        WHERE relnamespace = 'public'::regnamespace AND relkind IN ('r', 'p') AND relrowsecurity""")
    already_on = {row['name'] for row in db_cursor.fetchall()}

    _apply(db_cursor, UP)

    assert _tables_without_rls(db_cursor) == []
    assert _views_on_owner_rights(db_cursor) == []
    for role in API_ROLES:
        assert _reachable(db_cursor, role) == []
    # Not forced anywhere: the owning backend role keeps bypassing it.
    assert _names(db_cursor, """SELECT relname AS name FROM pg_class
        WHERE relnamespace = 'public'::regnamespace AND relforcerowsecurity""") == []
    # No policy was added, and tables that already had it are untouched.
    db_cursor.execute("SELECT count(*) AS n FROM pg_policies WHERE schemaname = 'public'")
    assert db_cursor.fetchone()['n'] == 0
    assert 'write_tickets' in already_on
    db_cursor.execute('SELECT count(*) AS n FROM migration_markers WHERE name = %s', (MARKER,))
    assert db_cursor.fetchone()['n'] == 1

    for role in API_ROLES:
        for sql in ('SELECT count(*) FROM transactions', 'SELECT count(*) FROM actors',
                    'SELECT count(*) FROM oauth_tokens', 'SELECT count(*) FROM lot_balances',
                    'SELECT count(*) FROM ledger_current_transactions',
                    'SELECT count(*) FROM _backup_20260305_transactions',
                    "INSERT INTO transactions(type, notes) VALUES ('receive', 'forged')",
                    'TRUNCATE transactions CASCADE',
                    "SELECT nextval('transactions_id_seq')",
                    "SELECT supplier_name_norm('A')"):
            outcome = _as(db_cursor, role, sql)
            assert isinstance(outcome, psycopg2.errors.InsufficientPrivilege), (role, sql, outcome)


@pytest.mark.db
def test_no_table_is_dropped_and_no_row_changes(db_cursor):
    _supabase_like(db_cursor)
    db_cursor.execute("INSERT INTO transactions(type, notes) VALUES ('receive', '108 probe')")

    def snapshot():
        db_cursor.execute("""SELECT c.relname AS name, c.relkind AS kind FROM pg_class c
            WHERE c.relnamespace = 'public'::regnamespace AND c.relkind IN ('r', 'p', 'v', 'S')
            ORDER BY 1""")
        objects = [(row['name'], row['kind']) for row in db_cursor.fetchall()]
        db_cursor.execute('SELECT count(*) AS n FROM transactions')
        rows = db_cursor.fetchone()['n']
        db_cursor.execute("SELECT pg_get_viewdef('public.ledger_current_transactions'::regclass) AS d")
        return objects, rows, db_cursor.fetchone()['d']

    before = snapshot()
    _apply(db_cursor, UP)
    assert snapshot() == before
    assert sum(1 for name, _ in before[0] if name.startswith('_backup_20260305_')) == 9


@pytest.mark.db
def test_each_lock_holds_on_its_own(db_cursor):
    """If a grant ever comes back, row level security and caller-rights views still hold."""
    _supabase_like(db_cursor)
    db_cursor.execute("INSERT INTO transactions(type, notes) VALUES ('receive', '108 probe')")
    _apply(db_cursor, UP)

    # A view granted back shows nothing: it runs as the caller, who cannot read its tables.
    db_cursor.execute('GRANT SELECT ON ledger_current_transactions, lot_balances TO anon')
    for view in ('ledger_current_transactions', 'lot_balances'):
        outcome = _as(db_cursor, 'anon', f'SELECT count(*) FROM {view}')
        assert isinstance(outcome, psycopg2.errors.InsufficientPrivilege), (view, outcome)

    # A table granted back shows no rows and takes no writes: there is no policy.
    db_cursor.execute('GRANT ALL ON transactions TO anon')
    db_cursor.execute('GRANT ALL ON SEQUENCE transactions_id_seq TO anon')
    assert _as(db_cursor, 'anon', 'SELECT count(*) AS n FROM transactions')[0]['n'] == 0
    outcome = _as(db_cursor, 'anon', "INSERT INTO transactions(type, notes) VALUES ('receive', 'forged')")
    assert isinstance(outcome, psycopg2.Error) and 'row-level security' in str(outcome)

    # The owner still reads and writes, even as a plain role with no bypass attribute.
    backend = f'fl108_backend_{uuid4().hex[:8]}'
    db_cursor.execute(f'CREATE ROLE {backend} NOLOGIN NOSUPERUSER NOBYPASSRLS')
    db_cursor.execute(f'GRANT USAGE ON SCHEMA public TO {backend}')
    db_cursor.execute(f'ALTER TABLE transactions OWNER TO {backend}')
    db_cursor.execute(f'ALTER SEQUENCE transactions_id_seq OWNER TO {backend}')
    assert _as(db_cursor, backend, 'SELECT count(*) AS n FROM transactions')[0]['n'] >= 1
    written = _as(db_cursor, backend,
                  "INSERT INTO transactions(type, notes) VALUES ('receive', '108 owner') RETURNING id")
    assert isinstance(written, list) and written[0]['id']


@pytest.mark.db
def test_tables_created_afterwards_are_private_by_default(db_cursor):
    _supabase_like(db_cursor)
    token = uuid4().hex[:8]
    db_cursor.execute(f'CREATE TABLE public.fl108_before_{token} (id serial PRIMARY KEY)')
    db_cursor.execute("SELECT has_table_privilege('anon', %s, 'SELECT') AS open",
                      (f'public.fl108_before_{token}',))
    assert db_cursor.fetchone()['open'] is True  # Supabase's default, reproduced
    db_cursor.execute(f'DROP TABLE public.fl108_before_{token}')

    _apply(db_cursor, UP)

    db_cursor.execute(f'CREATE TABLE public.fl108_after_{token} (id serial PRIMARY KEY)')
    db_cursor.execute(f"""CREATE FUNCTION public.fl108_fn_{token}() RETURNS int
        LANGUAGE sql AS 'SELECT 1'""")
    for role in API_ROLES:
        db_cursor.execute("""SELECT has_table_privilege(%s, %s, 'SELECT,INSERT,UPDATE,DELETE') AS tbl,
                                    has_sequence_privilege(%s, %s, 'USAGE,SELECT') AS seq""",
                          (role, f'public.fl108_after_{token}', role, f'public.fl108_after_{token}_id_seq'))
        assert dict(db_cursor.fetchone()) == {'tbl': False, 'seq': False}
    # A new function keeps only Postgres's own PUBLIC default; nothing is granted by name.
    db_cursor.execute("""SELECT count(*) AS n FROM pg_proc p, aclexplode(p.proacl) a
        WHERE p.proname = %s AND a.grantee IN (SELECT oid FROM pg_roles WHERE rolname = ANY(%s))""",
                      (f'fl108_fn_{token}', list(API_ROLES)))
    assert db_cursor.fetchone()['n'] == 0


@pytest.mark.db
def test_running_it_twice_changes_nothing(db_cursor):
    _supabase_like(db_cursor)
    _apply(db_cursor, UP)

    def state():
        db_cursor.execute("""SELECT c.relname AS name, c.relrowsecurity AS rls, c.reloptions::text AS opts,
                                    c.relacl::text AS acl FROM pg_class c
            WHERE c.relnamespace = 'public'::regnamespace ORDER BY 1""")
        relations = [tuple(row.values()) for row in db_cursor.fetchall()]
        db_cursor.execute('SELECT count(*) AS n FROM migration_markers WHERE name = %s', (MARKER,))
        return relations, db_cursor.fetchone()['n']

    once = state()
    _apply(db_cursor, UP)
    assert state() == once
    assert once[1] == 1


@pytest.mark.db
def test_works_on_a_database_without_the_supabase_roles(db_cursor):
    db_cursor.execute("SELECT count(*) AS n FROM pg_roles WHERE rolname = ANY(%s)", (list(API_ROLES),))
    if db_cursor.fetchone()['n']:
        pytest.skip('this Postgres already has the Supabase API roles')
    _apply(db_cursor, UP)
    assert _tables_without_rls(db_cursor) == []
    assert _views_on_owner_rights(db_cursor) == []


@pytest.mark.db
def test_down_restores_behaviour_but_never_reopens_the_api_then_up_again(db_cursor):
    _supabase_like(db_cursor)
    _apply(db_cursor, UP)
    _apply(db_cursor, DOWN)

    off = set(_tables_without_rls(db_cursor))
    assert {'transactions', 'actors', 'oauth_tokens', '_backup_20260305_lots'} <= off
    assert 'write_tickets' not in off  # had it before 108; the down leaves it on
    assert 'lot_balances' in _views_on_owner_rights(db_cursor)
    db_cursor.execute('SELECT count(*) AS n FROM migration_markers WHERE name = %s', (MARKER,))
    assert db_cursor.fetchone()['n'] == 0
    # The down never hands the tables back to the API roles.
    for role in API_ROLES:
        outcome = _as(db_cursor, role, 'SELECT count(*) FROM transactions')
        assert isinstance(outcome, psycopg2.errors.InsufficientPrivilege)

    _apply(db_cursor, UP)
    assert _tables_without_rls(db_cursor) == []
    assert _views_on_owner_rights(db_cursor) == []
    for role in API_ROLES:
        assert _reachable(db_cursor, role) == []


def _sql_without_comments(text):
    return re.sub(r'--[^\n]*', '', text)


VIEW_STATEMENT = re.compile(r'CREATE\s+(?:OR\s+REPLACE\s+)?VIEW\b.*?\bAS\b', re.I | re.S)


def _views_missing_caller_rights(sql):
    return [m.group(0) for m in VIEW_STATEMENT.finditer(_sql_without_comments(sql))
            if 'security_invoker' not in m.group(0).lower()]


def test_the_view_check_itself_catches_a_plain_replace():
    bad = 'CREATE OR REPLACE VIEW public.lot_balances AS SELECT 1;'
    good = 'CREATE OR REPLACE VIEW public.lot_balances WITH (security_invoker = true) AS SELECT 1;'
    assert _views_missing_caller_rights(bad) and not _views_missing_caller_rights(good)
    assert not _views_missing_caller_rights('-- CREATE OR REPLACE VIEW x AS SELECT 1')


def test_later_migrations_keep_views_on_the_callers_rights():
    """CREATE OR REPLACE VIEW clears security_invoker unless the statement repeats it."""
    offenders = {}
    for path in sorted((ROOT / 'migrations').glob('[0-9][0-9][0-9]_*.sql')):
        if int(path.name[:3]) <= 108:
            continue
        missing = _views_missing_caller_rights(path.read_text())
        if missing:
            offenders[path.name] = missing
    assert not offenders, (
        'Write CREATE OR REPLACE VIEW name WITH (security_invoker = true) AS ... '
        f'(migration 108): {offenders}')


def test_the_migration_drops_nothing_and_recreates_no_view():
    sql = _sql_without_comments(UP.read_text()).upper()
    for forbidden in ('DROP ', 'DELETE ', 'TRUNCATE ', 'FORCE ROW LEVEL SECURITY',
                      'CREATE OR REPLACE VIEW', 'CREATE VIEW', 'CREATE POLICY', 'SERVICE_ROLE'):
        assert forbidden not in sql, forbidden
    down = _sql_without_comments(DOWN.read_text()).upper()
    for forbidden in ('DROP ', 'TRUNCATE ', 'TO ANON', 'TO AUTHENTICATED', 'DEFAULT PRIVILEGES'):
        assert forbidden not in down, forbidden
