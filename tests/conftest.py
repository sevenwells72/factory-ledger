"""Pytest fixtures for Factory Ledger tests.

DATABASE POLICY (2026-06-10): tests run against TEST_DATABASE_URL ONLY.
The old silent fallback to DATABASE_URL (production) is gone.

Execution order matters and is enforced by doing all of this at conftest
import time, BEFORE any test module imports `main`:

  1. TEST_DATABASE_URL itself is validated against the production host list.
     If it points at production, the whole session aborts (pytest.exit) —
     it does not skip, it REFUSES to run.
  2. Only after the guard passes is TEST_DATABASE_URL copied into
     os.environ["DATABASE_URL"], so `main` (which reads DATABASE_URL at
     import) connects to the test database.
  3. If TEST_DATABASE_URL is not set, DATABASE_URL is scrubbed from the
     environment entirely so no test can accidentally reach production;
     DB-backed tests skip with instructions.

Setup for the local test database: scripts/setup_test_db.sh
Typical run (sets the local test URL and applies the Homebrew expat workaround
only if the pinned interpreter needs it):
    scripts/run_tests.sh

Every test that needs a database connection uses the `db_cursor` fixture
(rolls back on teardown), or the `client` fixture (FastAPI TestClient whose
DB writes are rolled back via a savepoint-proxied connection).
"""

import os
import sys

# ─────────────────────────────────────────────────────────────────
# Interpreter guard — MUST stay at the very top, before anything else
# ─────────────────────────────────────────────────────────────────
# On Python 3.14 this repo's suite has exited 0 with ZERO tests collected —
# a green run that tested nothing. Until that is diagnosed and fixed, the
# suite only runs on the pinned interpreter series. Use the repo runner:
#     scripts/run_tests.sh   (uses .venv-test Python 3.12 — see
#     CHANGE_LOG.md 2026-08-20; recreate with python3.12 -m venv .venv-test)
assert sys.version_info < (3, 13), (
    "REFUSING TO RUN: Python "
    f"{sys.version_info.major}.{sys.version_info.minor} interpreter detected. "
    "This suite is pinned to Python 3.12: on 3.14, pytest has exited 0 with "
    "ZERO tests collected (green-on-nothing hazard). Run via the pinned test "
    "runner: scripts/run_tests.sh (rebuild: python3.12 -m venv .venv-test)."
)

from pathlib import Path
from urllib.parse import urlparse

import pytest

# Make main.py importable from tests/
ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))


# ─────────────────────────────────────────────────────────────────
# Production guard — runs at conftest import, before main is imported
# ─────────────────────────────────────────────────────────────────

# Hosts/markers that identify the production database. The Supabase project
# ref is included so even a direct (non-pooler) connection string is caught.
_PROD_URL_MARKERS = (
    "supabase.com",
    "supabase.co",
    "vrafvwcdpcijvxdvefpr",  # Supabase project ref (production)
)


def _production_match(url: str) -> str | None:
    """Return a human-readable reason if `url` points at production."""
    if not url:
        return None
    host = (urlparse(url).hostname or "").lower()
    for marker in _PROD_URL_MARKERS:
        if marker in host or marker in url.lower():
            return f"matches production marker '{marker}'"
    # Also refuse if it shares a host with whatever DATABASE_URL held when
    # the session started (belt and braces for a renamed prod project).
    prod_url = os.environ.get("DATABASE_URL", "")
    prod_host = (urlparse(prod_url).hostname or "").lower()
    if prod_host and host == prod_host:
        return f"host '{host}' equals the host of the pre-existing DATABASE_URL"
    return None


_TEST_URL = (os.environ.get("TEST_DATABASE_URL") or "").strip()

if _TEST_URL:
    _reason = _production_match(_TEST_URL)
    if _reason:
        pytest.exit(
            "REFUSING TO RUN: TEST_DATABASE_URL points at the PRODUCTION "
            f"database ({_reason}). Point it at a local test database — "
            "see scripts/setup_test_db.sh.",
            returncode=4,
        )
    # Guard passed — only now may the test process see this URL as its
    # DATABASE_URL (main.py reads it at import time).
    os.environ["DATABASE_URL"] = _TEST_URL
    os.environ.setdefault("API_KEY", "test-api-key")
    os.environ.setdefault("DASHBOARD_API_KEY", "test-dashboard-key")
else:
    # No test DB configured: scrub DATABASE_URL so nothing in the test
    # process can ever connect to production by accident.
    os.environ.pop("DATABASE_URL", None)


def _connection_url():
    return _TEST_URL or None


def scratch_database_prefix(default):
    """Allow a run-specific prefix for every disposable test database."""
    import re

    prefix = os.environ.get("TEST_DB_PREFIX", default)
    if not re.fullmatch(r"[a-z][a-z0-9_]{0,29}", prefix):
        raise ValueError("TEST_DB_PREFIX must be a lowercase SQL identifier of at most 30 characters")
    return prefix


# ─────────────────────────────────────────────────────────────────
# DB fixtures
# ─────────────────────────────────────────────────────────────────

def reference_seed_sql():
    """The fixed correction-reason list and its legacy map (migration 061 §1–2).

    tests/schema/schema.sql is a schema-only dump, so these configuration rows —
    which every A3b ticket correction validates against — are not in it. The
    slice is the two CREATE TABLE IF NOT EXISTS + INSERT … ON CONFLICT DO NOTHING
    sections of 061, i.e. idempotent and free of the migration's table rewrites.
    """
    text = (ROOT / "migrations" / "061_exceptions_tables.sql").read_text()
    start = text.index("CREATE TABLE IF NOT EXISTS correction_reasons")
    end = text.index("-- 3. transactions.reason_code")
    section = text[start:end]
    assert "correction_reason_legacy_codes" in section
    from tests.named_key import SEED_SQL
    policy = (ROOT / "migrations/098_no_stock_by_hand.sql").read_text() if os.getenv("FL_TEST_STOCK_RULES") == "on" else ""
    return section + "\n" + SEED_SQL + "\n" + policy


def _seed_reference_data(url):
    """Committed once per session on its own connection (never inside the suite's
    rolled-back transaction: an FK to an uncommitted row would block other
    connections). Idempotent, so an already-seeded database is untouched."""
    import psycopg2

    conn = psycopg2.connect(url)
    conn.autocommit = True
    try:
        with conn.cursor() as cur:
            cur.execute("SELECT to_regclass('public.correction_reasons') IS NOT NULL")
            if cur.fetchone()[0]:
                cur.execute(reference_seed_sql())
    finally:
        conn.close()


@pytest.fixture(scope="session")
def _db_connection():
    url = _connection_url()
    if not url:
        pytest.skip(
            "TEST_DATABASE_URL not set — DB-backed tests skipped. "
            "Run scripts/setup_test_db.sh, then scripts/run_tests.sh"
        )
    try:
        import psycopg2
    except ImportError:
        pytest.skip("psycopg2 not installed")
    try:
        _seed_reference_data(url)
        conn = psycopg2.connect(url)
    except Exception as e:
        pytest.skip(f"Test DB connection failed ({type(e).__name__}): {e}")
    # Never autocommit — every test rolls back.
    conn.autocommit = False
    yield conn
    conn.close()


@pytest.fixture
def db_cursor(_db_connection):
    """RealDictCursor scoped to a single test. Rolls back on teardown."""
    from psycopg2.extras import RealDictCursor

    # Use a SAVEPOINT so that even if the test itself commits (it shouldn't),
    # the outer transaction can still be rolled back.
    cur = _db_connection.cursor(cursor_factory=RealDictCursor)
    cur.execute("SAVEPOINT test_savepoint")
    try:
        yield cur
    finally:
        cur.execute("ROLLBACK TO SAVEPOINT test_savepoint")
        cur.close()


@pytest.fixture(autouse=True)
def _isolate_actor_snapshot():
    # Default HTTP work now uses an actor key. A cache from another rolled-back
    # test or disposable database must not authenticate (or reject) that key.
    import main
    main._reset_actor_cache()
    yield
    main._reset_actor_cache()


# ─────────────────────────────────────────────────────────────────
# Background senders and the email service (issues 480 and 481)
# ─────────────────────────────────────────────────────────────────
# The web process retries emails and holds from a background thread: `kick` in each
# module below starts it, it sleeps a few seconds and then opens its own transaction.
# On the live system that is its own connection. In tests `get_transaction` hands out
# the ONE shared test connection, so a thread started by one test woke up inside
# another test and destroyed its savepoint ("savepoint ... does not exist"), and could
# call the real email service with a test key. So, by default, no test starts one.
_BACKGROUND_SENDERS = ("person_notices", "adjustment_alerts", "wrong_lot_holds")
_EMAIL_SERVICE_HOSTS = ("api.resend.com",)


def _sender_modules():
    import importlib

    return [importlib.import_module(name) for name in _BACKGROUND_SENDERS]


def _kick_without_a_thread(module):
    """Answers as the real `kick` does (False when this service cannot send) and starts nothing."""
    can_send = getattr(module, "configured", None)

    def kick(api, *args, **kwargs):
        return bool(can_send()) if can_send else True

    return kick


@pytest.fixture(autouse=True)
def _no_background_senders(request, monkeypatch):
    """No sender thread in tests, unless the test carries `@pytest.mark.background_sender`.

    A test that asks gets the real `kick`; it should pass its own `delays` and `sleep`
    and a stand-in `api`, never the shared connection. Either way a sender thread still
    alive at the end of a test is waited for, and fails the test that left it behind.
    """
    modules = _sender_modules()
    if request.node.get_closest_marker("background_sender") is None:
        for module in modules:
            monkeypatch.setattr(module, "kick", _kick_without_a_thread(module))
    yield
    left = []
    for module in modules:
        thread = module._worker["thread"]
        if thread is not None:
            thread.join(timeout=10)
            if thread.is_alive():
                left.append(thread.name)
    assert not left, f"background sender thread(s) still running after this test: {left}"


@pytest.fixture(scope="session", autouse=True)
def _no_real_email_service():
    """Refuse every call to the email service at the HTTP transport, for the whole run.

    It reads to the code as "could not reach the email service" (httpx.ConnectError).
    A test that replaces `httpx.post` or passes its own `send` never gets this far.
    """
    import httpx

    def refuse(request):
        if request.url.host in _EMAIL_SERVICE_HOSTS:
            raise httpx.ConnectError("tests never call the real email service", request=request)

    real, real_async = httpx.HTTPTransport.handle_request, httpx.AsyncHTTPTransport.handle_async_request

    def handle_request(self, request):
        refuse(request)
        return real(self, request)

    async def handle_async_request(self, request):
        refuse(request)
        return await real_async(self, request)

    patch = pytest.MonkeyPatch()
    patch.setattr(httpx.HTTPTransport, "handle_request", handle_request)
    patch.setattr(httpx.AsyncHTTPTransport, "handle_async_request", handle_async_request)
    yield
    patch.undo()


@pytest.fixture
def legacy_shared_key_compat(request, monkeypatch):
    """Opt-in ONLY for historical shared-key contracts / fault-injection tests.

    Exercise the supported emergency fallback without making it a suite default.
    Ordinary workflow fixtures use a named key. The 098 default-key matrix tests
    never request this fixture and prove every reachable shared-key write refuses.
    Restore old test credential aliases only inside this explicitly marked test.
    """
    import main
    import tests.test_write_tickets as tickets
    monkeypatch.setenv('SHARED_KEY_WRITES', 'allow')
    for module in (request.module, tickets):
        if hasattr(module, 'NAMED_OWNER_KEY'):
            monkeypatch.setattr(module, 'NAMED_OWNER_KEY', main.API_KEY)
    if 'client' in request.fixturenames:
        client = request.getfixturevalue('client')
        if 'X-API-Key' in client.headers:
            client.headers['X-API-Key'] = main.API_KEY


@pytest.fixture
def pre_098_contract(db_cursor):
    """An explicitly historical contract whose input/behavior 098 deliberately retired.

    This is not a suite default or an xfail. Contemporary workflow fixtures stay on;
    the new 098 source/refusal tests and reused 096 contracts prove current behavior.
    The enclosing test savepoint restores the global mode afterward.
    """
    db_cursor.execute("DELETE FROM migration_markers WHERE name='098_no_stock_by_hand'")


@pytest.fixture
def pre_098_isolated_contract(isolated_database):
    """Pre-098 committed race contract; restore the isolated DB's mode afterwards."""
    import psycopg2
    with psycopg2.connect(isolated_database) as conn, conn.cursor() as cur:
        cur.execute("SELECT applied_at FROM migration_markers WHERE name='098_no_stock_by_hand'")
        marker=cur.fetchone()
        cur.execute("DELETE FROM migration_markers WHERE name='098_no_stock_by_hand'")
    try:
        yield
    finally:
        if marker:
            with psycopg2.connect(isolated_database) as conn, conn.cursor() as cur:
                cur.execute("INSERT INTO migration_markers(name,applied_at) VALUES ('098_no_stock_by_hand',%s) ON CONFLICT(name) DO NOTHING",marker)
