"""Tests for the global @app.exception_handler(Exception) readonly tripwire.

Covers the three cases from proposal v2 §4a:
  1. Positive — ship_commit returns 503 with diagnostics; READONLY_TRIPWIRE
     log line emitted with expected JSON shape.
  2. Negative (regression guard) — a non-readonly RuntimeError in ship_commit
     follows the per-route 500 path ({"error": "boom"} + the
     write_response_envelope keys, but NO error_code/diagnostics), and
     NO READONLY_TRIPWIRE log line is emitted. Guards against future removal
     of the `if _is_readonly_error(e): raise` line silently routing every
     error through the global handler.
  3. Parametrized — readonly errors on 4 routes spanning categories
     (commit-branch, lot rename PATCH, admin BOM POST, dashboard notes POST)
     all return 503 with READONLY_TRANSACTION error_code via the global
     handler. Proves the wiring is per-route, not just on ship.
  4. Recovery plumbing — poisoned-connection discard and the opt-in
     idempotent-write retry.
  5. Coexistence with write_response_envelope — a real psycopg2 readonly
     error is handled by the psycopg2.Error registration (ExceptionMiddleware,
     inside the middleware stack), so the envelope post-processes the 503 and
     adds error_detail. Cases 1/3 use a plain-Exception stand-in and therefore
     exercise the bare-Exception safety net (ServerErrorMiddleware, outside
     the envelope), which replicates error_detail itself.
"""

from __future__ import annotations

import json
import logging
from contextlib import contextmanager

import httpx
import psycopg2
import psycopg2.errors
import pytest

import main


# ─── Fake conn/cursor that raises a given exception on the first execute ───

class _FakeCursor:
    def __init__(self, exc: Exception):
        self._exc = exc

    def __enter__(self):
        return self

    def __exit__(self, *a):
        return False

    def execute(self, *args, **kwargs):
        raise self._exc

    def fetchone(self):  # pragma: no cover — should never be reached
        raise AssertionError("fetchone() should not be reached; execute() raised first")

    def fetchall(self):  # pragma: no cover
        raise AssertionError("fetchall() should not be reached; execute() raised first")


class _FakeConn:
    def __init__(self, exc: Exception):
        self._exc = exc

    def cursor(self, *args, **kwargs):
        return _FakeCursor(self._exc)

    def commit(self):  # pragma: no cover — execute raised, commit shouldn't be called
        pass

    def rollback(self):
        pass


def _make_raising_get_db_connection(exc: Exception):
    """Return a context manager that yields a fake conn whose cursor.execute
    raises `exc` on first call. Drop-in replacement for `main.get_db_connection`."""

    @contextmanager
    def _get_db():
        yield _FakeConn(exc)

    return _get_db


# ─── Fixtures ────────────────────────────────────────────────────────────────

@pytest.fixture
def anyio_backend():
    """anyio (3.7.x in this venv) requires this fixture to pick an async backend."""
    return "asyncio"


@pytest.fixture
async def client():
    """ASGI-in-process HTTP client.

    Replaces starlette's TestClient because the container's starlette↔httpx
    versions are incompatible: starlette TestClient calls
    `super().__init__(app=...)` but httpx>=0.28 removed the `app=` kwarg
    from `Client.__init__`. The modern documented pattern is
    `AsyncClient(transport=ASGITransport(app=app))`, with `raise_app_exceptions=False`
    matching the original `TestClient(..., raise_server_exceptions=False)`.
    """
    transport = httpx.ASGITransport(app=main.app, raise_app_exceptions=False)
    async with httpx.AsyncClient(transport=transport, base_url="http://testserver") as c:
        yield c


@pytest.fixture
def api_key(monkeypatch):
    """The unit tests stub DB failures, so supply the named actor at the auth boundary."""
    from tests.named_key import KEY, NAME
    actor = {'id': 1, 'name': NAME, 'role': 'owner'}
    monkeypatch.setattr(main, '_resolve_actor', lambda key: actor if key == KEY else None)
    monkeypatch.setattr(main, '_touch_actor_last_used', lambda actor: None)
    return KEY


@pytest.fixture
def stub_diagnostics(monkeypatch):
    """Replace the DB probe so tests don't need a live pool. Returns the dict
    the test should expect to see echoed in the response/log."""
    fake = {
        "default_ro": "on",
        "txn_ro": "on",
        "server_ip": "10.0.0.1/32",
        "db": "postgres",
        "usr": "postgres",
        "is_replica": True,
        "pg_version": "PostgreSQL 17.6 (test fixture)",
    }
    monkeypatch.setattr(main, "_capture_readonly_diagnostics", lambda: dict(fake))
    return fake


READONLY_ERROR_STR = "cannot execute INSERT in a read-only transaction"


class _ReadOnlyError(Exception):
    """Stand-in for psycopg2.errors.ReadOnlySqlTransaction. The tripwire
    matches on the string content, not the exception class."""

    def __str__(self) -> str:
        return READONLY_ERROR_STR


class _PoolForRecovery:
    def __init__(self, conns):
        self._conns = list(conns)
        self.putconn_calls = []

    def getconn(self):
        if not self._conns:
            raise AssertionError("getconn() called more times than expected")
        return self._conns.pop(0)

    def putconn(self, conn, close=False):
        self.putconn_calls.append((conn, close))


class _RecoveryCursor:
    def __init__(self, conn):
        self.conn = conn
        self._row = None

    def __enter__(self):
        return self

    def __exit__(self, *a):
        return False

    def execute(self, sql, *args, **kwargs):
        self.conn.executed.append(sql)
        if self.conn.readonly_on_write and not str(sql).lstrip().upper().startswith("SELECT"):
            raise _ReadOnlyError()
        if "transaction_read_only" in str(sql):
            self._row = {"txn_ro": "off", "is_replica": False}

    def fetchone(self):
        return self._row or {"ok": True}


class _RecoveryConn:
    def __init__(self, readonly_on_write=False):
        self.readonly_on_write = readonly_on_write
        self.executed = []
        self.commits = 0
        self.rollbacks = 0

    def cursor(self, *args, **kwargs):
        return _RecoveryCursor(self)

    def commit(self):
        self.commits += 1

    def rollback(self):
        self.rollbacks += 1


# ─── Case 1: positive — ship_commit returns 503 with diagnostics ─────────────

@pytest.mark.anyio
async def test_readonly_ship_commit_returns_503_with_diagnostics(
    client, api_key, stub_diagnostics, monkeypatch, caplog
):
    monkeypatch.setattr(
        main, "get_db_connection", _make_raising_get_db_connection(_ReadOnlyError())
    )

    with caplog.at_level(logging.ERROR, logger="main"):
        resp = await client.post(
            "/sales/orders/1/ship",
            json={"bol_reference": "BOL-TEST", "mode": "commit", "ship_all": True},
            headers={"X-API-Key": api_key},
        )

    # Response envelope
    assert resp.status_code == 503, resp.text
    body = resp.json()
    assert body["success"] is False
    assert body["error_code"] == "READONLY_TRANSACTION"
    assert body["retryable"] is True
    assert body["error"] == READONLY_ERROR_STR
    assert body["diagnostics"] == stub_diagnostics
    assert "message" in body and "read-only" in body["message"].lower()

    # Log shape — exactly one READONLY_TRIPWIRE line
    tripwire = [r for r in caplog.records if r.getMessage().startswith("READONLY_TRIPWIRE: ")]
    assert len(tripwire) == 1, f"expected 1 READONLY_TRIPWIRE log, got {len(tripwire)}"

    payload = json.loads(tripwire[0].getMessage()[len("READONLY_TRIPWIRE: "):])
    assert payload["path"] == "/sales/orders/1/ship"
    assert payload["method"] == "POST"
    assert payload["error"] == READONLY_ERROR_STR
    assert payload["diagnostics"] == stub_diagnostics


# ─── Case 2: NEGATIVE regression guard — RuntimeError takes per-route path ───

@pytest.mark.anyio
async def test_generic_runtimeerror_in_ship_commit_uses_per_route_500(
    client, api_key, monkeypatch, caplog
):
    """If anyone ever removes `if _is_readonly_error(e): raise` from
    ship_order's commit-branch except, ALL exceptions (including this
    RuntimeError) would bubble to the global handler, which returns
    `{"success": False, "error_code": "INTERNAL_SERVER_ERROR", "error": "boom"}`.

    The per-route 500 is `{"error": "boom"}`, which write_response_envelope
    then extends with `success: false` and `error_detail` — so the body can
    no longer be asserted with bare equality. The discriminator between the
    per-route path and the global handler is `error_code`: only the global
    handler sets it.
    """
    monkeypatch.setattr(
        main, "get_db_connection", _make_raising_get_db_connection(RuntimeError("boom"))
    )

    with caplog.at_level(logging.ERROR, logger="main"):
        resp = await client.post(
            "/sales/orders/1/ship",
            json={"bol_reference": "BOL-TEST", "mode": "commit", "ship_all": True},
            headers={"X-API-Key": api_key},
        )

    # Per-route shape (+ envelope) — no `error_code` or `diagnostics`
    assert resp.status_code == 500, resp.text
    body = resp.json()
    assert body["error"] == "boom"
    assert body["success"] is False  # added by write_response_envelope
    assert body["error_detail"] == {"code": "HTTP_500", "message": "boom"}
    assert "error_code" not in body, (
        "error_code is only set by the global handler. If you see "
        "'INTERNAL_SERVER_ERROR' here, someone removed the "
        "`if _is_readonly_error(e): raise` line from ship_order's "
        "commit-branch except. Restore it."
    )
    assert "diagnostics" not in body

    # Global tripwire must NOT have fired
    tripwire = [r for r in caplog.records if r.getMessage().startswith("READONLY_TRIPWIRE: ")]
    assert tripwire == [], (
        f"Expected 0 READONLY_TRIPWIRE log lines for a generic RuntimeError, "
        f"got {len(tripwire)}: {[r.getMessage() for r in tripwire]}"
    )

    # Per-route logger.error should still fire
    per_route = [
        r for r in caplog.records if "Ship order commit failed: boom" in r.getMessage()
    ]
    assert len(per_route) == 1


# ─── Case 3: parametrized — wiring works on routes across categories ─────────

@pytest.mark.parametrize(
    "method, path, body, label",
    [
        # commit-branch route (the original incident class)
        ("POST", "/sales/orders/1/ship", {"mode": "commit", "ship_all": True},
         "POST /sales/orders/{id}/ship (commit)"),
        # PATCH route with a single top-level except (rename)
        # NOTE: lot_id is int in the path; body strip happens before the DB call,
        # so any non-empty new_lot_code reaches get_transaction() → first
        # cur.execute() → _ReadOnlyError.
        ("PATCH", "/lots/1/rename", {"new_lot_code": "L260101-002"},
         "PATCH /lots/{lot_id}/rename"),
        # admin BOM POST (admin surface)
        # NOTE: BomLineCreate requires `ingredient_product_id` (not ingredient_id).
        # Handler enters get_transaction() and immediately runs
        # `SELECT id, name FROM products WHERE id = %s` — that's where the fake
        # cursor raises.
        ("POST", "/admin/bom/1/lines",
         {"ingredient_product_id": 2, "quantity_lb": 1.0},
         "POST /admin/bom/{product_id}/lines"),
        # dashboard notes POST (different code region; no auth)
        # NOTE: NoteCreate requires `category` (∈ {'note','todo','reminder'}) and
        # `title`. Handler enters get_transaction() and runs an INSERT — fake
        # cursor raises on .execute().
        ("POST", "/dashboard/api/notes",
         {"category": "note", "title": "tripwire test"},
         "POST /dashboard/api/notes"),
    ],
)
@pytest.mark.anyio
async def test_global_handler_fires_for_each_route(
    client, api_key, stub_diagnostics, monkeypatch, caplog, method, path, body, label
):
    """Readonly errors on each of these routes should produce the same 503
    envelope and the same READONLY_TRIPWIRE log shape — proving the wiring
    is present at each per-route except, not just on ship_order."""
    monkeypatch.setattr(
        main, "get_db_connection", _make_raising_get_db_connection(_ReadOnlyError())
    )

    with caplog.at_level(logging.ERROR, logger="main"):
        resp = await client.request(method, path, json=body, headers={"X-API-Key": api_key})

    assert resp.status_code == 503, f"[{label}] body: {resp.text}"
    body_json = resp.json()
    assert body_json["error_code"] == "READONLY_TRANSACTION", f"[{label}] {body_json}"
    assert body_json["retryable"] is True, f"[{label}] {body_json}"
    assert "diagnostics" in body_json, f"[{label}] {body_json}"

    tripwire = [r for r in caplog.records if r.getMessage().startswith("READONLY_TRIPWIRE: ")]
    assert len(tripwire) == 1, f"[{label}] got {len(tripwire)} READONLY_TRIPWIRE lines"
    payload = json.loads(tripwire[0].getMessage()[len("READONLY_TRIPWIRE: "):])
    assert payload["path"] == path, f"[{label}] path mismatch: {payload['path']}"
    assert payload["method"] == method, f"[{label}] method mismatch: {payload['method']}"


# ─── Case 4: recovery plumbing — discard bad conn, retry only when opted in ──

def test_get_db_connection_discards_readonly_connection(monkeypatch):
    bad_conn = _RecoveryConn(readonly_on_write=True)
    fake_pool = _PoolForRecovery([bad_conn])
    monkeypatch.setattr(main, "db_pool", fake_pool)

    with pytest.raises(_ReadOnlyError):
        with main.get_db_connection() as conn:
            with conn.cursor() as cur:
                cur.execute("INSERT INTO anything VALUES (1)")

    assert bad_conn.rollbacks == 1
    assert fake_pool.putconn_calls == [(bad_conn, True)]


def test_idempotent_write_retries_once_after_fresh_writable_check(monkeypatch):
    bad_conn = _RecoveryConn(readonly_on_write=True)
    retry_conn = _RecoveryConn(readonly_on_write=False)
    fake_pool = _PoolForRecovery([bad_conn, retry_conn])
    monkeypatch.setattr(main, "db_pool", fake_pool)

    def _work(conn):
        with conn.cursor() as cur:
            cur.execute("INSERT INTO safe_update VALUES (1)")
        return "ok"

    assert main.run_idempotent_write_with_readonly_retry("safe test op", _work) == "ok"

    assert fake_pool.putconn_calls == [(bad_conn, True), (retry_conn, False)]
    assert bad_conn.commits == 0
    assert retry_conn.commits == 1
    assert retry_conn.rollbacks == 1  # rollback after the pre-retry writable SELECT
    assert any("transaction_read_only" in sql for sql in retry_conn.executed)
    assert retry_conn.executed[-1] == "INSERT INTO safe_update VALUES (1)"


# ─── Case 5: coexistence — envelope post-processes the readonly 503 ──────────

@pytest.mark.anyio
async def test_readonly_503_is_wrapped_by_write_response_envelope(
    client, api_key, stub_diagnostics, monkeypatch, caplog
):
    """A real psycopg2 readonly error (what production actually raises) must be
    handled by the psycopg2.Error registration, which runs in
    ExceptionMiddleware — INSIDE write_response_envelope — so the envelope
    post-processes the handler's 503.

    The proof that the envelope did the wrapping (and not the bare-Exception
    safety net, which sits outside the envelope) is error_detail.code:
    the envelope derives "HTTP_503" from the payload's `error` string, while
    the safety net replicates error_detail from its own error_code and would
    yield "READONLY_TRANSACTION"."""
    exc = psycopg2.errors.ReadOnlySqlTransaction(READONLY_ERROR_STR)
    monkeypatch.setattr(
        main, "get_db_connection", _make_raising_get_db_connection(exc)
    )

    with caplog.at_level(logging.ERROR, logger="main"):
        resp = await client.post(
            "/sales/orders/1/ship",
            json={"bol_reference": "BOL-TEST", "mode": "commit", "ship_all": True},
            headers={"X-API-Key": api_key},
        )

    # Tripwire receipt — the handler's contribution
    assert resp.status_code == 503, resp.text
    body = resp.json()
    assert body["success"] is False
    assert body["error_code"] == "READONLY_TRANSACTION"
    assert body["retryable"] is True
    assert body["diagnostics"] == stub_diagnostics
    assert READONLY_ERROR_STR in body["error"]

    # Envelope contract — the middleware's contribution
    assert body["error_detail"]["code"] == "HTTP_503", (
        "error_detail.code should be HTTP_503 (set by write_response_envelope "
        "wrapping the ExceptionMiddleware-level psycopg2.Error handler). "
        "READONLY_TRANSACTION here means the error was handled by the "
        "bare-Exception safety net in ServerErrorMiddleware instead — i.e. "
        "the psycopg2.Error registration is gone and the envelope no longer "
        "post-processes readonly 503s."
    )
    assert READONLY_ERROR_STR in body["error_detail"]["message"]

    # Tripwire log still fires exactly once on this path
    tripwire = [r for r in caplog.records if r.getMessage().startswith("READONLY_TRIPWIRE: ")]
    assert len(tripwire) == 1
    payload = json.loads(tripwire[0].getMessage()[len("READONLY_TRIPWIRE: "):])
    assert payload["path"] == "/sales/orders/1/ship"
    assert payload["method"] == "POST"
