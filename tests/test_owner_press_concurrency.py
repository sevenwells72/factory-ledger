"""Committed local PostgreSQL races for migration 113 (Codex review of pull request 299):
switching the choice on waits for a decision in progress, undoing it stops while one is, and a
decision waits for both.
"""
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from types import SimpleNamespace

from fastapi import HTTPException
import psycopg2
from psycopg2.extras import RealDictCursor
import pytest

import owner_press
from tests.test_lot_holds_concurrency import wait_for_lock
from tests.test_lot_rehold_concurrency import _rehold, _seed
from tests.test_write_tickets import isolated_database  # noqa: F401

pytestmark = pytest.mark.db
ROOT = Path(__file__).parents[1]
UP = (ROOT / 'migrations/113_owner_press_choice.sql').read_text()
DOWN = (ROOT / 'migrations/down/113_owner_press_choice_down.sql').read_text()
NOTHING = SimpleNamespace(pressed_by=None, go_ahead_words=None)
MICHAEL = SimpleNamespace(pressed_by='michael', go_ahead_words=None)


def _hold_again(cur, ids, body):
    """The hold-again route's steps, in its order."""
    press = owner_press.check_rehold(cur, body)
    item = _rehold(cur, ids)['rehold_exception_id']
    owner_press.record(cur, item, owner_press.HELD_AGAIN, press, ids['actor'])
    return item


def _race(url, first, second):
    """first() runs and stays open; second() must wait for it; first commits; second's result or error."""
    a, b, watch = (psycopg2.connect(url) for _ in range(3))
    watch.autocommit = True
    try:
        with a.cursor(cursor_factory=RealDictCursor) as cur:
            one = first(cur)

        def run():
            with b.cursor(cursor_factory=RealDictCursor) as cur:
                result = second(cur)
            b.commit()
            return result
        with ThreadPoolExecutor(1) as pool:
            waiting = pool.submit(run)
            with watch.cursor(cursor_factory=RealDictCursor) as cur:
                wait_for_lock(cur, b.get_backend_pid())
            a.commit()
            try:
                return one, waiting.result(10)
            except Exception as error:
                return one, error
    finally:
        for conn in (a, b, watch):
            conn.close()


@pytest.fixture
def ids(isolated_database):
    with psycopg2.connect(isolated_database) as conn, conn.cursor() as cur:   # each race starts switched off
        cur.execute("SELECT to_regclass('owner_decision_presses')")
        if cur.fetchone()[0]:
            cur.execute("DROP TABLE owner_decision_presses; DELETE FROM migration_markers WHERE name='113_owner_press_choice'")
    return _seed(isolated_database)


def _apply(url, sql):
    with psycopg2.connect(url) as conn, conn.cursor() as cur:
        cur.execute(sql)


def _read(url, query, args=()):
    with psycopg2.connect(url) as conn, conn.cursor() as cur:
        cur.execute(query, args)
        return cur.fetchone()[0]


def test_switching_on_waits_for_a_decision_that_saw_it_off(isolated_database, ids):
    item, migrated = _race(isolated_database, lambda cur: _hold_again(cur, ids, NOTHING), lambda cur: cur.execute(UP))
    assert migrated is None
    # Committed strictly before the switch, so "before December 2026 change" is true for it.
    assert _read(isolated_database, "SELECT e.opened_at < m.applied_at FROM exceptions e, migration_markers m "
                 "WHERE e.id=%s AND m.name='113_owner_press_choice'", (item,)) is True


def test_a_decision_during_the_switch_waits_and_is_then_asked(isolated_database, ids):
    _, refused = _race(isolated_database, lambda cur: cur.execute(UP), lambda cur: _hold_again(cur, ids, NOTHING))
    assert isinstance(refused, HTTPException) and refused.detail['error_code'] == 'PRESS_CHOICE_REQUIRED'
    assert _read(isolated_database, 'SELECT count(*) FROM lot_holds WHERE lot_id=%s AND released_at IS NULL', (ids['batch'],)) == 0


def _stops_while(url, busy, script=DOWN):
    """busy() has run and is still open: the script stops at once, changing nothing. Returns busy's
    result after it went on (as a shift confirmation does) to use `exceptions`, and committed."""
    a = psycopg2.connect(url)
    try:
        with a.cursor(cursor_factory=RealDictCursor) as cur:
            result = busy(cur)
            with pytest.raises(psycopg2.errors.LockNotAvailable):
                _apply(url, script)
            cur.execute("SET LOCAL lock_timeout='2s'")
            cur.execute('LOCK TABLE exceptions IN ROW EXCLUSIVE MODE')
        a.commit()
        return result
    finally:
        a.close()


def test_the_undo_stops_while_a_choice_is_being_stored_and_then_refuses(isolated_database, ids):
    _apply(isolated_database, UP)
    item = _stops_while(isolated_database, lambda cur: _hold_again(cur, ids, MICHAEL))
    with pytest.raises(psycopg2.errors.RaiseException):
        _apply(isolated_database, DOWN)
    assert _read(isolated_database, 'SELECT count(*) FROM owner_decision_presses WHERE exception_id=%s', (item,)) == 1


def test_undo_and_rerun_never_deadlock_with_a_reader_that_then_writes_an_exception(isolated_database, ids):
    """A shift confirmation reads the choices first and may open an exception after."""
    _apply(isolated_database, UP)
    for script in (UP, DOWN):
        _stops_while(isolated_database, lambda cur: cur.execute('SELECT count(*) FROM owner_decision_presses'), script)
    _apply(isolated_database, UP)       # with nobody in between, the rerun changes nothing
    _apply(isolated_database, DOWN)
    assert _read(isolated_database, "SELECT to_regclass('owner_decision_presses') IS NULL") is True


def test_a_choice_sent_during_the_undo_records_nothing(isolated_database, ids):
    _apply(isolated_database, UP)
    _, refused = _race(isolated_database, lambda cur: cur.execute(DOWN), lambda cur: _hold_again(cur, ids, MICHAEL))
    assert isinstance(refused, HTTPException) and refused.detail['error_code'] == 'PRESS_CHOICE_UNAVAILABLE'
    assert _read(isolated_database, 'SELECT count(*) FROM lot_holds WHERE lot_id=%s AND released_at IS NULL', (ids['batch'],)) == 0
