"""Committed local PostgreSQL races for putting a batch back on hold (migration 112).

Codex 293-a: a pack in progress must not escape a re-hold, a pack that starts during one
must carry it, and two re-holds of the same item cannot both succeed.
"""
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from uuid import uuid4

from fastapi import HTTPException
import psycopg2
from psycopg2.extras import RealDictCursor
import pytest

import lot_holds
import main
from tests.test_lot_holds_concurrency import wait_for_lock
from tests.test_write_tickets import isolated_database  # noqa: F401

pytestmark = pytest.mark.db
ROOT = Path(__file__).parents[1]
NOTE = 'Customer asked us to recheck the oats'


def _seed(url):
    """A released wrong-oats batch on committed rows. Returns ids."""
    with psycopg2.connect(url) as seed, seed.cursor(cursor_factory=RealDictCursor) as cur:
        for migration in ('101_kosher_oats_guard', '105_lot_holds', '112_lot_rehold'):
            cur.execute((ROOT / 'migrations' / (migration + '.sql')).read_text())
        token = 'REHOLD-' + uuid4().hex[:10].upper()
        cur.execute("INSERT INTO actors(name,role,key_hash) VALUES (%s,'owner',%s) RETURNING id", (token, token))
        actor = cur.fetchone()['id']
        cur.execute("INSERT INTO products(name,type,uom) VALUES (%s,'batch','lb') RETURNING id", (token,))
        product = cur.fetchone()['id']
        cur.execute('INSERT INTO lots(product_id,lot_code) VALUES (%s,%s) RETURNING id', (product, token + '-B'))
        batch = cur.fetchone()['id']
        cur.execute("INSERT INTO transactions(type,notes) VALUES ('make',%s) RETURNING id", (token,))
        made = cur.fetchone()['id']
        cur.execute('INSERT INTO transaction_lines(transaction_id,product_id,lot_id,quantity_lb) VALUES (%s,%s,%s,100)',
                    (made, product, batch))
        cur.execute('''INSERT INTO lot_holds(lot_id,transaction_id,reason_code,held_by_actor_id)
                       VALUES (%s,%s,'KOSHER_OATS_NOT_YASHAN',%s) RETURNING id''', (batch, made, actor))
        root = cur.fetchone()['id']
        cur.execute("UPDATE lot_holds SET released_at=now(),released_by_actor_id=%s,release_note='Setton OK in writing' "
                    "WHERE id=%s", (actor, root))
        cur.execute('''INSERT INTO exceptions(kind,status,severity,product_id,lot_id,transaction_id,detail,
                                              resolution_kind,resolved_at,resolved_by_actor_id,resolution_note)
                       VALUES ('KOSHER_OATS_HOLD','resolved','warn',%s,%s,%s,'{}','released',now(),%s,'Setton OK in writing')
                       RETURNING id''', (product, batch, made, actor))
        item = cur.fetchone()['id']
    return {'actor': actor, 'product': product, 'batch': batch, 'item': item, 'token': token}


def _pack(cur, ids):
    """What Pack does, in its order: lock the source lot, post, carry holds. Not committed here."""
    cur.execute('SELECT id FROM lots WHERE id=%s FOR UPDATE', (ids['batch'],))
    cur.execute('INSERT INTO lots(product_id,lot_code) VALUES (%s,%s) RETURNING id', (ids['product'], ids['token'] + '-P'))
    packed = cur.fetchone()['id']
    cur.execute("INSERT INTO transactions(type,notes) VALUES ('pack',%s) RETURNING id", (ids['token'],))
    tx = cur.fetchone()['id']
    cur.execute('INSERT INTO transaction_lines(transaction_id,product_id,lot_id,quantity_lb) VALUES (%s,%s,%s,-10),(%s,%s,%s,10)',
                (tx, ids['product'], ids['batch'], tx, ids['product'], packed))
    carried = lot_holds._carry(cur, tx, packed, ids['actor'])
    return packed, carried


def _rehold(cur, ids):
    return lot_holds.rehold(main, cur, ids['item'], ids['actor'], NOTE)


def _race(url, first, second):
    """Run `first` on connection a (left open), start `second` on b, wait until b waits for a lock,
    then commit a and let b finish."""
    a, b = psycopg2.connect(url), psycopg2.connect(url)
    try:
        with a.cursor(cursor_factory=RealDictCursor) as cur:
            first_result = first(cur)
        with ThreadPoolExecutor(max_workers=1) as pool:
            def finish():
                with b.cursor(cursor_factory=RealDictCursor) as cur:
                    try:
                        result = second(cur)
                    except HTTPException as error:
                        b.rollback()
                        return error
                b.commit()
                return result
            future = pool.submit(finish)
            try:
                with a.cursor(cursor_factory=RealDictCursor) as cur:
                    wait_for_lock(cur, b.get_backend_pid())
            finally:
                a.commit()   # always unblock the worker, even if the wait fails
            second_result = future.result(timeout=10)
        return first_result, second_result
    finally:
        a.close()
        b.close()


def _open(url, lot_ids):
    with psycopg2.connect(url) as conn, conn.cursor(cursor_factory=RealDictCursor) as cur:
        cur.execute('SELECT lot_id,reason_code FROM lot_holds WHERE lot_id=ANY(%s) AND released_at IS NULL', (lot_ids,))
        return {r['lot_id']: r['reason_code'] for r in cur.fetchall()}


def _busy_then_ok(url, ids, hold_first):
    """Another request holds a lock (uncommitted) on connection a: the re-hold on b stops at once
    as busy with nothing recorded, never waiting (so no deadlock). After a commits, it succeeds."""
    a, b = psycopg2.connect(url), psycopg2.connect(url)
    try:
        with a.cursor(cursor_factory=RealDictCursor) as cur:
            first = hold_first(cur)
        with b.cursor(cursor_factory=RealDictCursor) as cur:
            with pytest.raises(HTTPException) as busy:
                _rehold(cur, ids)
        b.rollback()
        assert busy.value.status_code == 409 and busy.value.detail['error_code'] == 'REHOLD_BUSY'
        assert busy.value.detail['message_es']
        with b.cursor(cursor_factory=RealDictCursor) as cur:
            cur.execute("SELECT count(*) AS n FROM lot_holds WHERE reason_code='OWNER_REHOLD' AND lot_id=%s", (ids['batch'],))
            assert cur.fetchone()['n'] == 0, 'nothing recorded'
        b.rollback()
        a.commit()
        with b.cursor(cursor_factory=RealDictCursor) as cur:
            result = _rehold(cur, ids)
        b.commit()
        return first, result
    finally:
        a.close()
        b.close()


def test_a_pack_in_progress_makes_the_re_hold_wait_its_turn_and_its_lot_is_then_held(isolated_database):
    ids = _seed(isolated_database)
    (packed, carried), result = _busy_then_ok(isolated_database, ids, lambda cur: _pack(cur, ids))
    assert carried == []                                     # nothing open to carry when the pack ran
    assert packed in {l['lot_id'] for l in result['lots']}
    assert _open(isolated_database, [ids['batch'], packed]) == {ids['batch']: 'OWNER_REHOLD', packed: 'OWNER_REHOLD'}


def test_a_void_in_progress_on_the_batch_make_never_deadlocks_the_re_hold(isolated_database):
    """Codex 293-b finding 1: void locks the make's transaction, then the batch lot."""
    ids = _seed(isolated_database)
    def void_starts(cur):
        cur.execute("SELECT id FROM transactions WHERE notes=%s AND type='make' FOR UPDATE", (ids['token'],))
    _busy_then_ok(isolated_database, ids, void_starts)
    assert _open(isolated_database, [ids['batch']]) == {ids['batch']: 'OWNER_REHOLD'}


def test_a_shipment_in_progress_never_deadlocks_the_re_hold(isolated_database):
    """Codex 293-b finding 2: shipping locks lots by product, then id; the re-hold never waits on them."""
    ids = _seed(isolated_database)
    def ship_starts(cur):
        cur.execute('SELECT id FROM lots WHERE id=%s FOR UPDATE', (ids['batch'],))
    _busy_then_ok(isolated_database, ids, ship_starts)


def test_a_void_that_starts_during_a_re_hold_waits_and_then_goes_ahead(isolated_database):
    """The other order: the re-hold holds the batch lot; a void then waits for it, and both finish."""
    ids = _seed(isolated_database)
    def void(cur):
        cur.execute("SELECT id FROM transactions WHERE notes=%s AND type='make' FOR UPDATE", (ids['token'],))
        cur.execute('SELECT id FROM lots WHERE id=%s FOR UPDATE', (ids['batch'],))
        return 'void went ahead'
    result, after = _race(isolated_database, lambda cur: _rehold(cur, ids), void)
    assert after == 'void went ahead' and result['hold_id']


def test_a_pack_that_starts_during_a_re_hold_carries_it(isolated_database):
    ids = _seed(isolated_database)
    result, (packed, carried) = _race(isolated_database, lambda cur: _rehold(cur, ids), lambda cur: _pack(cur, ids))
    assert [c['root_hold_id'] for c in carried] == [result['hold_id']]
    assert _open(isolated_database, [ids['batch'], packed]) == {ids['batch']: 'OWNER_REHOLD', packed: 'OWNER_REHOLD'}


def test_two_re_holds_at_once_record_one(isolated_database):
    ids = _seed(isolated_database)
    first, second = _race(isolated_database, lambda cur: _rehold(cur, ids), lambda cur: _rehold(cur, ids))
    assert isinstance(second, HTTPException) and second.detail['error_code'] == 'REHOLD_NEWER_ITEM'
    with psycopg2.connect(isolated_database) as conn, conn.cursor(cursor_factory=RealDictCursor) as cur:
        cur.execute("SELECT count(*) AS n FROM exceptions WHERE kind='LOT_REHOLD' AND lot_id=%s", (ids['batch'],))
        assert cur.fetchone()['n'] == 1
        cur.execute("SELECT count(*) AS n FROM lot_holds WHERE reason_code='OWNER_REHOLD' AND root_hold_id IS NULL "
                    "AND lot_id=%s", (ids['batch'],))
        assert cur.fetchone()['n'] == 1
