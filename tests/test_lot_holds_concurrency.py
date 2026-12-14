"""Committed local PostgreSQL races: root release and packing serialize."""
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from time import monotonic, sleep
from uuid import uuid4

import psycopg2
from psycopg2.extras import RealDictCursor
import pytest

import lot_holds
from tests.test_write_tickets import isolated_database  # noqa: F401

pytestmark = pytest.mark.db
ROOT = Path(__file__).parents[1]


def wait_for_lock(cur, pid):
    until = monotonic() + 5
    while monotonic() < until:
        cur.execute('SELECT pg_stat_clear_snapshot()')
        cur.execute('SELECT wait_event_type FROM pg_stat_activity WHERE pid=%s', (pid,))
        row = cur.fetchone()
        if row and row['wait_event_type'] == 'Lock':
            return
        sleep(.01)
    pytest.fail('concurrent operation did not wait for the root hold lock')


@pytest.mark.parametrize('first', ['release', 'carry'])
def test_release_and_pack_serialize_without_stranding_a_child(isolated_database, first):
    with psycopg2.connect(isolated_database) as seed, seed.cursor(cursor_factory=RealDictCursor) as cur:
        for migration in ('101_kosher_oats_guard', '105_lot_holds'):
            cur.execute((ROOT / 'migrations' / (migration + '.sql')).read_text())
        token = 'HOLD-' + uuid4().hex[:12].upper()
        cur.execute("INSERT INTO actors(name,role,key_hash) VALUES (%s,'owner',%s) RETURNING id", (token, token))
        actor = cur.fetchone()['id']
        cur.execute("INSERT INTO products(name,type,uom) VALUES (%s,'batch','lb') RETURNING id", (token,))
        product = cur.fetchone()['id']
        ids = []
        for suffix in ('root', 'child'):
            cur.execute('INSERT INTO lots(product_id,lot_code) VALUES (%s,%s) RETURNING id', (product, token + '-' + suffix.upper()))
            ids.append(cur.fetchone()['id'])
        source, child = ids
        cur.execute("INSERT INTO transactions(type,notes) VALUES ('make',%s) RETURNING id", (token,))
        original = cur.fetchone()['id']
        cur.execute("INSERT INTO lot_holds(lot_id,transaction_id,reason_code) VALUES (%s,%s,'KOSHER_OATS_NOT_YASHAN')", (source, original))
        cur.execute("INSERT INTO transactions(type,notes) VALUES ('pack',%s) RETURNING id", (token,))
        packed = cur.fetchone()['id']
        cur.execute('INSERT INTO transaction_lines(transaction_id,product_id,lot_id,quantity_lb) VALUES (%s,%s,%s,-1)', (packed, product, source))
    exception = {'transaction_id': original, 'lot_id': source}

    def action(conn, kind):
        with conn.cursor(cursor_factory=RealDictCursor) as cur:
            if kind == 'release':
                return lot_holds.release(cur, exception, actor, 'Owner approved this batch')
            cur.execute('SELECT id FROM lots WHERE id=%s FOR UPDATE', (source,))
            return lot_holds._carry(cur, packed, child, actor)

    a = psycopg2.connect(isolated_database)
    b = psycopg2.connect(isolated_database)
    try:
        action(a, first)
        other = 'carry' if first == 'release' else 'release'
        with ThreadPoolExecutor(max_workers=1) as pool:
            def finish():
                result = action(b, other)
                b.commit()
                return result
            future = pool.submit(finish)
            try:
                with a.cursor(cursor_factory=RealDictCursor) as cur:
                    wait_for_lock(cur, b.get_backend_pid())
            finally:
                a.commit()  # always unblock the worker, even if the assertion fails
            result = future.result(timeout=5)
        with a.cursor(cursor_factory=RealDictCursor) as cur:
            assert lot_holds.open_holds(cur, [source, child]) == {}
            cur.execute('SELECT lot_id FROM lot_holds WHERE lot_id=ANY(%s)', ([source, child],))
            assert {r['lot_id'] for r in cur.fetchall()} == ({source} if first == 'release' else {source, child})
        if first == 'release':
            assert result == []
        else:
            assert result['released_lot_ids'] == sorted([source, child])
    finally:
        a.close()
        b.close()
