"""Committed local season edits serialize with the entire posting decision."""
from concurrent.futures import ThreadPoolExecutor
from datetime import date
from pathlib import Path
from types import SimpleNamespace
from uuid import uuid4

import psycopg2
from psycopg2.extras import RealDictCursor
import pytest

import kosher_oats
import lot_holds
import yashan_season
from tests.test_lot_holds_concurrency import wait_for_lock
from tests.test_write_tickets import isolated_database  # noqa: F401

ROOT = Path(__file__).parents[1]
pytestmark = pytest.mark.db


@pytest.mark.parametrize('first', ['posting', 'dates'])
def test_season_edit_and_posting_use_one_setting(isolated_database, first):
    with psycopg2.connect(isolated_database) as seed, seed.cursor(cursor_factory=RealDictCursor) as cur:
        for migration in ('101_kosher_oats_guard', '105_lot_holds', '106_yashan_seasons'):
            cur.execute((ROOT/'migrations'/(migration+'.sql')).read_text())
        tag = 'SEASON-' + uuid4().hex[:12].upper()
        cur.execute("INSERT INTO actors(name,role,key_hash) VALUES (%s,'owner',%s) RETURNING id", (tag, tag))
        owner = dict(cur.fetchone(), role='owner', active=True)
        cur.execute("INSERT INTO products(name,type,uom,kosher_controlled) VALUES (%s,'ingredient','lb',true) RETURNING id", (tag+' oats',))
        oats = cur.fetchone()['id']
        cur.execute("INSERT INTO products(name,type,uom,brand) VALUES (%s,'batch','lb','Sunshine') RETURNING *", (tag+' batch',))
        batch = dict(cur.fetchone())
        cur.execute('INSERT INTO lots(product_id,lot_code) VALUES (%s,%s) RETURNING id', (oats, tag+'-OATS'))
        source = cur.fetchone()['id']
        cur.execute('INSERT INTO lots(product_id,lot_code) VALUES (%s,%s) RETURNING id', (batch['id'], tag+'-BATCH'))
        output = cur.fetchone()['id']
        cur.execute("INSERT INTO transactions(type,occurred_at,business_date,notes) VALUES ('make','2027-04-19 09:00-04','2027-04-19',%s) RETURNING id", (tag,))
        txn = cur.fetchone()['id']
        cur.execute('INSERT INTO transaction_lines(transaction_id,product_id,lot_id,quantity_lb) VALUES (%s,%s,%s,-5)', (txn, oats, source))
        cur.execute('INSERT INTO transaction_lines(transaction_id,product_id,lot_id,quantity_lb) VALUES (%s,%s,%s,10)', (txn, batch['id'], output))
        initial = [yashan_season.Season(starts_on='2026-09-25', ends_on='2027-04-18')]
        yashan_season.set_seasons(cur, owner, initial, 'Initial dates for local test')
    a = psycopg2.connect(isolated_database)
    b = psycopg2.connect(isolated_database)
    api = SimpleNamespace(_entered_by_actor_id=lambda request: owner['id'], _operator_id=lambda request: 'Test owner')

    def edit(conn):
        with conn.cursor(cursor_factory=RealDictCursor) as cur:
            yashan_season.set_seasons(cur, owner, [yashan_season.Season(starts_on='2026-09-25', ends_on='2027-04-20')], 'Owner corrected the end date')

    def post(conn):
        with conn.cursor(cursor_factory=RealDictCursor) as cur:
            yashan_season.lock_for_posting(cur)
            cur.execute('SELECT id FROM lots WHERE id=%s FOR UPDATE', (source,))
            held = lot_holds.after_post(api, cur, action='make', product=batch, transaction_id=txn, output_lot_id=output, request=None, exclude_product_ids=[batch['id']])
            kosher_oats.enforce_posted(api, cur, action='make', product=batch, transaction_id=txn, output_lot_id=output, override=None, request=None, exclude_product_ids=[batch['id']])
            return held
    try:
        if first == 'dates':
            edit(a)
        else:
            with a.cursor(cursor_factory=RealDictCursor) as cur:
                yashan_season.lock_for_posting(cur)
                assert not yashan_season.in_season(cur, date(2027, 4, 19))
        with ThreadPoolExecutor(max_workers=1) as pool:
            def second():
                result = post(b) if first == 'dates' else edit(b)
                b.commit()
                return result
            future = pool.submit(second)
            try:
                with a.cursor(cursor_factory=RealDictCursor) as cur:
                    wait_for_lock(cur, b.get_backend_pid())
                held = post(a) if first == 'posting' else None
            finally:
                a.commit()
            other = future.result(timeout=5)
        if first == 'dates':
            assert other['on_hold'] is True
        else:
            assert held is None
        with a.cursor(cursor_factory=RealDictCursor) as cur:
            assert bool(lot_holds.open_holds(cur, [output])) == (first == 'dates')
    finally:
        a.close()
        b.close()
