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
import main
import ticket_actions
import yashan_season
from tests.test_actor_attribution import client, actors  # noqa: F401
from tests.test_kosher_oats_guard import world, make_body, pack_body, prepare, _product  # noqa: F401
from tests.test_lot_holds_concurrency import wait_for_lock
from tests.test_write_tickets import commit, isolated_database  # noqa: F401
from tests.test_yashan_season import seasons_world  # noqa: F401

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


@pytest.fixture
def posting_world(db_cursor, seasons_world):
    """Pack has a real controlled-oats add-in, so validation and its core both
    read the season. A straight repack would not exercise the missing lock."""
    recipe = _product(db_cursor, 'season pack recipe', 'batch', seasons_world['token'], brand='Setton')
    for ingredient, pounds in ((seasons_world['sunshine']['id'], 10), (seasons_world['oats']['id'], 1)):
        db_cursor.execute('INSERT INTO batch_formulas(product_id,ingredient_product_id,quantity_lb) VALUES (%s,%s,%s)',
                          (recipe['id'], ingredient, pounds))
    db_cursor.execute('UPDATE products SET parent_batch_product_id=%s WHERE id=%s',
                      (recipe['id'], seasons_world['setton']['id']))
    seasons_world['setton']['parent_batch_product_id'] = recipe['id']
    return seasons_world


def _has_season_share_lock(cur):
    cur.execute("""SELECT EXISTS (SELECT 1 FROM pg_locks
                   WHERE relation='public.yashan_seasons'::regclass
                     AND mode='ShareLock' AND granted AND pid=pg_backend_pid()) AS held""")
    return cur.fetchone()['held']


def _posting_trace(monkeypatch):
    """Observe the real helper and PostgreSQL lock; never acquire it ourselves."""
    events, read_locks = [], []
    real_lock, real_read = yashan_season.lock_for_posting, yashan_season.in_season

    def lock(cur):
        events.append('lock')
        return real_lock(cur)

    def read(cur, on=None):
        events.append('read')
        read_locks.append(_has_season_share_lock(cur))
        return real_read(cur, on)

    monkeypatch.setattr(yashan_season, 'lock_for_posting', lock)
    monkeypatch.setattr(yashan_season, 'in_season', read)
    return events, read_locks


def _assert_posting_locked(cur, trace, transaction_id, action):
    events, read_locks = trace
    assert 'read' in events, events
    assert events[0] == 'lock', events
    assert all(read_locks), 'a posting read the season before holding its SHARE lock'
    assert _has_season_share_lock(cur), 'the posting connection lost its SHARE lock'
    cur.execute('SELECT type,status FROM transactions WHERE id=%s', (transaction_id,))
    assert dict(cur.fetchone()) == {'type': action, 'status': 'posted'}
    cur.execute('SELECT count(*) AS n FROM transaction_lines WHERE transaction_id=%s', (transaction_id,))
    assert cur.fetchone()['n'] >= 2, 'the test must exercise actual inventory posting'


def _prepare_posting(client, action, world, actors):
    payload = (make_body(world['sunshine']) if action == 'make'
               else pack_body(world, 'sunshine', 'setton'))
    prepared = prepare(client, f'/{action}/prepare', payload, actors['floor']['key'])
    assert prepared['can_commit'], prepared['blockers']
    return prepared


@pytest.mark.parametrize('action', ['make', 'pack'])
def test_ticket_commit_locks_before_first_season_read(client, db_cursor, posting_world, actors, monkeypatch, action):
    prepared = _prepare_posting(client, action, posting_world, actors)
    trace = _posting_trace(monkeypatch)
    confirmations = [{'lot_id': item['lot_id'], 'method': 'full_code', 'value': item['lot_code']}
                     for item in prepared['draft']['input_plan']]
    saved = commit(client, prepared, actors['floor']['key'], lot_confirmations=confirmations,
                   acknowledged_warnings=[warning['code'] for warning in prepared['warnings']])
    assert saved.status_code == 200, saved.text
    _assert_posting_locked(db_cursor, trace, saved.json()['transaction_id'], action)


@pytest.mark.parametrize('action', ['make', 'pack'])
def test_legacy_core_locks_before_first_season_read(db_cursor, posting_world, actors, monkeypatch, action):
    def no_ticket_validation(*args, **kwargs):
        pytest.fail('legacy core test must not pass through ticket validation')

    monkeypatch.setattr(ticket_actions, 'validate', no_ticket_validation)
    request = main.Request({'type': 'http', 'headers': [],
                            'state': {'actor': actors['floor'], 'key_kind': 'actor'}})
    occurred_at, source = main.validate_inventory_occurred_at(main.get_plant_now(), False)
    trace = _posting_trace(monkeypatch)
    with yashan_season.entry_date(occurred_at):
        if action == 'make':
            req = main.MakeRequest(mode='commit', product_name=posting_world['sunshine']['name'],
                                   batches=1, confirmed_sku=True)
            saved = main._make_commit_core(db_cursor, req, request, occurred_at, source)
        else:
            req = main.PackRequest(mode='commit', source_product=posting_world['sunshine']['name'],
                                   target_product=posting_world['setton']['name'], cases=2)
            saved = main._pack_commit_core(db_cursor, req, request, occurred_at, source)
    assert saved['success'] is True
    _assert_posting_locked(db_cursor, trace, saved['transaction_id'], action)


@pytest.mark.parametrize('action', ['make', 'pack'])
def test_prepare_reads_season_without_posting_lock(client, db_cursor, posting_world, actors, monkeypatch, action):
    trace = _posting_trace(monkeypatch)
    _prepare_posting(client, action, posting_world, actors)
    events, _ = trace
    assert 'read' in events and 'lock' not in events, events
    # The fixture's CREATE INDEX already holds a ShareLock in this rolled-back
    # transaction. Observe the application helper, as in the reviewer's probe,
    # rather than mistake that fixture DDL lock for one taken by Prepare.
