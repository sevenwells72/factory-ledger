"""Lot holds (migration 105, lot_holds.py) against the LOCAL test database only.

Owner decision (requirements card 02.5, 2026-12-03): a Sunshine or Setton batch made
with oats that are not Yashan is SAVED, put ON HOLD and Michael is emailed at once.
It cannot ship until Michael releases it. A regular batch that takes Yashan oats is
still refused (with Override), as in migration 101.
"""
from pathlib import Path

import psycopg2
import pytest

import adjustment_alerts
import kosher_tiers
import lot_holds
import main
from tests.test_actor_attribution import client, actors  # noqa: F401  (fixtures)
from tests.test_kosher_oats_guard import (world, make_body, pack_body, prepare, oats_lots, codes,  # noqa: F401
                                          refused, _empty, _lot)
from tests.test_write_tickets import headers, commit

pytestmark = pytest.mark.db
ROOT = Path(__file__).parents[1]
MIGRATION = ROOT / 'migrations/105_lot_holds.sql'
DOWN = ROOT / 'migrations/down/105_lot_holds_down.sql'


@pytest.fixture
def held_world(db_cursor, world):
    db_cursor.execute(MIGRATION.read_text())
    return world


def _wrong_oats_body(world):
    return make_body(world['sunshine'], ingredient_lots=[{'ingredient_product_id': world['oats']['id'],
                                                          'lot_id': world['reg']['id']}])


def _hold_commit(client, prepared, key):
    confirmations = [{'lot_id': i['lot_id'], 'method': 'full_code', 'value': i['lot_code']}
                     for i in prepared['draft'].get('input_plan') or []]
    return commit(client, prepared, key, lot_confirmations=confirmations, acknowledged_warnings=['KOSHER_OATS_HOLD'])


def _make_held(client, world, actors):
    prepared = prepare(client, '/make/prepare', _wrong_oats_body(world), actors['floor']['key'])
    assert prepared['can_commit'], prepared['blockers']
    made = _hold_commit(client, prepared, actors['floor']['key'])
    assert made.status_code == 200, made.text
    return prepared, made.json()


# ── Save, hold, notify ──────────────────────────────────────────────────────

def test_wrong_oats_is_a_warning_not_a_blocker(client, held_world, actors):
    prepared = prepare(client, '/make/prepare', _wrong_oats_body(held_world), actors['floor']['key'])
    assert 'KOSHER_OATS_REQUIRED' not in codes(prepared) and prepared['can_commit'], prepared['blockers']
    warning = next(w for w in prepared['warnings'] if w['code'] == 'KOSHER_OATS_HOLD')
    assert warning['requires_ack'] is True
    assert 'ON HOLD' in warning['message'] and 'Michael' in warning['message'] and warning['message_es']
    assert prepared['draft']['kosher_hold']['violations'][0]['lot_id'] == held_world['reg']['id']


def test_commit_needs_the_hold_acknowledged(client, held_world, actors):
    prepared = prepare(client, '/make/prepare', _wrong_oats_body(held_world), actors['floor']['key'])
    confirmations = [{'lot_id': i['lot_id'], 'method': 'full_code', 'value': i['lot_code']}
                     for i in prepared['draft']['input_plan']]
    response = commit(client, prepared, actors['floor']['key'], lot_confirmations=confirmations)
    assert response.status_code in (409, 422), response.text


def test_wrong_oats_batch_saved_held_and_owner_emailed(client, db_cursor, held_world, actors):
    prepared, made = _make_held(client, held_world, actors)
    hold = made['lot_hold']
    assert hold['on_hold'] is True and hold['lot_id'] == made['lot_id'] and 'ON HOLD' in made['message']
    assert hold['hold']['owner_email'] == 'queued' and hold['hold']['held_lb'] == 5
    assert 'kosher_override' not in made
    db_cursor.execute('SELECT * FROM lot_holds WHERE lot_id=%s', (made['lot_id'],))
    row = db_cursor.fetchone()
    assert row['reason_code'] == 'KOSHER_OATS_NOT_YASHAN' and row['root_hold_id'] is None
    assert row['released_at'] is None and row['held_by_actor_id'] == actors['floor']['id']
    assert row['transaction_id'] == made['transaction_id']
    db_cursor.execute("SELECT * FROM exceptions WHERE kind='KOSHER_OATS_HOLD' AND transaction_id=%s",
                      (made['transaction_id'],))
    exc = db_cursor.fetchone()
    assert exc['status'] == 'open' and exc['lot_id'] == made['lot_id'] and exc['owner_actor_id'] is not None
    assert exc['ticket_id'] == prepared['ticket_id']
    db_cursor.execute('SELECT kind,action,status FROM adjustment_alerts WHERE transaction_id=%s', (made['transaction_id'],))
    assert dict(db_cursor.fetchone()) == {'kind': 'kosher_oats_hold', 'action': 'make', 'status': 'pending'}
    db_cursor.execute('SELECT count(*) AS n FROM kosher_overrides')
    assert db_cursor.fetchone()['n'] == 0
    # The batch counts in stock as made.
    assert main.lot_on_hand(db_cursor, made['lot_id']) > 0


def test_hold_email_names_batch_lot_person_and_oats(client, db_cursor, held_world, actors):
    _, made = _make_held(client, held_world, actors)
    db_cursor.execute('SELECT *, kind FROM adjustment_alerts WHERE transaction_id=%s', (made['transaction_id'],))
    item = adjustment_alerts.facts(db_cursor, dict(db_cursor.fetchone()), env={})
    email = adjustment_alerts.compose(item, env={})
    assert email['subject'].startswith('On hold, wrong oats: ' + held_world['sunshine']['name'])
    for needle in (made['lot_code'], actors['floor']['name'], held_world['reg']['lot_code'], '5 lb', 'cannot ship'):
        assert needle in email['text'], needle


def test_no_yashan_oats_in_stock_uses_regular_and_holds(client, db_cursor, held_world, actors):
    _empty(db_cursor, held_world['ek']['id'], held_world['oats']['id'])
    prepared = prepare(client, '/make/prepare', make_body(held_world['sunshine']), actors['floor']['key'])
    assert 'KOSHER_OATS_NONE_IN_STOCK' not in codes(prepared) and prepared['can_commit'], prepared['blockers']
    assert oats_lots(prepared, held_world) == {held_world['reg']['id']}
    made = _hold_commit(client, prepared, actors['floor']['key'])
    assert made.status_code == 200, made.text
    assert made.json()['lot_hold']['on_hold'] is True


def test_yashan_oats_batch_is_not_held(client, db_cursor, held_world, actors):
    prepared = prepare(client, '/make/prepare', make_body(held_world['sunshine']), actors['floor']['key'])
    assert not [w for w in prepared['warnings'] if w['code'] == 'KOSHER_OATS_HOLD']
    made = commit(client, prepared, actors['floor']['key'])
    assert made.status_code == 200, made.text
    assert 'lot_hold' not in made.json()
    db_cursor.execute('SELECT count(*) AS n FROM lot_holds')
    assert db_cursor.fetchone()['n'] == 0


def test_regular_batch_taking_yashan_oats_is_not_held(client, db_cursor, held_world, actors):
    body = make_body(held_world['regular'], ingredient_lots=[{'ingredient_product_id': held_world['oats']['id'],
                                                              'lot_id': held_world['ek']['id']}])
    prepared = prepare(client, '/make/prepare', body, actors['floor']['key'])
    assert prepared['can_commit'], prepared['blockers']
    assert not [w for w in prepared['warnings'] if w['code'] == 'KOSHER_OATS_HOLD']
    made = commit(client, prepared, actors['floor']['key'],
                  lot_confirmations=[{'lot_id': i['lot_id'], 'method': 'full_code', 'value': i['lot_code']}
                                     for i in prepared['draft']['input_plan']])
    assert made.status_code == 200, made.text
    assert 'lot_hold' not in made.json()


def test_make_screen_marks_the_lot_that_would_hold(client, held_world, actors):
    prepared = prepare(client, '/make/prepare', make_body(held_world['sunshine'], formula_entry=True),
                       actors['floor']['key'], confirm=False)
    card = next(i for i in prepared['draft']['formula_entry']['ingredients']
                if i['product_id'] == held_world['oats']['id'])
    flags = {c['lot_id']: c['kosher_hold'] for c in card['candidates']}
    assert flags == {held_world['ek']['id']: False, held_world['reg']['id']: True}


# ── Cannot ship; packing carries the hold ───────────────────────────────────

def test_held_lot_left_out_of_ship_picks_and_explicit_pick_refused(client, db_cursor, held_world, actors):
    _, made = _make_held(client, held_world, actors)
    lots = [{'lot_id': made['lot_id'], 'lot_code': made['lot_code'], 'kosher_tier': 'regular'},
            {'lot_id': held_world['sun_lot']['id'], 'lot_code': held_world['sun_lot']['lot_code'], 'kosher_tier': 'regular'}]
    kept = kosher_tiers.sale_lots(db_cursor, held_world['sunshine']['id'], lots)
    assert [lot['lot_id'] for lot in kept] == [held_world['sun_lot']['id']]
    with pytest.raises(main.HTTPException) as caught:
        lot_holds.refuse(db_cursor, [made['lot_id']])
    assert caught.value.status_code == 409 and caught.value.detail['error_code'] == 'LOT_ON_HOLD'
    assert 'Michael' in caught.value.detail['message']
    lot_holds.refuse(db_cursor, [held_world['sun_lot']['id'], None])     # not held: no error


def test_database_refuses_a_ship_line_on_a_held_lot(client, db_cursor, held_world, actors):
    _, made = _make_held(client, held_world, actors)
    db_cursor.execute("INSERT INTO transactions(type,notes) VALUES ('ship','hold test') RETURNING id")
    ship_id = db_cursor.fetchone()['id']
    db_cursor.execute('SAVEPOINT ship_try')
    with pytest.raises(psycopg2.Error, match='LOT_ON_HOLD'):
        db_cursor.execute('INSERT INTO transaction_lines(transaction_id,product_id,lot_id,quantity_lb) VALUES (%s,%s,%s,-1)',
                          (ship_id, held_world['sunshine']['id'], made['lot_id']))
    db_cursor.execute('ROLLBACK TO SAVEPOINT ship_try')
    # Other movements of a held lot (an adjustment) are not blocked.
    db_cursor.execute("INSERT INTO transactions(type,notes) VALUES ('adjust','hold test') RETURNING id")
    db_cursor.execute('INSERT INTO transaction_lines(transaction_id,product_id,lot_id,quantity_lb) VALUES (%s,%s,%s,-1)',
                      (db_cursor.fetchone()['id'], held_world['sunshine']['id'], made['lot_id']))


def test_packing_a_held_batch_gives_a_held_finished_lot(client, db_cursor, held_world, actors):
    _, made = _make_held(client, held_world, actors)
    _empty(db_cursor, held_world['sun_lot']['id'], held_world['sunshine']['id'])   # only the held batch is left
    prepared = prepare(client, '/pack/prepare', pack_body(held_world, 'sunshine', 'setton', cases=1),
                       actors['floor']['key'])
    assert prepared['can_commit'], prepared['blockers']
    # The worker is told BEFORE saving that the packed lot will be held, and must tick it.
    warning = next(w for w in prepared['warnings'] if w['code'] == 'PACKED_LOT_WILL_BE_HELD')
    assert warning['requires_ack'] is True and made['lot_code'] in warning['message'] and 'ON HOLD' in warning['message']
    confirmations = [{'lot_id': i['lot_id'], 'method': 'full_code', 'value': i['lot_code']}
                     for i in prepared['draft']['input_plan']]
    unticked = commit(client, prepared, actors['floor']['key'], lot_confirmations=confirmations)
    assert unticked.status_code != 200
    packed = commit(client, prepared, actors['floor']['key'], lot_confirmations=confirmations,
                    acknowledged_warnings=['PACKED_LOT_WILL_BE_HELD'])
    assert packed.status_code == 200, packed.text
    body = packed.json()
    assert body['lot_hold']['carried_from'][0]['from_lot_id'] == made['lot_id']
    assert 'ON HOLD' in body['lot_hold']['message']       # what the Recorded screen shows
    db_cursor.execute('SELECT id FROM lot_holds WHERE lot_id=%s', (made['lot_id'],))
    root = db_cursor.fetchone()['id']
    db_cursor.execute('SELECT root_hold_id,released_at FROM lot_holds WHERE lot_id=%s', (body['output_lot_id'],))
    assert dict(db_cursor.fetchone()) == {'root_hold_id': root, 'released_at': None}


def test_packing_from_a_lot_list_that_names_a_held_batch_holds_the_packed_lot(client, db_cursor, held_world, actors):
    # Pack lot list (PR 269): the held batch is one of several listed lots and gets only a small share.
    # It must still be a real consumption line, so the hold follows to the packed lot.
    _, made = _make_held(client, held_world, actors)
    listed = [held_world['sun_lot']['id'], made['lot_id']]
    prepared = prepare(client, '/pack/prepare', pack_body(held_world, 'sunshine', 'setton', cases=1, source_lot_ids=listed),
                       actors['floor']['key'])
    assert prepared['can_commit'], prepared['blockers']
    assert {'PACK_LOT_SPLIT', 'PACKED_LOT_WILL_BE_HELD'} <= {w['code'] for w in prepared['warnings']}
    shares = {r['lot_id']: r['quantity_lb'] for r in prepared['draft']['lot_split']['split']}
    assert set(shares) == set(listed) and min(shares.values()) >= 0.01
    confirmations = [{'lot_id': i['lot_id'], 'method': 'full_code', 'value': i['lot_code']}
                     for i in prepared['draft']['input_plan']]
    packed = commit(client, prepared, actors['floor']['key'], lot_confirmations=confirmations,
                    acknowledged_warnings=['PACKED_LOT_WILL_BE_HELD'])
    assert packed.status_code == 200, packed.text
    body = packed.json()
    assert body['lot_hold']['carried_from'][0]['from_lot_id'] == made['lot_id']
    db_cursor.execute('SELECT lot_id FROM transaction_lines WHERE transaction_id=%s AND quantity_lb<0 AND lot_id=ANY(%s)',
                      (body['transaction_id'], listed))
    assert {r['lot_id'] for r in db_cursor.fetchall()} == set(listed)
    db_cursor.execute('SELECT released_at FROM lot_holds WHERE lot_id=%s', (body['output_lot_id'],))
    assert db_cursor.fetchone()['released_at'] is None


def test_lot_list_too_small_to_give_the_held_batch_a_share_is_refused(client, db_cursor, held_world, actors):
    # Codex review of PR 269: 0.02 lb over three listed lots once left one lot a 0.00 line. When that lot was
    # the held batch, the packed lot was saved with no hold. Now the draft is refused; with 0.01 lb per listed
    # lot every lot (the held one too) is a real line and the hold follows.
    from tests.test_kosher_oats_guard import _lot
    _, made = _make_held(client, held_world, actors)
    extra = _lot(db_cursor, held_world['sunshine']['id'], 'SUN-EXTRA-269', 100, 1)
    listed = [held_world['sun_lot']['id'], extra['id'], made['lot_id']]
    key = actors['floor']['key']
    refused = prepare(client, '/pack/prepare', pack_body(held_world, 'sunshine', 'setton', cases=1, case_weight_lb=0.02,
                                                         source_lot_ids=listed), key)
    assert not refused['can_commit'] and codes(refused) == ['PACK_TOTAL_TOO_SMALL']
    prepared = prepare(client, '/pack/prepare', pack_body(held_world, 'sunshine', 'setton', cases=1, case_weight_lb=0.03,
                                                          source_lot_ids=listed), key)
    assert prepared['can_commit'], prepared['blockers']
    assert [r['quantity_lb'] for r in prepared['draft']['lot_split']['split']] == [0.01, 0.01, 0.01]
    assert 'PACKED_LOT_WILL_BE_HELD' in {w['code'] for w in prepared['warnings']}
    confirmations = [{'lot_id': i['lot_id'], 'method': 'full_code', 'value': i['lot_code']}
                     for i in prepared['draft']['input_plan']]
    packed = commit(client, prepared, key, lot_confirmations=confirmations, acknowledged_warnings=['PACKED_LOT_WILL_BE_HELD'])
    assert packed.status_code == 200, packed.text
    body = packed.json()
    assert body['lot_hold']['carried_from'][0]['from_lot_id'] == made['lot_id']
    db_cursor.execute('SELECT quantity_lb FROM transaction_lines WHERE transaction_id=%s AND lot_id=%s',
                      (body['transaction_id'], made['lot_id']))
    assert float(db_cursor.fetchone()['quantity_lb']) == -0.01
    db_cursor.execute('SELECT released_at FROM lot_holds WHERE lot_id=%s', (body['output_lot_id'],))
    assert db_cursor.fetchone()['released_at'] is None

def test_ship_shortage_names_the_held_stock(client, db_cursor, held_world, actors):
    """Owner staging test item 1: with only held stock, the refusal says ON HOLD, not just 'Only 0 lb'."""
    import ship_tickets
    _, made = _make_held(client, held_world, actors)
    _empty(db_cursor, held_world['sun_lot']['id'], held_world['sunshine']['id'])
    product = dict(held_world['sunshine'], case_size_lb=None)
    with pytest.raises(main.HTTPException) as caught:
        ship_tickets.stock_shortage(product, 0, 10, api=main, cur=db_cursor)
    detail = caught.value.detail
    assert detail['error_code'] == 'INSUFFICIENT_STOCK'
    assert 'ON HOLD' in detail['message'] and made['lot_code'] in detail['message'] and 'Michael' in detail['message']
    assert 'RETENIDO' in detail['message_es'] and detail['on_hold_lb'] > 0
    assert detail['on_hold_lot_codes'] == [made['lot_code']]


def test_ship_shortage_without_holds_reads_as_before(db_cursor, held_world):
    import ship_tickets
    with pytest.raises(main.HTTPException) as caught:
        ship_tickets.stock_shortage(dict(held_world['sunshine'], case_size_lb=None), 0, 10, api=main, cur=db_cursor)
    assert 'ON HOLD' not in caught.value.detail['message'] and caught.value.detail['on_hold_lb'] is None


def test_held_lot_shows_on_hold_on_receipt_and_lot_pickers(client, db_cursor, held_world, actors):
    """Owner staging test item 2: never 'Active' on the receipt; marked in the Pack/lot pickers."""
    _, made = _make_held(client, held_world, actors)
    receipt = client.get('/receipts/' + made['receipt_number'], headers=headers(actors['floor']['key']))
    assert receipt.status_code == 200, receipt.text
    lot = next(l for l in receipt.json()['lots'] if l['id'] == made['lot_id'])
    assert lot['status'] == 'on_hold' and lot['on_hold'] is True
    listed = client.get('/entry/lots', params={'product_id': held_world['sunshine']['id']},
                        headers=headers(actors['floor']['key']))
    assert listed.status_code == 200, listed.text
    rows = {row['lot_id']: row for row in listed.json()['lots']}
    assert rows[made['lot_id']]['on_hold'] is True
    assert not rows[held_world['sun_lot']['id']].get('on_hold')


# ── Michael releases ─────────────────────────────────────────────────────────

def _exception_id(cur, transaction_id):
    cur.execute("SELECT id FROM exceptions WHERE kind='KOSHER_OATS_HOLD' AND transaction_id=%s", (transaction_id,))
    return cur.fetchone()['id']


def test_owner_release_frees_the_lot_and_everything_packed_from_it(client, db_cursor, held_world, actors):
    _, made = _make_held(client, held_world, actors)
    db_cursor.execute("INSERT INTO lots(product_id,lot_code) VALUES (%s,'HOLD-CHILD') RETURNING id",
                      (held_world['setton']['id'],))
    child = db_cursor.fetchone()['id']
    db_cursor.execute('SELECT id FROM lot_holds WHERE lot_id=%s', (made['lot_id'],))
    root = db_cursor.fetchone()['id']
    db_cursor.execute('''INSERT INTO lot_holds(lot_id,reason_code,root_hold_id,transaction_id)
                         VALUES (%s,'KOSHER_OATS_NOT_YASHAN',%s,%s)''', (child, root, made['transaction_id']))
    exception_id = _exception_id(db_cursor, made['transaction_id'])
    path = f'/exceptions/{exception_id}/resolve'
    listed = client.get('/exceptions?kind=KOSHER_OATS_HOLD', headers=headers(actors['owner']['key'])).json()
    item = next(e for e in listed['exceptions'] if e['id'] == exception_id)
    assert item['allowed_actions'] == ['released']
    denied = client.post(path, json={'resolution_kind': 'released', 'note': 'Setton OK in writing'},
                         headers=headers(actors['floor']['key']))
    assert denied.status_code in (403, 409), denied.text
    short = client.post(path, json={'resolution_kind': 'released', 'note': 'ok'}, headers=headers(actors['owner']['key']))
    assert short.status_code == 422, short.text
    response = client.post(path, json={'resolution_kind': 'released', 'note': 'Setton OK in writing'},
                           headers=headers(actors['owner']['key']))
    assert response.status_code == 200, response.text
    db_cursor.execute('SELECT lot_id,released_by_actor_id,release_note FROM lot_holds WHERE id=%s OR root_hold_id=%s',
                      (root, root))
    rows = db_cursor.fetchall()
    assert {r['lot_id'] for r in rows} == {made['lot_id'], child}
    assert all(r['released_by_actor_id'] == actors['owner']['id'] and r['release_note'] == 'Setton OK in writing'
               for r in rows)
    assert lot_holds.open_holds(db_cursor, [made['lot_id'], child]) == {}
    db_cursor.execute('SELECT status,resolution_kind FROM exceptions WHERE id=%s', (exception_id,))
    assert dict(db_cursor.fetchone()) == {'status': 'resolved', 'resolution_kind': 'released'}


def test_holds_are_never_deleted_or_released_twice(client, db_cursor, held_world, actors):
    _, made = _make_held(client, held_world, actors)
    for statement in ('DELETE FROM lot_holds WHERE lot_id=%s',
                      "UPDATE lot_holds SET reason_code='KOSHER_OATS_NOT_YASHAN', detail='{}' WHERE lot_id=%s",
                      'UPDATE lot_holds SET released_at=now() WHERE lot_id=%s'):      # no who / note
        db_cursor.execute('SAVEPOINT hold_try')
        with pytest.raises(psycopg2.Error):
            db_cursor.execute(statement, (made['lot_id'],))
        db_cursor.execute('ROLLBACK TO SAVEPOINT hold_try')


# ── Owner staging test, second round (2026-12-09): the hold is visible everywhere, and so is its release ──

def _release(client, db_cursor, made, actors, note='Setton confirmed these oats in writing'):
    exception_id = _exception_id(db_cursor, made['transaction_id'])
    response = client.post(f'/exceptions/{exception_id}/resolve', json={'resolution_kind': 'released', 'note': note},
                           headers=headers(actors['owner']['key']))
    assert response.status_code == 200, response.text
    db_cursor.execute('SELECT resolution_receipt_number FROM exceptions WHERE id=%s', (exception_id,))
    return db_cursor.fetchone()['resolution_receipt_number']


def test_ship_lot_choice_lists_held_lots_as_not_shippable(client, db_cursor, held_world, actors):
    """Gap 3: 'Choose actual lot(s)' no longer leaves a held lot out without a word."""
    _, made = _make_held(client, held_world, actors)
    path, params = '/ship/lots', {'product_id': held_world['sunshine']['id']}
    listed = client.get(path, params=params, headers=headers(actors['floor']['key']))
    assert listed.status_code == 200, listed.text
    body = listed.json()
    assert made['lot_id'] not in [lot['lot_id'] for lot in body['lots']]          # still never a choice
    assert [(lot['lot_id'], lot['lot_code']) for lot in body['held_lots']] == [(made['lot_id'], made['lot_code'])]
    assert body['held_lots'][0]['on_hand_lb'] > 0
    _release(client, db_cursor, made, actors)
    body = client.get(path, params=params, headers=headers(actors['floor']['key'])).json()
    assert body['held_lots'] == [] and made['lot_id'] in [lot['lot_id'] for lot in body['lots']]


def test_ship_lot_choice_without_105_has_no_held_lots(client, world, actors):
    body = client.get('/ship/lots', params={'product_id': world['sunshine']['id']},
                      headers=headers(actors['floor']['key'])).json()
    assert body['held_lots'] == []


def test_on_hold_marker_on_every_list_that_names_the_lot(client, db_cursor, held_world, actors):
    """Gap 2: Today's entries, dashboard search, the lot panel, Daily Entries, Ledger History, the trace report."""
    _, made = _make_held(client, held_world, actors)
    floor, product_id = headers(actors['floor']['key']), held_world['sunshine']['id']
    day = main.get_plant_now().date().isoformat()

    def views():
        today = client.get('/receipts?summary=true&limit=500', headers=floor).json()['receipts']
        entry = next(r for r in today if r['receipt_number'] == made['receipt_number'])
        search = client.get('/dashboard/api/search', params={'q': made['lot_code']}).json()['lots']
        found = next(l for l in search if l['lot_id'] == made['lot_id'])
        panel = client.get('/dashboard/api/lot/' + made['lot_code'], params={'product_id': product_id}).json()
        daily = client.get('/dashboard/api/activity/daily-entries', params={'date': day}).json()['entries']
        daily_line = next(l for e in daily if e['transaction_id'] == made['transaction_id']
                          for l in e['lines'] if l['lot_id'] == made['lot_id'])
        history = client.get('/transactions/history', params={'since': day, 'until': day, 'limit': 1000},
                             headers=floor).json()['transactions']
        history_line = next(l for tx in history if tx['id'] == made['transaction_id']
                            for l in tx['lines'] if l['lot_id'] == made['lot_id'])
        trace = client.get('/dashboard/api/lot-report/' + made['lot_code'], params={'product_id': product_id},
                           headers=floor).json()
        return entry, found, panel, daily_line, history_line, trace

    entry, found, panel, daily_line, history_line, trace = views()
    assert entry['on_hold_lots'] == [made['lot_code']]
    assert found['on_hold'] is True and panel['on_hold'] is True
    assert daily_line['on_hold'] is True and history_line['on_hold'] is True
    held = [h for h in trace['lot_holds'] if h['lot_id'] == made['lot_id']]
    assert len(held) == 1 and held[0]['released_at'] is None and held[0]['carried'] is False
    assert held[0]['lot_code'] == made['lot_code'] and held[0]['reason_code'] == 'KOSHER_OATS_NOT_YASHAN'
    # The oats lot the batch consumed is not on hold and carries no marker.
    oats_line = next(l for tx in client.get('/transactions/history', params={'since': day, 'until': day, 'limit': 1000},
                                            headers=floor).json()['transactions'] if tx['id'] == made['transaction_id']
                     for l in tx['lines'] if l['lot_id'] == held_world['reg']['id'])
    assert 'on_hold' not in oats_line

    _release(client, db_cursor, made, actors, note='Setton confirmed these oats in writing')
    entry, found, panel, daily_line, history_line, trace = views()
    assert 'on_hold_lots' not in entry and 'on_hold' not in found and 'on_hold' not in panel
    assert 'on_hold' not in daily_line and 'on_hold' not in history_line
    released = next(h for h in trace['lot_holds'] if h['lot_id'] == made['lot_id'])      # released, still listed
    assert released['released_at'] is not None and released['release_note'] == 'Setton confirmed these oats in writing'
    assert released['released_by'] == actors['owner']['name']


def test_lists_keep_their_shape_without_holds(client, db_cursor, world, actors):
    """Before 105 (and for any lot never held) no answer gains a hold field."""
    floor = headers(actors['floor']['key'])
    code, product_id = world['sun_lot']['lot_code'], world['sunshine']['id']
    panel = client.get('/dashboard/api/lot/' + code, params={'product_id': product_id}).json()
    search = client.get('/dashboard/api/search', params={'q': code}).json()['lots']
    trace = client.get('/dashboard/api/lot-report/' + code, params={'product_id': product_id}, headers=floor).json()
    assert 'on_hold' not in panel and all('on_hold' not in lot for lot in search) and 'lot_holds' not in trace
    assert lot_holds.history(db_cursor, [world['sun_lot']['id']]) == []
    assert lot_holds.flag(db_cursor, [{'lot_id': world['sun_lot']['id']}]) == [{'lot_id': world['sun_lot']['id']}]


def test_receipts_say_the_hold_was_released_and_show_the_note(client, db_cursor, held_world, actors):
    """Gap 4: after a release the Make receipt says released (who, when, note), and the
    release receipt itself carries the typed note and names every lot it freed."""
    _, made = _make_held(client, held_world, actors)
    floor = headers(actors['floor']['key'])
    before = client.get('/receipts/' + made['receipt_number'], headers=floor).json()
    assert [(h['lot_id'], h['released_at']) for h in before['lot_holds']] == [(made['lot_id'], None)]
    assert before['lot_holds'][0]['held_by'] == actors['floor']['name']

    db_cursor.execute("INSERT INTO lots(product_id,lot_code) VALUES (%s,'HOLD-CHILD-2') RETURNING id",
                      (held_world['setton']['id'],))
    child = db_cursor.fetchone()['id']
    db_cursor.execute('SELECT id FROM lot_holds WHERE lot_id=%s', (made['lot_id'],))
    root = db_cursor.fetchone()['id']
    db_cursor.execute("""INSERT INTO lot_holds(lot_id,reason_code,root_hold_id,transaction_id)
                         VALUES (%s,'KOSHER_OATS_NOT_YASHAN',%s,%s)""", (child, root, made['transaction_id']))
    note = 'Setton confirmed these oats in writing'
    release_number = _release(client, db_cursor, made, actors, note=note)
    assert release_number

    after = client.get('/receipts/' + made['receipt_number'], headers=floor).json()
    hold = after['lot_holds'][0]
    assert hold['released_at'] is not None and hold['release_note'] == note
    assert hold['released_by'] == actors['owner']['name']
    lot = next(l for l in after['lots'] if l['id'] == made['lot_id'])
    assert lot['status'] != 'on_hold' and 'on_hold' not in lot                     # the live lot status is free again

    release = client.get('/receipts/' + release_number, headers=headers(actors['owner']['key']))
    assert release.status_code == 200, release.text
    freed = release.json()['lot_holds']
    assert {h['lot_id'] for h in freed} == {made['lot_id'], child}                 # the batch and what was packed from it
    assert all(h['release_note'] == note and h['released_by'] == actors['owner']['name'] and h['released_at']
               for h in freed)
    assert [h['carried'] for h in freed] == [False, True]


def test_todays_entries_reads_holds_once_for_the_whole_page(client, db_cursor, held_world, actors):
    """The ON HOLD marker costs two fixed queries for the whole page (the switch, the holds),
    on top of the page's own two; tests/test_assistant_today_entries.py holds that at 601 entries."""
    import write_tickets
    from tests.test_assistant_today_entries import CountingCursor
    _make_held(client, held_world, actors)
    counted = CountingCursor(db_cursor)
    result = write_tickets.receipt_summaries(main, counted, main.get_plant_now().date())
    assert result['receipts'][0]['on_hold_lots'] and counted.calls == 4


def test_a_receipt_with_no_hold_keeps_its_shape(client, db_cursor, held_world, actors):
    prepared = prepare(client, '/make/prepare', make_body(held_world['sunshine']), actors['floor']['key'])
    assert prepared['can_commit'], prepared['blockers']
    confirmations = [{'lot_id': i['lot_id'], 'method': 'full_code', 'value': i['lot_code']}
                     for i in prepared['draft'].get('input_plan') or []]
    made = commit(client, prepared, actors['floor']['key'], lot_confirmations=confirmations)
    assert made.status_code == 200, made.text
    receipt = client.get('/receipts/' + made.json()['receipt_number'], headers=headers(actors['floor']['key'])).json()
    assert 'lot_holds' not in receipt
    today = client.get('/receipts?summary=true&limit=500', headers=headers(actors['floor']['key'])).json()['receipts']
    assert all('on_hold_lots' not in row for row in today)


# ── Switched off until 105; migrations rerun; down refuses with history ─────

def test_without_105_wrong_oats_still_refused(client, world, actors):
    prepared = prepare(client, '/make/prepare', _wrong_oats_body(world), actors['floor']['key'])
    assert 'KOSHER_OATS_REQUIRED' in codes(prepared) and prepared['can_commit'] is False
    assert 'kosher_hold' not in prepared['draft']


def test_migration_reruns_and_down_refuses_with_holds(client, db_cursor, held_world, actors):
    db_cursor.execute(MIGRATION.read_text())
    db_cursor.execute("SELECT pg_get_constraintdef(oid) AS d FROM pg_constraint WHERE conname='adjustment_alerts_kind_check'")
    definition = db_cursor.fetchone()['d']
    for kind in ('large_adjustment', 'kosher_override', 'kosher_oats_hold'):
        assert kind in definition
    _make_held(client, held_world, actors)
    db_cursor.execute('SAVEPOINT down_try')
    with pytest.raises(psycopg2.Error, match='keep it'):
        db_cursor.execute(DOWN.read_text())
    db_cursor.execute('ROLLBACK TO SAVEPOINT down_try')


def test_down_reverts_cleanly_without_holds(db_cursor, held_world):
    db_cursor.execute(DOWN.read_text())
    assert not lot_holds.active(db_cursor)
    db_cursor.execute("SELECT to_regclass('public.lot_holds') AS t")
    assert db_cursor.fetchone()['t'] is None
    db_cursor.execute("SELECT pg_get_constraintdef(oid) AS d FROM pg_constraint WHERE conname='adjustment_alerts_kind_check'")
    definition = db_cursor.fetchone()['d']
    assert 'kosher_override' in definition and 'kosher_oats_hold' not in definition
    db_cursor.execute(MIGRATION.read_text())                       # and back up again
    assert lot_holds.active(db_cursor)


def test_release_receipt_reports_another_open_root_on_the_same_lot(client, db_cursor, held_world, actors):
    _, made = _make_held(client, held_world, actors)
    db_cursor.execute("INSERT INTO lots(product_id,lot_code) VALUES (%s,'TWO-ROOTS-PACK') RETURNING id", (held_world['setton']['id'],))
    child = db_cursor.fetchone()['id']
    root = lot_holds._root(db_cursor, {'transaction_id': made['transaction_id'], 'lot_id': made['lot_id']})
    lot_holds._insert(db_cursor, child, made['transaction_id'], actors['floor']['id'], {}, root)
    # A second independent root on the packed lot must survive release of the first.
    lot_holds._insert(db_cursor, child, made['transaction_id'], actors['floor']['id'], {})
    number = _release(client, db_cursor, made, actors)
    receipt = client.get('/receipts/' + number, headers=headers(actors['owner']['key'])).json()
    held_child = next(h for h in receipt['lot_holds'] if h['lot_id'] == child)
    assert held_child['released_at'] is not None and held_child['on_hold'] is True
    assert len([h for h in receipt['lot_holds'] if h['lot_id'] == child]) == 1  # only this release's root
    assert lot_holds.open_holds(db_cursor, [child])


# ── Owner staging retest (2026-12-11), test 6: the on-hand lot rows and Recent Entries ──

def _on_hand_and_recent(client, monkeypatch, world, actors):
    """The four dashboard answers that list lots or ledger lines without a marker until now."""
    monkeypatch.setattr(main, '_load_dashboard_config', lambda: {
        'batch_skus': [], 'finished_goods_panels': [{'id': 'hold-test', 'title': 'Hold test',
                                                     'skus': [world['setton']['name']]}]})
    monkeypatch.setattr(main, '_production_family_from_name', lambda name: 'granola')
    batches = client.get('/dashboard/api/inventory/batches').json()['batches']
    batch_lots = {lot['lot_code']: lot for b in batches for lot in b['lots']}
    panels = client.get('/dashboard/api/inventory/finished-goods').json()['panels']
    finished_lots = {lot['lot_code']: lot for p in panels for product in p['products'] for lot in product['lots']}
    product_lots = {lot['lot_code']: lot for lot in client.get(
        f"/dashboard/api/product/{world['sunshine']['id']}/lots").json()['lots']}
    recent = client.get('/ledger/recent?limit=50', headers=headers(actors['floor']['key'])).json()['events']
    return batch_lots, finished_lots, product_lots, recent


def _recent_lines(recent, transaction_id):
    event = next(e for e in recent if e['event_kind'] == 'transaction' and e['transaction_id'] == transaction_id)
    return {line['lot_code']: line for line in event['lines']}


def test_on_hold_marker_on_the_on_hand_lot_rows_and_recent_entries(client, db_cursor, held_world, actors, monkeypatch):
    _, made = _make_held(client, held_world, actors)
    _empty(db_cursor, held_world['sun_lot']['id'], held_world['sunshine']['id'])   # only the held batch is left
    prepared = prepare(client, '/pack/prepare', pack_body(held_world, 'sunshine', 'setton', cases=1),
                       actors['floor']['key'])
    confirmations = [{'lot_id': i['lot_id'], 'method': 'full_code', 'value': i['lot_code']}
                     for i in prepared['draft']['input_plan']]
    packed = commit(client, prepared, actors['floor']['key'], lot_confirmations=confirmations,
                    acknowledged_warnings=['PACKED_LOT_WILL_BE_HELD'])
    assert packed.status_code == 200, packed.text
    packed = packed.json()
    db_cursor.execute('SELECT lot_code FROM lots WHERE id=%s', (packed['output_lot_id'],))
    packed_code = db_cursor.fetchone()['lot_code']
    line_keys = {'product_name', 'quantity', 'unit', 'lot_code'}

    batch_lots, finished_lots, product_lots, recent = _on_hand_and_recent(client, monkeypatch, held_world, actors)
    # Batch Inventory On-Hand: the held batch lot is marked; a regular batch lot is not.
    assert batch_lots[made['lot_code']]['on_hold'] is True
    assert 'on_hold' not in batch_lots[held_world['reg_batch_lot']['lot_code']]
    # Finished goods on hand: the lot packed from the held batch carries the hold.
    assert finished_lots[packed_code]['on_hold'] is True
    # The product's own lot list: the held lot is marked, the emptied older lot is not.
    assert product_lots[made['lot_code']]['on_hold'] is True
    assert 'on_hold' not in product_lots[held_world['sun_lot']['lot_code']]
    # No answer gained a lot id; only the marker was added.
    for lot in (batch_lots[made['lot_code']], finished_lots[packed_code], product_lots[made['lot_code']]):
        assert 'lot_id' not in lot and 'id' not in lot
    # Recent Entries: the held batch line and the held packed line are marked, the oats line is not.
    make_lines = _recent_lines(recent, made['transaction_id'])
    assert make_lines[made['lot_code']]['on_hold'] is True
    assert set(make_lines[made['lot_code']]) == line_keys | {'on_hold'}
    assert set(make_lines[held_world['reg']['lot_code']]) == line_keys
    pack_lines = _recent_lines(recent, packed['transaction_id'])
    assert pack_lines[packed_code]['on_hold'] is True and pack_lines[made['lot_code']]['on_hold'] is True

    _release(client, db_cursor, made, actors)      # releasing the batch frees everything packed from it
    batch_lots, finished_lots, product_lots, recent = _on_hand_and_recent(client, monkeypatch, held_world, actors)
    assert 'on_hold' not in batch_lots[made['lot_code']] and 'on_hold' not in finished_lots[packed_code]
    assert 'on_hold' not in product_lots[made['lot_code']]
    assert set(_recent_lines(recent, made['transaction_id'])[made['lot_code']]) == line_keys
    assert all(set(line) == line_keys for line in _recent_lines(recent, packed['transaction_id']).values())


def test_on_hand_lists_and_recent_entries_keep_their_shape_without_105(client, db_cursor, world, actors, monkeypatch):
    """Before migration 105 nothing in these four answers changes: no marker and no lot id."""
    prepared = prepare(client, '/make/prepare', make_body(world['regular']), actors['floor']['key'])
    made = _hold_commit(client, prepared, actors['floor']['key'])
    assert made.status_code == 200, made.text
    made = made.json()
    batch_lots, finished_lots, product_lots, recent = _on_hand_and_recent(client, monkeypatch, world, actors)
    assert set(batch_lots[made['lot_code']]) == {'lot_code', 'on_hand_lbs', 'product_id', 'default_batch_lb', 'batch_count'}
    assert all('on_hold' not in lot and 'lot_id' not in lot
               for lots in (batch_lots, finished_lots, product_lots) for lot in lots.values())
    assert all(set(line) == {'product_name', 'quantity', 'unit', 'lot_code'}
               for line in _recent_lines(recent, made['transaction_id']).values())


@pytest.mark.parametrize('depleted', [False, True])
def test_product_lot_history_flags_held_lots_until_release(client, db_cursor, held_world, actors, monkeypatch, depleted):
    _, made = _make_held(client, held_world, actors)
    if depleted:
        pounds = main.lot_on_hand(db_cursor, made['lot_id'])
        db_cursor.execute("INSERT INTO transactions(type,notes) VALUES ('adjust','Local test: depleted held lot') RETURNING id")
        db_cursor.execute('INSERT INTO transaction_lines(transaction_id,product_id,lot_id,quantity_lb) VALUES (%s,%s,%s,%s)',
                          (db_cursor.fetchone()['id'], held_world['sunshine']['id'], made['lot_id'], -pounds))
    real_lookup, calls = lot_holds.open_holds, []

    def lookup(cur, ids):
        calls.append(list(ids))
        return real_lookup(cur, ids)

    monkeypatch.setattr(lot_holds, 'open_holds', lookup)
    path = f"/dashboard/api/inventory/{held_world['sunshine']['id']}/lot-history"
    response = client.get(path, headers=headers(actors['floor']['key']))
    assert response.status_code == 200, response.text
    lots = {lot['lot_id']: lot for lot in response.json()['lots']}
    assert lots[made['lot_id']]['on_hold'] is True
    assert (lots[made['lot_id']]['remaining'] == 0) is depleted
    assert 'on_hold' not in lots[held_world['sun_lot']['id']]
    assert len(calls) == 1 and set(calls[0]) == set(lots), 'one bulk lookup, not one per lot'
    _release(client, db_cursor, made, actors)
    calls.clear()
    released = client.get(path, headers=headers(actors['floor']['key']))
    assert released.status_code == 200, released.text
    assert all('on_hold' not in lot for lot in released.json()['lots'])
    assert len(calls) == 1


def test_product_lot_history_before_105_has_no_hold_fields_or_table_read(client, db_cursor, world, actors):
    db_cursor.execute("SELECT to_regclass('public.lot_holds') AS table_name")
    assert db_cursor.fetchone()['table_name'] is None
    response = client.get(f"/dashboard/api/inventory/{world['sunshine']['id']}/lot-history",
                          headers=headers(actors['floor']['key']))
    assert response.status_code == 200, response.text
    assert response.json()['lots']
    assert all('on_hold' not in lot for lot in response.json()['lots'])


@pytest.mark.parametrize('explicit', [True, False])
def test_blocked_ship_notifies_michael_once_after_rollback(client, db_cursor, held_world, actors, explicit, monkeypatch):
    import person_notices
    from tests.test_health_v3 import _seed_customer
    _, made = _make_held(client, held_world, actors)
    _empty(db_cursor, held_world['sun_lot']['id'], held_world['sunshine']['id'])
    db_cursor.execute((ROOT/'migrations/109_person_notices.sql').read_text())
    monkeypatch.setattr(person_notices, 'recipient_actor', lambda cur, name: actors['owner']['id'])
    monkeypatch.setattr(person_notices, 'emails_to', lambda *args: [])
    payload = dict(customer_id=_seed_customer(db_cursor)[0], product_id=held_world['sunshine']['id'],
                   quantity_lb=5, order_reference='held test', bol_reference='BOL-X')
    if explicit:
        payload['lot_id'] = made['lot_id']
    for _ in range(2):
        response = client.post('/ship/prepare', json=payload, headers=headers(actors['owner']['key']))
        assert response.status_code == 409, response.text
    db_cursor.execute("SELECT recipient_name,body FROM notices WHERE kind='held_ship_attempt'")
    notice, = db_cursor.fetchall()
    assert notice['recipient_name'] == 'Michael' and made['lot_code'] in notice['body']
    assert lot_holds.open_holds(db_cursor, [made['lot_id']])


def test_new_hold_after_ship_draft_alerts_at_record(client, db_cursor, held_world, actors, monkeypatch):
    import person_notices
    from tests.test_ship_tickets import seed_shipping, prepared
    data = seed_shipping(db_cursor)
    key = actors['owner']['key']
    draft = prepared(client, data, key, action='ship_standalone')
    db_cursor.execute("SELECT transaction_id FROM transaction_lines WHERE lot_id=%s LIMIT 1", (data['lot_id'],))
    lot_holds._insert(db_cursor, data['lot_id'], db_cursor.fetchone()['transaction_id'], actors['owner']['id'], {})
    sent = []
    monkeypatch.setattr(person_notices, 'notify', lambda *a, **kw: sent.append(kw))
    assert commit(client, draft, key).status_code == 409
    assert [n['kind'] for n in sent] == ['held_ship_attempt']
