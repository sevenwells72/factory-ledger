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
