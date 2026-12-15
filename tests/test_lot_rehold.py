"""Put a released batch back on hold (migration 112, lot_holds.rehold) against the LOCAL test database only.

Owner request (Michael, 2026-12-15): after a held batch has been released, the owner can put
it back on hold with a required note. Owner-only, enforced on the server.
Cautious readings built here (listed in the pull request for his confirmation): the re-hold
covers the batch and every lot made or packed from it; what already shipped is not changed,
only listed; Michael by name tap alone is not enough (owner key, key session or PIN).
"""
from pathlib import Path

import psycopg2
import psycopg2.extras
import pytest
from fastapi import HTTPException

import lot_holds
import permissions
from tests.test_actor_attribution import client, actors  # noqa: F401  (fixtures)
from tests.test_kosher_oats_guard import world, pack_body, prepare, _empty  # noqa: F401
from tests.test_lot_holds import MIGRATION as M105, _make_held, _exception_id, _release
from tests.test_trusted_browsers import migrated, people  # noqa: F401  (the four name buttons)
from tests.test_write_tickets import headers, commit

pytestmark = pytest.mark.db
ROOT = Path(__file__).parents[1]
MIGRATION = ROOT / 'migrations/112_lot_rehold.sql'
DOWN = ROOT / 'migrations/down/112_lot_rehold_down.sql'
NOTE = 'Customer asked us to recheck the oats'


@pytest.fixture
def rehold_world(db_cursor, world):
    db_cursor.execute(M105.read_text())
    db_cursor.execute(MIGRATION.read_text())
    return world


def _pack_held(client, world, actors):
    prepared = prepare(client, '/pack/prepare', pack_body(world, 'sunshine', 'setton', cases=1), actors['floor']['key'])
    assert prepared['can_commit'], prepared['blockers']
    confirmations = [{'lot_id': i['lot_id'], 'method': 'full_code', 'value': i['lot_code']}
                     for i in prepared['draft']['input_plan']]
    packed = commit(client, prepared, actors['floor']['key'], lot_confirmations=confirmations,
                    acknowledged_warnings=[w['code'] for w in prepared['warnings'] if w.get('requires_ack') is not False])
    assert packed.status_code == 200, packed.text
    return packed.json()


def _ship(cur, product_id, lot_id, lb, customer='REHOLD TEST CUSTOMER'):
    cur.execute("INSERT INTO transactions(type,customer_name,order_reference,notes) "
                "VALUES ('ship',%s,'PO-REHOLD','rehold fixture') RETURNING id", (customer,))
    tx = cur.fetchone()['id']
    cur.execute('INSERT INTO transaction_lines(transaction_id,product_id,lot_id,quantity_lb) VALUES (%s,%s,%s,%s)',
                (tx, product_id, lot_id, -lb))
    return tx


def _released_batch(client, db_cursor, world, actors, ship_lb=10):
    """A wrong-oats batch, packed into a finished lot, released by Michael, then partly shipped."""
    _, made = _make_held(client, world, actors)
    _empty(db_cursor, world['sun_lot']['id'], world['sunshine']['id'])     # only the held batch is left to pack
    packed = _pack_held(client, world, actors)
    _release(client, db_cursor, made, actors)
    assert lot_holds.open_holds(db_cursor, [made['lot_id'], packed['output_lot_id']]) == {}
    if ship_lb:
        _ship(db_cursor, world['setton']['id'], packed['output_lot_id'], ship_lb)
    return made, packed, _exception_id(db_cursor, made['transaction_id'])


def _hold_again(client, exception_id, key, note=NOTE):
    return client.post(f'/exceptions/{exception_id}/hold-again', json={'note': note}, headers=headers(key))


def _ledger(cur):
    cur.execute('SELECT * FROM transactions ORDER BY id')
    transactions = [dict(r) for r in cur.fetchall()]
    cur.execute('SELECT * FROM transaction_lines ORDER BY id')
    return transactions, [dict(r) for r in cur.fetchall()]


def _released_rows(cur):
    cur.execute('SELECT * FROM lot_holds WHERE released_at IS NOT NULL ORDER BY id')
    return [dict(r) for r in cur.fetchall()]


def _posted(cur, kind, product_id, source_lots, output_lot, lb=1, status='posted'):
    """A make or pack straight in the ledger (test fixture): source_lots in, output_lot out."""
    cur.execute("INSERT INTO transactions(type,notes,status) VALUES (%s,'rehold depth fixture',%s) RETURNING id", (kind, status))
    tx = cur.fetchone()['id']
    for source in ([source_lots] if isinstance(source_lots, int) else source_lots):
        cur.execute('INSERT INTO transaction_lines(transaction_id,product_id,lot_id,quantity_lb) VALUES (%s,%s,%s,%s)',
                    (tx, product_id, source, -lb))
    cur.execute('INSERT INTO transaction_lines(transaction_id,product_id,lot_id,quantity_lb) VALUES (%s,%s,%s,%s)',
                (tx, product_id, output_lot, lb))
    return tx


def code(response):
    return (response.json().get('detail') or {}).get('error_code')


# ── What the owner sees first ────────────────────────────────────────────────

def test_preview_lists_the_batch_what_was_packed_from_it_and_what_shipped(client, db_cursor, rehold_world, actors):
    made, packed, exception_id = _released_batch(client, db_cursor, rehold_world, actors)
    db_cursor.execute('SELECT count(*) AS n FROM lot_holds')
    before = db_cursor.fetchone()['n']
    response = client.get(f'/exceptions/{exception_id}/hold-again', headers=headers(actors['owner']['key']))
    assert response.status_code == 200, response.text
    plan = response.json()
    assert plan['batch_lot_id'] == made['lot_id']
    lots = {l['lot_id']: l for l in plan['lots']}
    assert set(lots) == {made['lot_id'], packed['output_lot_id']}
    assert lots[made['lot_id']]['batch'] is True and lots[packed['output_lot_id']]['batch'] is False
    assert lots[packed['output_lot_id']]['shipped_lb'] == 10
    assert [(s['lot_id'], s['quantity_lb'], s['customer_name']) for s in plan['shipments']] == \
        [(packed['output_lot_id'], 10, 'REHOLD TEST CUSTOMER')]
    assert plan['shipped_lb'] == 10
    assert 'already shipped is not changed' in plan['message'] and plan['message_es']
    db_cursor.execute('SELECT count(*) AS n FROM lot_holds')
    assert db_cursor.fetchone()['n'] == before, 'the preview changes nothing'


# ── Putting it back on hold ─────────────────────────────────────────────────

def test_owner_puts_the_batch_and_its_packed_lot_back_on_hold(client, db_cursor, rehold_world, actors):
    made, packed, exception_id = _released_batch(client, db_cursor, rehold_world, actors)
    ledger_before, released_before = _ledger(db_cursor), _released_rows(db_cursor)
    response = _hold_again(client, exception_id, actors['owner']['key'])
    assert response.status_code == 200, response.text
    body = response.json()
    held = lot_holds.open_holds(db_cursor, [made['lot_id'], packed['output_lot_id']])
    assert set(held) == {made['lot_id'], packed['output_lot_id']}
    db_cursor.execute('SELECT lot_id,reason_code,root_hold_id,held_by_actor_id,detail FROM lot_holds '
                      'WHERE id=%s OR root_hold_id=%s ORDER BY id', (body['hold_id'], body['hold_id']))
    rows = db_cursor.fetchall()
    assert [r['lot_id'] for r in rows] == [made['lot_id'], packed['output_lot_id']]
    assert all(r['reason_code'] == 'OWNER_REHOLD' and r['held_by_actor_id'] == actors['owner']['id'] for r in rows)
    assert rows[0]['root_hold_id'] is None and rows[1]['root_hold_id'] == body['hold_id']
    assert rows[0]['detail']['note'] == NOTE
    # The released hold stays exactly as it was: released, with Michael's release note.
    db_cursor.execute("SELECT count(*) AS n FROM lot_holds WHERE reason_code='KOSHER_OATS_NOT_YASHAN' "
                      "AND released_at IS NULL")
    assert db_cursor.fetchone()['n'] == 0
    # A review item for Michael, naming what already shipped.
    db_cursor.execute('SELECT kind,status,lot_id,detail FROM exceptions WHERE id=%s', (body['rehold_exception_id'],))
    item = db_cursor.fetchone()
    assert (item['kind'], item['status'], item['lot_id']) == ('LOT_REHOLD', 'open', made['lot_id'])
    assert item['detail']['hold_id'] == body['hold_id'] and item['detail']['note'] == NOTE
    assert item['detail']['shipped_lb'] == 10 and item['detail']['shipments'][0]['customer_name'] == 'REHOLD TEST CUSTOMER'
    # Nothing in the ledger moved: shipped stock is not reversed, packed stock is not touched.
    assert _ledger(db_cursor) == ledger_before
    assert _released_rows(db_cursor) == released_before, 'the released hold is untouched'
    # The packed lot can no longer ship; the refusal names the re-hold, not wrong oats.
    with pytest.raises(HTTPException) as refused:
        lot_holds.refuse(db_cursor, [packed['output_lot_id']])
    assert 'back on hold' in refused.value.detail['message'].lower()
    db_cursor.execute('SAVEPOINT ship_try')
    with pytest.raises(psycopg2.Error):
        _ship(db_cursor, rehold_world['setton']['id'], packed['output_lot_id'], 1)
    db_cursor.execute('ROLLBACK TO SAVEPOINT ship_try')


def test_staff_and_shared_keys_are_refused(client, db_cursor, rehold_world, actors):
    _, _, exception_id = _released_batch(client, db_cursor, rehold_world, actors)
    for label in ('floor', 'office'):
        assert _hold_again(client, exception_id, actors[label]['key']).status_code == 403
        assert client.get(f'/exceptions/{exception_id}/hold-again',
                          headers=headers(actors[label]['key'])).status_code == 403
    import main
    assert _hold_again(client, exception_id, main.API_KEY).status_code == 403   # the shared master key
    assert 'rehold_lot' not in permissions.SELECTED_OWNER_ACTIONS
    assert permissions.ROUTE_ACTIONS[('POST', '/exceptions/{exception_id}/hold-again')] == 'rehold_lot'
    db_cursor.execute("SELECT count(*) AS n FROM lot_holds WHERE reason_code='OWNER_REHOLD'")
    assert db_cursor.fetchone()['n'] == 0


def test_michael_by_name_button_previews_re_holds_and_releases(client, db_cursor, rehold_world, actors, people):
    """Michael, 2026-12-15: tapping his name is enough here too, as for his other owner-only buttons."""
    made, packed, exception_id = _released_batch(client, db_cursor, rehold_world, actors)
    both, michael = {made['lot_id'], packed['output_lot_id']}, {'X-FL-Person': 'Michael'}
    me = client.get('/auth/whoami', headers=michael).json()
    assert me['actor']['id'] == actors['owner']['id'] and me['permissions']['rehold_lot'] is True
    assert client.get(f'/exceptions/{exception_id}/hold-again', headers=michael).status_code == 200
    held = client.post(f'/exceptions/{exception_id}/hold-again', json={'note': NOTE}, headers=michael)
    assert held.status_code == 200, held.text
    assert set(lot_holds.open_holds(db_cursor, list(both))) == both
    db_cursor.execute("SELECT DISTINCT held_by_actor_id FROM lot_holds WHERE reason_code='OWNER_REHOLD'")
    assert [r['held_by_actor_id'] for r in db_cursor.fetchall()] == [actors['owner']['id']]
    item = held.json()['rehold_exception_id']
    listed = client.get('/exceptions?kind=LOT_REHOLD', headers=michael).json()
    assert next(e for e in listed['exceptions'] if e['id'] == item)['allowed_actions'] == ['released']
    released = client.post(f'/exceptions/{item}/resolve', headers=michael,
                           json={'resolution_kind': 'released', 'note': 'Oats rechecked, fine'})
    assert released.status_code == 200, released.text
    assert lot_holds.open_holds(db_cursor, list(both)) == {}


@pytest.mark.parametrize('person', ['Luz', 'Miriam', 'Arturo'])
def test_the_other_name_buttons_cannot_preview_re_hold_or_release(client, db_cursor, rehold_world, actors, people, person):
    made, packed, exception_id = _released_batch(client, db_cursor, rehold_world, actors)
    staff, path = {'X-FL-Person': person}, f'/exceptions/{exception_id}/hold-again'
    assert client.get('/auth/whoami', headers=staff).json()['permissions']['rehold_lot'] is False
    for response in (client.get(path, headers=staff), client.post(path, json={'note': NOTE}, headers=staff)):
        assert response.status_code == 403 and code(response) == 'ROLE_NOT_ALLOWED', response.text
    assert lot_holds.open_holds(db_cursor, [made['lot_id'], packed['output_lot_id']]) == {}
    item = _hold_again(client, exception_id, actors['owner']['key']).json()['rehold_exception_id']
    assert client.get(f'/exceptions/{item}', headers=staff).json()['allowed_actions'] == []
    release = {'resolution_kind': 'released', 'note': 'Oats rechecked, fine'}
    import main
    for who in (staff, headers(actors['office']['key']), headers(actors['floor']['key']), headers(main.API_KEY)):
        for path in (f'/exceptions/{item}/resolve', f'/exceptions/{item}/resolve/prepare'):
            response = client.post(path, json=release, headers=who)
            assert response.status_code == 403, (path, response.text)
    assert set(lot_holds.open_holds(db_cursor, [made['lot_id'], packed['output_lot_id']])) == \
        {made['lot_id'], packed['output_lot_id']}


def test_an_owner_made_inactive_cannot_preview_or_rehold(client, db_cursor, rehold_world, actors):
    _, _, exception_id = _released_batch(client, db_cursor, rehold_world, actors)
    path = f'/exceptions/{exception_id}/hold-again'
    assert client.get(path, headers=headers(actors['owner']['key'])).status_code == 200
    db_cursor.execute('UPDATE actors SET active=false WHERE id=%s', (actors['owner']['id'],))   # cached key, now inactive
    assert client.get(path, headers=headers(actors['owner']['key'])).status_code == 403
    assert _hold_again(client, exception_id, actors['owner']['key']).status_code == 403


def test_every_lot_down_the_chain_is_held_and_nothing_unrelated(client, db_cursor, rehold_world, actors):
    made, packed, exception_id = _released_batch(client, db_cursor, rehold_world, actors, ship_lb=0)
    setton = rehold_world['setton']['id']
    db_cursor.execute("INSERT INTO lots(product_id,lot_code) VALUES (%s,'REHOLD-DEPTH-2'),(%s,'REHOLD-UNRELATED'),"
                      "(%s,'REHOLD-VOIDED-OUT'),(%s,'REHOLD-MIXED-OUT') RETURNING id", (setton,) * 4)
    deeper, unrelated, voided_out, mixed_out = [r['id'] for r in db_cursor.fetchall()]
    _posted(db_cursor, 'pack', setton, packed['output_lot_id'], deeper)                       # two steps from the batch
    _posted(db_cursor, 'pack', setton, packed['output_lot_id'], voided_out, status='voided')  # a voided pack
    _posted(db_cursor, 'pack', setton, [deeper, unrelated], mixed_out)                        # batch stock mixed with other stock
    chain = {made['lot_id'], packed['output_lot_id'], deeper, mixed_out}
    plan = client.get(f'/exceptions/{exception_id}/hold-again', headers=headers(actors['owner']['key'])).json()
    assert {l['lot_id'] for l in plan['lots']} == chain
    assert _hold_again(client, exception_id, actors['owner']['key']).status_code == 200
    # Held: the whole chain, at any depth, including the mixed lot. Not held: the voided pack's
    # lot, and the other stock that went into the mixed lot.
    assert set(lot_holds.open_holds(db_cursor, list(chain) + [unrelated, voided_out])) == chain


def test_one_review_item_per_re_hold(client, db_cursor, rehold_world, actors):
    _, _, exception_id = _released_batch(client, db_cursor, rehold_world, actors, ship_lb=0)
    body = _hold_again(client, exception_id, actors['owner']['key']).json()
    db_cursor.execute('SAVEPOINT dup_try')
    with pytest.raises(psycopg2.errors.UniqueViolation):
        db_cursor.execute("INSERT INTO exceptions(kind,status,severity,detail) VALUES ('LOT_REHOLD','open','warn',%s)",
                          (psycopg2.extras.Json({'hold_id': body['hold_id']}),))
    db_cursor.execute('ROLLBACK TO SAVEPOINT dup_try')


def test_note_is_required(client, db_cursor, rehold_world, actors):
    _, _, exception_id = _released_batch(client, db_cursor, rehold_world, actors)
    for note in ('', '   ', 'abc'):
        response = _hold_again(client, exception_id, actors['owner']['key'], note=note)
        assert response.status_code == 422, response.text
        assert code(response) == 'REHOLD_NOTE_REQUIRED'
    assert client.post(f'/exceptions/{exception_id}/hold-again', json={},
                       headers=headers(actors['owner']['key'])).status_code == 422


def test_only_a_released_hold_can_be_put_back(client, db_cursor, rehold_world, actors):
    _, made = _make_held(client, rehold_world, actors)
    exception_id = _exception_id(db_cursor, made['transaction_id'])
    response = _hold_again(client, exception_id, actors['owner']['key'])
    assert response.status_code == 409 and code(response) == 'HOLD_NOT_RELEASED'
    db_cursor.execute("INSERT INTO exceptions(kind,status,severity,detail) VALUES ('UNIDENTIFIED_LOT','open','warn','{}') "
                      "RETURNING id")
    other = db_cursor.fetchone()['id']
    response = _hold_again(client, other, actors['owner']['key'])
    assert response.status_code == 404 and code(response) == 'HOLD_ITEM_NOT_FOUND'


def test_twice_is_refused_until_released_and_then_it_starts_from_the_newer_item(client, db_cursor, rehold_world, actors):
    made, packed, exception_id = _released_batch(client, db_cursor, rehold_world, actors)
    first = _hold_again(client, exception_id, actors['owner']['key'])
    assert first.status_code == 200, first.text
    again = _hold_again(client, exception_id, actors['owner']['key'])
    assert again.status_code == 409 and code(again) == 'REHOLD_NEWER_ITEM'
    rehold_item = first.json()['rehold_exception_id']
    assert code(_hold_again(client, rehold_item, actors['owner']['key'])) == 'HOLD_NOT_RELEASED'
    # Michael releases the re-hold the same way as the first hold: Resolve → Released, with a note.
    listed = client.get('/exceptions?kind=LOT_REHOLD', headers=headers(actors['owner']['key'])).json()
    assert next(e for e in listed['exceptions'] if e['id'] == rehold_item)['allowed_actions'] == ['released']
    staff = client.post(f'/exceptions/{rehold_item}/resolve', json={'resolution_kind': 'released', 'note': 'Oats rechecked'},
                        headers=headers(actors['floor']['key']))
    assert staff.status_code in (403, 409), staff.text
    released = client.post(f'/exceptions/{rehold_item}/resolve', json={'resolution_kind': 'released',
                                                                         'note': 'Oats rechecked, fine'},
                           headers=headers(actors['owner']['key']))
    assert released.status_code == 200, released.text
    assert lot_holds.open_holds(db_cursor, [made['lot_id'], packed['output_lot_id']]) == {}
    # The original item now points to the newer one; the newer one can be held again.
    assert code(_hold_again(client, exception_id, actors['owner']['key'])) == 'REHOLD_NEWER_ITEM'
    second = _hold_again(client, rehold_item, actors['owner']['key'], note='Second recheck requested')
    assert second.status_code == 200, second.text
    assert set(lot_holds.open_holds(db_cursor, [made['lot_id'], packed['output_lot_id']])) == \
        {made['lot_id'], packed['output_lot_id']}


def test_packing_a_re_held_lot_carries_the_re_hold(client, db_cursor, rehold_world, actors):
    made, _, exception_id = _released_batch(client, db_cursor, rehold_world, actors, ship_lb=0)
    held = _hold_again(client, exception_id, actors['owner']['key']).json()
    packed = _pack_held(client, rehold_world, actors)
    db_cursor.execute('SELECT reason_code,root_hold_id FROM lot_holds WHERE lot_id=%s AND released_at IS NULL',
                      (packed['output_lot_id'],))
    assert dict(db_cursor.fetchone()) == {'reason_code': 'OWNER_REHOLD', 'root_hold_id': held['hold_id']}
    assert made['lot_id'] in lot_holds.open_holds(db_cursor, [made['lot_id']])
    # Codex 293-b note 6: the receipt and trace of the later packed lot show Michael's note.
    later = [h for h in lot_holds.history(db_cursor, [packed['output_lot_id']]) if h['reason_code'] == 'OWNER_REHOLD']
    assert [h['hold_note'] for h in later] == [NOTE]


# ── Migration ──────────────────────────────────────────────────────────────

def test_without_112_there_is_no_re_hold(client, db_cursor, world, actors):
    db_cursor.execute(M105.read_text())
    made, _, exception_id = _released_batch(client, db_cursor, world, actors, ship_lb=0)
    response = _hold_again(client, exception_id, actors['owner']['key'])
    assert response.status_code == 409 and code(response) == 'REHOLD_NOT_AVAILABLE'


def test_migration_reruns_and_down_refuses_once_used(client, db_cursor, rehold_world, actors):
    db_cursor.execute(MIGRATION.read_text())                                         # rerun is harmless
    assert lot_holds.rehold_active(db_cursor)
    _, _, exception_id = _released_batch(client, db_cursor, rehold_world, actors, ship_lb=0)
    assert _hold_again(client, exception_id, actors['owner']['key']).status_code == 200
    db_cursor.execute('SAVEPOINT down_try')
    with pytest.raises(psycopg2.Error):
        db_cursor.execute(DOWN.read_text())
    db_cursor.execute('ROLLBACK TO SAVEPOINT down_try')


def test_down_reverts_cleanly_when_unused(db_cursor, rehold_world):
    db_cursor.execute(DOWN.read_text())
    assert not lot_holds.rehold_active(db_cursor)
    db_cursor.execute("SELECT to_regclass('public.exceptions_one_lot_rehold_idx') AS i")
    assert db_cursor.fetchone()['i'] is None
    # The exceptions kind list keeps LOT_REHOLD after the down (harmless; the 084/101/105 precedent).
    db_cursor.execute('SAVEPOINT reason_try')
    with pytest.raises(psycopg2.Error):
        db_cursor.execute("INSERT INTO transactions(type,notes) VALUES ('make','down fixture') RETURNING id")
        db_cursor.execute("INSERT INTO lot_holds(lot_id,reason_code,transaction_id) VALUES (%s,'OWNER_REHOLD',%s)",
                          (rehold_world['sun_lot']['id'], db_cursor.fetchone()['id']))
    db_cursor.execute('ROLLBACK TO SAVEPOINT reason_try')
    db_cursor.execute(MIGRATION.read_text())
    assert lot_holds.rehold_active(db_cursor)
