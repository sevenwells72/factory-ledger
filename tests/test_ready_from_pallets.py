"""Ready comes from the pallets (migration 130, ready_from_pallets.py; B11), LOCAL test database only."""
from pathlib import Path
import re
from uuid import uuid4

import pytest

import main
import order_notices
import ready_from_pallets
from tests.test_actor_attribution import client, actors  # noqa: F401  (fixtures)
from tests.test_order_notices import save
from tests.test_pallet_entry import add, code, confirm, key, look, make_order, on, remove  # noqa: F401
from tests.test_person_notices import notices_on, rows  # noqa: F401
from tests.test_ready_check import named, ship
from tests.test_ship_tickets import shipping, storage  # noqa: F401
from tests.test_trusted_browsers import migrated, people  # noqa: F401
from tests.test_write_tickets import commit, headers  # noqa: F401

pytestmark = pytest.mark.db
ROOT = Path(__file__).resolve().parents[1]
UP = ROOT / 'migrations/130_ready_from_pallets.sql'
DOWN = ROOT / 'migrations/down/130_ready_from_pallets_down.sql'


@pytest.fixture
def both(db_cursor, on):
    db_cursor.execute(UP.read_text())


@pytest.fixture
def order(client, db_cursor, shipping, key):
    made = make_order(client, db_cursor, shipping, key)                       # 4 cases of 25 lb and a pallet charge
    db_cursor.execute('SELECT order_number FROM sales_orders WHERE id=%s', (made['id'],))
    return {**made, 'number': db_cursor.fetchone()['order_number']}


def flag(cur, order):
    cur.execute('SELECT * FROM sales_order_flags WHERE so_number=%s', (order['number'],))
    return cur.fetchone() or {'ready': False, 'ready_source': None, 'ready_at': None, 'ready_by': None, 'note': None}


def state(cur, order):
    f = flag(cur, order)
    return f['ready'], f.get('ready_source')


def tick(client, order, key, ready=True, **extra):
    return client.post(f"/sales-orders/{order['number']}/ready", headers={'X-API-Key': key}, json={'ready': ready, **extra})


def old_tick(cur, order):
    """A Ready tick made by hand before the rule."""
    cur.execute('''INSERT INTO sales_order_flags (so_number, ready, ready_at, ready_by) VALUES (%s, true, NOW() - interval '1 day', 'Arturo')
                   ON CONFLICT (so_number) DO UPDATE SET ready=true, ready_at=EXCLUDED.ready_at, ready_by='Arturo', ready_source=NULL''',
                (order['number'],))


def set_cases(client, order, key, cases):
    return save(client, f"/sales/orders/{order['id']}/lines/{order['line']['id']}/update/prepare", {'quantity_lb': cases * 25}, key)


def test_off_without_130_the_tick_works_as_before(client, db_cursor, on, order, key):
    assert ready_from_pallets.active(db_cursor) is False
    assert add(client, order, 4).json()['status'] == 'matches'
    seen = look(client, order)
    assert (seen['ready_from_pallets'], seen['ready_source']) == (False, None)
    db_cursor.execute('SELECT count(*) n FROM sales_order_flags WHERE so_number=%s', (order['number'],))
    assert db_cursor.fetchone()['n'] == 0                                     # matching pallets set nothing
    done = tick(client, order, key)
    assert done.status_code == 200 and done.json()['ready'] is True and 'ready_source' not in done.json()
    assert tick(client, order, key, ready=False).json()['ready'] is False
    listed = client.get('/sales/orders?state=open&limit=200', headers={'X-API-Key': key}).json()
    assert listed['ready_from_pallets'] is False
    assert next(o for o in listed['orders'] if o['order_id'] == order['id'])['ready_source'] is None
    detail = client.get(f"/sales/orders/{order['id']}", headers={'X-API-Key': key}).json()
    assert (detail['ready_from_pallets'], detail['ready_source']) == (False, None)


def test_off_with_130_alone(client, db_cursor, people, order, key):
    db_cursor.execute(UP.read_text())                                         # without 125 the rule stays off
    assert ready_from_pallets.active(db_cursor) is False
    assert tick(client, order, key).json()['ready'] is True


def test_matching_pallets_make_the_order_ready_and_luz_is_told_once(client, db_cursor, both, notices_on, order):
    assert add(client, order, 3).json()['ready_source'] is None
    assert state(db_cursor, order) == (False, None) and rows(db_cursor, kind='order_ready') == []
    saved = add(client, order, 1, pallet_number=2).json()
    assert (saved['status'], saved['ready_from_pallets'], saved['ready_source']) == ('matches', True, 'pallets')
    f = flag(db_cursor, order)
    assert (f['ready'], f['ready_source'], f['ready_by']) == (True, 'pallets', 'Arturo') and f['ready_at'] is not None
    [note] = rows(db_cursor, kind='order_ready')
    assert note['recipient_name'] == 'Luz' and note['subject'].startswith('Ready: ') and note['subject_es'].startswith('Listo: ')
    assert f"The pallets of order {order['number']}" in note['body'] and 'match the order. Ready. Date wanted' in note['body']
    assert 'Las tarimas del pedido' in note['body_es'] and 'coinciden con el pedido' in note['body_es']
    assert f"- Granola {shipping_suffix(note['body'])}: 100 lb (4 cases)" in note['body']
    # Looking again, or the same Save sent again, tells nobody a second time.
    look(client, order)
    assert len(rows(db_cursor, kind='order_ready')) == 1
    listed = client.get('/sales/orders?state=open&limit=200', headers=named('Luz')).json()
    mine = next(o for o in listed['orders'] if o['order_id'] == order['id'])
    assert listed['ready_from_pallets'] is True and (mine['ready'], mine['ready_source']) == (True, 'pallets')
    detail = client.get(f"/sales/orders/{order['id']}", headers=named('Luz')).json()
    assert (detail['ready_from_pallets'], detail['ready_source']) == (True, 'pallets')


def shipping_suffix(body):
    return body.split('- Granola ', 1)[1].split(':', 1)[0]


def test_removing_a_line_takes_ready_off_and_entering_it_again_is_a_new_ready(client, db_cursor, both, notices_on, order):
    line = add(client, order, 4).json()['pallets'][0]['lines'][0]['id']
    first = flag(db_cursor, order)['ready_at']
    gone = remove(client, order, line).json()
    assert (gone['status'], gone['ready_source']) == ('none', None)
    f = flag(db_cursor, order)
    assert (f['ready'], f['ready_source'], f['ready_at']) == (False, None, None)
    assert len(rows(db_cursor, kind='order_ready')) == 1
    # Over the order is not Ready either.
    assert add(client, order, 5).json()['status'] == 'over' and state(db_cursor, order) == (False, None)
    assert first is not None


def test_short_and_confirmed_is_ready_going_out_short(client, db_cursor, both, notices_on, order):
    add(client, order, 3)
    assert state(db_cursor, order) == (False, None)                           # short and not confirmed
    done = confirm(client, order, note='Customer agreed to 3 cases')
    assert done.status_code == 201 and done.json()['ready_source'] == 'pallets_short'
    assert state(db_cursor, order) == (True, 'pallets_short')
    [note] = rows(db_cursor, kind='order_ready')
    assert note['subject'].startswith('Ready short: ') and note['subject_es'].startswith('Listo, incompleto: ')
    assert f"Order" in note['body'] and ' is Ready short. Confirmed by Arturo on ' in note['body'] and ' está listo, incompleto. Confirmado por Arturo el ' in note['body_es'] and 'Note: Customer agreed to 3 cases' in note['body']
    assert 'Missing on the pallets:\n- Granola ' in note['body'] and ': 1 case\n' in note['body']
    assert 'Falta en las tarimas:\n- Granola ' in note['body_es'] and ': 1 caja\n' in note['body_es']
    # The missing case arrives: still Ready, now because the pallets match; Luz is not told a second time.
    moment = flag(db_cursor, order)['ready_at']
    assert add(client, order, 1, pallet_number=2).json()['ready_source'] == 'pallets'
    assert flag(db_cursor, order)['ready_at'] == moment and len(rows(db_cursor, kind='order_ready')) == 1
    # One more line makes the comparison a new one: the old confirmation no longer counts.
    # That line is removed: the pallets show the confirmed lines again, but they changed since the confirmation
    # (owner, 2026-12-20, issue 490), so it does not come back: not Ready until Arturo confirms again.
    remove(client, order, look(client, order)['pallets'][1]['lines'][0]['id'])
    assert state(db_cursor, order) == (False, None) and look(client, order)['short_confirmed'] is None
    # Other pallet lines, short again: the old confirmation does not cover them.
    remove(client, order, look(client, order)['pallets'][0]['lines'][0]['id'])
    add(client, order, 3, pallet_number=4)
    assert look(client, order)['status'] == 'short' and state(db_cursor, order) == (False, None)


def test_a_notice_that_failed_once_is_made_by_the_next_save_and_only_once(client, db_cursor, both, notices_on, order, shipping, key, monkeypatch):
    working = order_notices._ready_words

    def broken(*a, **k):
        raise RuntimeError('TEST fault')
    monkeypatch.setattr(order_notices, '_ready_words', broken)
    assert add(client, order, 4).json()['ready_source'] == 'pallets'          # Ready is saved, its notice could not be prepared
    moment = flag(db_cursor, order)['ready_at']
    assert rows(db_cursor, kind='order_ready') == []
    monkeypatch.setattr(order_notices, '_ready_words', working)
    # The next save of the same order, with the same Ready moment, makes the notice.
    r = client.patch(f"/sales/orders/{order['id']}", headers={'X-API-Key': key}, json={'requested_ship_date': '2027-01-15'})
    assert r.status_code == 200, r.text
    [note] = rows(db_cursor, kind='order_ready')
    assert note['recipient_name'] == 'Luz' and note['source_key'] == f"order_ready:{order['id']}:{moment.isoformat()}"
    assert 'match the order. Ready. Date wanted' in note['body'] and flag(db_cursor, order)['ready_at'] == moment
    # Later saves, a pallet page save, a part shipment and the rule run again: still that one notice.
    r = client.patch(f"/sales/orders/{order['id']}", headers={'X-API-Key': key}, json={'requested_ship_date': '2027-01-16'})
    assert r.status_code == 200, r.text
    ship(client, order, shipping, key, 25)
    assert order_notices.sync_ready(main, db_cursor, order['id'], 'Luz') is None
    assert state(db_cursor, order) == (True, 'pallets') and len(rows(db_cursor, kind='order_ready')) == 1


def test_a_failed_notice_is_also_made_by_the_next_shipment_entry(client, db_cursor, both, notices_on, order, shipping, key, monkeypatch):
    working = order_notices._ready_words
    monkeypatch.setattr(order_notices, '_ready_words', lambda *a, **k: (_ for _ in ()).throw(RuntimeError('TEST fault')))
    add(client, order, 4)
    assert rows(db_cursor, kind='order_ready') == []
    monkeypatch.setattr(order_notices, '_ready_words', working)
    ship(client, order, shipping, key, 25)                                    # three cases left on the pallets, three to ship
    assert state(db_cursor, order) == (True, 'pallets') and len(rows(db_cursor, kind='order_ready')) == 1


def test_the_order_answer_carries_the_whole_ready_block_together(client, db_cursor, both, order, key):
    old_tick(db_cursor, order)
    db_cursor.execute("UPDATE sales_order_flags SET ready_by='Luz', note='Dock 2' WHERE so_number=%s", (order['number'],))
    path = f"/sales/orders/{order['id']}"
    was = client.get(path, headers={'X-API-Key': key}).json()
    assert (was['ready'], was['ready_by'], was['ready_note'], was['ready_source'], was['ready_from_pallets']) == (True, 'Luz', 'Dock 2', None, True)
    assert was['ready_at'] is not None
    # The old tick comes off; Arturo confirms going out short: name, time and source change together.
    assert tick(client, order, key, ready=False, note='Dock 2').status_code == 200
    add(client, order, 3)
    confirm(client, order)
    now = client.get(path, headers={'X-API-Key': key}).json()
    f = flag(db_cursor, order)
    assert (now['ready'], now['ready_by'], now['ready_note'], now['ready_source']) == (True, 'Arturo', 'Dock 2', 'pallets_short')
    assert now['ready_at'] == f['ready_at'].isoformat() and now['ready_at'] != was['ready_at']


def test_going_out_short_always_names_the_person_who_confirmed_it(client, db_cursor, both, notices_on, order, key):
    add(client, order, 3)
    assert confirm(client, order, note='Customer agreed').status_code == 201  # Arturo confirms 3 of 4 cases
    db_cursor.execute('SELECT confirmed_at FROM order_pallet_confirmations WHERE sales_order_id=%s', (order['id'],))
    at = db_cursor.fetchone()['confirmed_at'].astimezone(main.PLANT_TIMEZONE)
    said = f"Confirmed by Arturo on {at:%Y-%m-%d %H:%M}."
    [first] = rows(db_cursor, kind='order_ready')
    assert said in first['body'] and f"Confirmado por Arturo el {at:%Y-%m-%d %H:%M}." in first['body_es']
    assert flag(db_cursor, order)['ready_by'] == 'Arturo'
    # The owner (not Arturo) changes the order to 5 cases and back to 4: Arturo's confirmation covers the pallets again.
    set_cases(client, order, key, 5)
    assert state(db_cursor, order) == (False, None)
    set_cases(client, order, key, 4)
    assert state(db_cursor, order) == (True, 'pallets_short')
    again = rows(db_cursor, kind='order_ready')
    assert len(again) == 2 and said in again[-1]['body'] and 'Note: Customer agreed' in again[-1]['body']
    assert 'Confirmed by' not in again[-1]['body'].replace(said, '') and 'Confirmado por Arturo' in again[-1]['body_es']
    # What the orders list and the order page name as the confirmer is Arturo too, not the person who saved.
    assert flag(db_cursor, order)['ready_by'] == 'Arturo'
    listed = client.get('/sales/orders?state=open&limit=200', headers={'X-API-Key': key}).json()
    mine = next(o for o in listed['orders'] if o['order_id'] == order['id'])
    assert (mine['ready_source'], mine['ready_by']) == ('pallets_short', 'Arturo')
    assert look(client, order)['short_confirmed']['by'] == 'Arturo'


def test_an_order_edit_that_breaks_the_match_takes_ready_off_and_arturo_is_told(client, db_cursor, both, notices_on, order, key):
    add(client, order, 4)
    assert state(db_cursor, order) == (True, 'pallets')
    set_cases(client, order, key, 5)
    assert state(db_cursor, order) == (False, None)
    [changed] = rows(db_cursor, kind='ready_order_changed')
    assert changed['recipient_name'] == 'Arturo' and 'which was Ready. The pallets no longer match the order' in changed['body']
    assert 'Las tarimas ya no coinciden con el pedido' in changed['body_es'] and '100 lb (4 cases) → 125 lb (5 cases)' in changed['body']
    # Edited back: the pallets match again, a new Ready, and Luz is told again.
    set_cases(client, order, key, 4)
    assert state(db_cursor, order) == (True, 'pallets') and len(rows(db_cursor, kind='order_ready')) == 2
    # A change that leaves the match alone keeps Ready; Arturo hears the old sentence.
    r = client.patch(f"/sales/orders/{order['id']}", headers={'X-API-Key': key}, json={'requested_ship_date': '2027-01-15'})
    assert r.status_code == 200, r.text
    assert state(db_cursor, order) == (True, 'pallets') and len(rows(db_cursor, kind='order_ready')) == 2
    assert 'which is marked Ready. Check the pallets' in rows(db_cursor, kind='ready_order_changed')[-1]['body']


def test_an_old_hand_tick_is_never_changed_by_the_pallets(client, db_cursor, both, notices_on, order, key):
    old_tick(db_cursor, order)
    before = flag(db_cursor, order)
    line = add(client, order, 2).json()['pallets'][0]['lines'][0]['id']       # short
    assert add(client, order, 2, pallet_number=2).json()['ready_source'] is None   # matches
    remove(client, order, line)                                               # short again
    confirm(client, order)                                                    # going out short
    set_cases(client, order, key, 6)                                          # the order changes
    after = flag(db_cursor, order)
    assert (after['ready'], after['ready_source'], after['ready_at'], after['ready_by']) == (True, None, before['ready_at'], 'Arturo')
    assert rows(db_cursor, kind='order_ready') == []
    assert 'which is marked Ready. Check the pallets' in rows(db_cursor, kind='ready_order_changed')[-1]['body']


def test_the_hand_tick_is_refused_and_an_old_tick_can_still_be_taken_off(client, db_cursor, both, order, key):
    refused = tick(client, order, key)
    assert refused.status_code == 409 and code(refused) == 'READY_FROM_PALLETS'
    detail = refused.json()['detail']
    assert detail['message'] == ('Ready is set from the pallets now. Open Pallets for this order and enter what is on each pallet. '
                                 'Nothing was changed.')
    assert 'desde las tarimas' in detail['message_es'] and state(db_cursor, order) == (False, None)
    # The note alone can still be saved, Ready or not.
    noted = tick(client, order, key, ready=False, note='  Dock 2 ')
    assert noted.status_code == 200 and (noted.json()['ready'], noted.json()['note']) == (False, 'Dock 2')
    # An old tick comes off by hand, and cannot be put back by hand.
    old_tick(db_cursor, order)
    kept = tick(client, order, key, ready=True, note='Dock 3')
    assert kept.status_code == 200 and (kept.json()['ready'], kept.json()['note'], kept.json()['ready_by']) == (True, 'Dock 3', 'Arturo')
    off = tick(client, order, key, ready=False, note='Dock 3')
    assert off.status_code == 200 and off.json()['ready'] is False and state(db_cursor, order) == (False, None)
    assert code(tick(client, order, key)) == 'READY_FROM_PALLETS'
    # A Ready the pallets made does not come off by hand.
    add(client, order, 4)
    stays = tick(client, order, key, ready=False)
    assert stays.status_code == 409 and code(stays) == 'READY_SET_BY_PALLETS' and 'corrige las tarimas' in stays.json()['detail']['message_es']
    assert state(db_cursor, order) == (True, 'pallets')
    assert tick(client, order, key, ready=True, note='Dock 4').json()['ready_source'] == 'pallets'      # the note still saves
    assert flag(db_cursor, order)['note'] == 'Dock 4' and flag(db_cursor, order)['ready_by'] == 'Arturo'


def test_taking_an_old_tick_off_while_the_pallets_match_leaves_the_order_ready_from_the_pallets(client, db_cursor, both, order, key):
    old_tick(db_cursor, order)
    add(client, order, 4)
    assert state(db_cursor, order) == (True, None)
    off = tick(client, order, key, ready=False)
    assert off.status_code == 200 and (off.json()['ready'], off.json()['ready_source']) == (True, 'pallets')


def test_the_ready_ticket_is_refused_when_it_is_prepared(client, db_cursor, both, order, key):
    r = client.post(f"/sales/orders/{order['id']}/ready/prepare", headers=headers(key), json={'ready': True})
    assert r.status_code == 200, r.text
    [blocker] = r.json()['draft']['blockers']                                 # the draft says why it cannot be recorded
    assert blocker['error_code'] == 'READY_FROM_PALLETS' and 'desde las tarimas' in blocker['message_es']
    refused = commit(client, r.json(), key)
    assert refused.status_code == 409 and state(db_cursor, order) == (False, None)
    old_tick(db_cursor, order)
    done = save(client, f"/sales/orders/{order['id']}/ready/prepare", {'ready': False}, key)
    assert done['ready'] is False and state(db_cursor, order) == (False, None)


def test_a_part_shipment(client, db_cursor, both, notices_on, order, shipping, key):
    # Short by one case and confirmed; the three cases leave: nothing is on the pallets for the case still to ship.
    add(client, order, 3)
    confirm(client, order)
    assert state(db_cursor, order) == (True, 'pallets_short')
    shipped = ship(client, order, shipping, key, 75)
    assert state(db_cursor, order) == (False, None)
    seen = look(client, order)
    assert (seen['status'], seen['ready_source']) == ('none', None) and seen['products'][0]['ordered'] == 1
    # The last case is put on a pallet: Ready again, a new moment, Luz is told again.
    assert add(client, order, 1, pallet_number=2).json()['ready_source'] == 'pallets'
    assert len(rows(db_cursor, kind='order_ready')) == 2
    # The shipment is voided: four cases to ship again and four on the pallets.
    db_cursor.execute('SELECT transaction_id FROM sales_order_shipments WHERE sales_order_line_id=%s', (order['line']['id'],))
    void = client.post(f"/void/{db_cursor.fetchone()['transaction_id']}", json={'reason': 'TEST wrong truck'}, headers=headers(key))
    assert void.status_code == 200, void.text
    assert look(client, order)['status'] == 'matches' and state(db_cursor, order) == (True, 'pallets')
    assert shipped


def test_a_part_shipment_of_matching_pallets_keeps_ready_for_what_is_still_on_them(client, db_cursor, both, order, shipping, key):
    add(client, order, 4)
    moment = flag(db_cursor, order)['ready_at']
    ship(client, order, shipping, key, 50)                                    # two of the four cases leave
    seen = look(client, order)
    assert (seen['status'], seen['products'][0]['ordered'], seen['products'][0]['on_pallets']) == ('matches', 2, 2)
    assert state(db_cursor, order) == (True, 'pallets') and flag(db_cursor, order)['ready_at'] == moment
    # More left than was on the pallets? Then what stays is short, and Ready comes off.
    ship(client, order, shipping, key, 25)
    db_cursor.execute("UPDATE sales_order_lines SET quantity_lb=quantity_lb+25 WHERE id=%s", (order['line']['id'],))
    assert ready_from_pallets.sync(db_cursor, order['id'], 'Luz') == 'off' and state(db_cursor, order) == (False, None)


def test_a_full_shipment_takes_the_pallet_ready_off(client, db_cursor, both, order, shipping, key):
    add(client, order, 4)
    ship(client, order, shipping, key, 100)
    assert state(db_cursor, order) == (False, None)


def test_a_voided_full_shipment_makes_a_fresh_ready_and_luz_is_told_once(client, db_cursor, both, notices_on, order, shipping, key):
    add(client, order, 4)
    first = flag(db_cursor, order)['ready_at']
    assert len(rows(db_cursor, kind='order_ready')) == 1
    ship(client, order, shipping, key, 100)                                   # everything left: Ready comes off
    assert state(db_cursor, order) == (False, None)
    db_cursor.execute('SELECT transaction_id FROM sales_order_shipments WHERE sales_order_line_id=%s', (order['line']['id'],))
    void = client.post(f"/void/{db_cursor.fetchone()['transaction_id']}", json={'reason': 'TEST wrong truck'}, headers=headers(key))
    assert void.status_code == 200, void.text
    # The four cases are to ship again and still on the pallets: a fresh Ready, and Luz hears it like any other.
    again = flag(db_cursor, order)
    assert (again['ready'], again['ready_source']) == (True, 'pallets') and again['ready_at'] != first
    told = rows(db_cursor, kind='order_ready')
    assert len(told) == 2 and told[-1]['recipient_name'] == 'Luz'
    assert told[-1]['source_key'] == f"order_ready:{order['id']}:{again['ready_at'].isoformat()}"
    assert 'match the order. Ready. Date wanted' in told[-1]['body'] and 'Listo. Fecha pedida' in told[-1]['body_es'] and 'coinciden con el pedido' in told[-1]['body_es']
    # The same check run again changes nothing and tells nobody.
    assert ready_from_pallets.after_shipment_change(main, db_cursor, order['id'], 'Luz') is None
    assert flag(db_cursor, order)['ready_at'] == again['ready_at'] and len(rows(db_cursor, kind='order_ready')) == 2


def test_a_closed_order_is_left_alone_and_checked_again_when_it_reopens(client, db_cursor, both, order, key):
    add(client, order, 4)
    db_cursor.execute("UPDATE sales_orders SET state='closed', state_reason='short_closed' WHERE id=%s", (order['id'],))
    db_cursor.execute("UPDATE sales_order_lines SET quantity_lb=quantity_lb+25 WHERE id=%s", (order['line']['id'],))
    assert ready_from_pallets.sync(db_cursor, order['id'], 'Luz') is None and state(db_cursor, order) == (True, 'pallets')
    path = f"/sales/orders/{order['id']}/reopen"
    preview = client.post(path, headers={'X-API-Key': key}, json={'mode': 'preview'})
    assert preview.status_code == 200, preview.text
    assert state(db_cursor, order) == (True, 'pallets')                       # a preview changes nothing
    done = client.post(path, headers={'X-API-Key': key}, json={'mode': 'commit'})
    assert done.status_code == 200, done.text
    assert state(db_cursor, order) == (False, None)                           # five cases to ship, four on the pallets


def test_a_fault_in_the_rule_never_stops_a_shipment_or_an_order_save(client, db_cursor, both, order, shipping, key, monkeypatch):
    add(client, order, 4)

    def broken(*a, **k):
        raise RuntimeError('TEST fault')
    monkeypatch.setattr(ready_from_pallets, 'wanted', broken)
    set_cases(client, order, key, 5)
    ship(client, order, shipping, key, 25)
    db_cursor.execute('SELECT quantity_lb FROM sales_order_lines WHERE id=%s', (order['line']['id'],))
    assert float(db_cursor.fetchone()['quantity_lb']) == 125


def test_a_fault_in_the_rule_never_stops_a_pallet_save_or_taking_an_old_tick_off(client, db_cursor, both, order, key, monkeypatch):
    def broken(*a, **k):
        raise RuntimeError('TEST fault')
    working = ready_from_pallets.wanted
    monkeypatch.setattr(ready_from_pallets, 'wanted', broken)
    # A pallet entry, a removal and "going out short" are kept; the page says what is on record: not Ready.
    saved = add(client, order, 3)
    assert saved.status_code == 201, saved.text
    assert (saved.json()['status'], saved.json()['ready_source']) == ('short', None)
    done = confirm(client, order)
    assert done.status_code == 201 and done.json()['short_confirmed'] and done.json()['ready_source'] is None
    line = add(client, order, 1, pallet_number=2).json()
    assert (line['status'], line['ready_source']) == ('matches', None) and state(db_cursor, order) == (False, None)
    gone = remove(client, order, line['pallets'][1]['lines'][0]['id'])
    assert gone.status_code == 201 and len(gone.json()['removed']) == 1
    db_cursor.execute('SELECT count(*) n FROM order_pallet_entries WHERE sales_order_id=%s', (order['id'],))
    assert db_cursor.fetchone()['n'] == 2
    # An old tick comes off, and the answer says it is off.
    old_tick(db_cursor, order)
    off = tick(client, order, key, ready=False)
    assert off.status_code == 200 and (off.json()['ready'], off.json()['ready_source']) == (False, None)
    assert state(db_cursor, order) == (False, None)
    # With the fault gone, the next save puts things right.
    monkeypatch.setattr(ready_from_pallets, 'wanted', working)
    assert add(client, order, 1, pallet_number=3).json()['ready_source'] == 'pallets'


def test_migration_reruns_and_the_way_back_refuses_once_pallets_made_an_order_ready(client, db_cursor, both, order, key):
    old_tick(db_cursor, order)
    db_cursor.execute(UP.read_text())
    assert state(db_cursor, order) == (True, None)                            # no existing row is changed
    db_cursor.execute('SAVEPOINT bad')
    with pytest.raises(Exception, match='ready_source'):
        db_cursor.execute("UPDATE sales_order_flags SET ready_source='hand' WHERE so_number=%s", (order['number'],))
    db_cursor.execute('ROLLBACK TO SAVEPOINT bad')
    db_cursor.execute(DOWN.read_text())
    db_cursor.execute(DOWN.read_text())
    assert ready_from_pallets.active(db_cursor) is False
    db_cursor.execute("SELECT count(*) n FROM information_schema.columns WHERE table_name='sales_order_flags' AND column_name='ready_source'")
    assert db_cursor.fetchone()['n'] == 0
    assert tick(client, order, key, ready=False).status_code == 200           # the tick works as before
    db_cursor.execute(UP.read_text())
    add(client, order, 4)
    assert state(db_cursor, order) == (True, 'pallets')
    db_cursor.execute('SAVEPOINT back')
    with pytest.raises(Exception, match='keep it'):
        db_cursor.execute(DOWN.read_text())
    db_cursor.execute('ROLLBACK TO SAVEPOINT back')


def short_shipment(client, cur, order, shipping, key, lb=75):
    """A reviewed short shipment (migration 124): the order closes and what is left goes to a balance order."""
    cur.execute((ROOT / 'migrations/124_ship_balances.sql').read_text())
    done = ship(client, order, shipping, key, lb)
    child = done['balance_order']['id']
    cur.execute('SELECT state FROM sales_orders WHERE id=%s', (order['id'],))
    assert cur.fetchone()['state'] == 'closed'
    cur.execute('SELECT transaction_id FROM shipment_lines WHERE shipment_id=%s', (done['shipment_id'],))
    return child, cur.fetchone()['transaction_id']


def void_short(client, cur, order, child, txn, key, lot):
    """The void answers as it always did: the balance order is withdrawn, the original is open, the stock is back."""
    review = client.post(f'/void/{txn}/prepare', json={'reason': 'TEST wrong truck'}, headers=headers(key))
    assert review.status_code == 200, review.text
    done = commit(client, review.json(), key)
    assert done.status_code == 200, done.text
    assert done.json()['success'] is True and done.json()['voided_transaction_id'] == txn
    cur.execute('SELECT id, state FROM sales_orders WHERE id IN (%s, %s)', (order['id'], child))
    assert {r['id']: r['state'] for r in cur.fetchall()} == {order['id']: 'open', child: 'cancelled'}
    cur.execute('SELECT sum(quantity_shipped_lb) lb FROM sales_order_lines WHERE sales_order_id=%s', (order['id'],))
    assert cur.fetchone()['lb'] == 0 and main.lot_on_hand(cur, lot) == 2000
    return done.json()


def test_a_voided_short_shipment_opens_the_order_again_and_ready_follows_its_pallets(client, db_cursor, both, notices_on, order, shipping, key):
    add(client, order, 4)
    assert state(db_cursor, order) == (True, 'pallets') and len(rows(db_cursor, kind='order_ready')) == 1
    child, txn = short_shipment(client, db_cursor, order, shipping, key)      # three of the four cases leave
    assert main.lot_on_hand(db_cursor, shipping['lot_id']) == 1925
    # The closed order is left alone. Its mark is not on record any more when the void arrives.
    db_cursor.execute('UPDATE sales_order_flags SET ready=false, ready_at=NULL, ready_source=NULL WHERE so_number=%s', (order['number'],))
    void_short(client, db_cursor, order, child, txn, key, shipping['lot_id'])
    # Four cases to ship again and four on the pallets: Ready from the pallets, a fresh moment, Luz is told.
    assert look(client, order)['status'] == 'matches'
    again = flag(db_cursor, order)
    assert (again['ready'], again['ready_source']) == (True, 'pallets') and again['ready_at'] is not None
    told = rows(db_cursor, kind='order_ready')
    assert len(told) == 2 and told[-1]['source_key'] == f"order_ready:{order['id']}:{again['ready_at'].isoformat()}"
    # The balance order was never touched by the rule.
    db_cursor.execute('SELECT count(*) n FROM sales_order_flags f JOIN sales_orders s ON s.order_number=f.so_number WHERE s.id=%s', (child,))
    assert db_cursor.fetchone()['n'] == 0


def test_a_voided_short_shipment_takes_ready_off_when_the_pallets_no_longer_cover_the_order(client, db_cursor, both, order, shipping, key):
    add(client, order, 3)                                                     # three cases on the pallets, not confirmed
    # Two cases leave. (Since issue 496 a ticket for exactly the three unconfirmed cases is refused; without the
    # shipment check, 134, a ticket that differs from the pallets is only noted.)
    child, txn = short_shipment(client, db_cursor, order, shipping, key, lb=50)
    old_mark = "UPDATE sales_order_flags SET ready=true, ready_at=NOW(), ready_by='Arturo', ready_source='pallets' WHERE so_number=%s"
    db_cursor.execute('INSERT INTO sales_order_flags (so_number) VALUES (%s) ON CONFLICT (so_number) DO NOTHING', (order['number'],))
    db_cursor.execute(old_mark, (order['number'],))
    void_short(client, db_cursor, order, child, txn, key, shipping['lot_id'])
    assert look(client, order)['status'] == 'short' and state(db_cursor, order) == (False, None)


def test_a_fault_in_the_rule_never_stops_the_void_of_a_short_shipment(client, db_cursor, both, order, shipping, key, monkeypatch):
    add(client, order, 4)
    child, txn = short_shipment(client, db_cursor, order, shipping, key)
    calls = []

    def broken(cur, order_id):
        calls.append(order_id)
        raise RuntimeError('TEST fault')
    monkeypatch.setattr(ready_from_pallets, 'wanted', broken)
    void_short(client, db_cursor, order, child, txn, key, shipping['lot_id'])
    assert calls == [order['id']]                                             # the rule ran for the original order, and only for it
    assert state(db_cursor, order) == (True, 'pallets')                       # what was on record stays


def db_fault(cur):
    """A real database error: without a savepoint around it the whole transaction is lost."""
    cur.execute('SELECT 1 FROM no_such_table_for_this_test')


def test_a_database_fault_reading_ready_never_undoes_a_pallet_save(client, db_cursor, both, order, monkeypatch):
    working = ready_from_pallets.source_of
    monkeypatch.setattr(ready_from_pallets, 'source_of', lambda cur, number: db_fault(cur))
    request_id = uuid4().hex
    saved = add(client, order, 3, request_id=request_id)
    assert saved.status_code == 201, saved.text
    seen = saved.json()
    # The pallets and their comparison are in the answer; Ready is plainly not known.
    assert (seen['status'], seen['products'][0]['on_pallets'], seen['ready_unavailable']) == ('short', 3, True)
    assert (seen['ready_from_pallets'], seen['ready_source']) == (None, None)
    again = add(client, order, 3, request_id=request_id)                      # the same Save, sent again
    assert again.status_code == 201 and again.json()['replayed'] is True and again.json()['ready_unavailable'] is True

    def counts():
        db_cursor.execute('SELECT count(*) n FROM order_pallet_entries WHERE sales_order_id=%s', (order['id'],))
        entries = db_cursor.fetchone()['n']
        db_cursor.execute("SELECT count(*) n FROM actor_write_audit WHERE target_table='order_pallet_entries'")
        return entries, db_cursor.fetchone()['n']
    assert counts() == (1, 1)
    # Going out short and a removal are kept in the same way.
    done = confirm(client, order)
    assert done.status_code == 201 and done.json()['short_confirmed'] and done.json()['ready_unavailable'] is True
    assert state(db_cursor, order) == (True, 'pallets_short')                 # the rule itself worked
    gone = remove(client, order, seen['pallets'][0]['lines'][0]['id'])
    assert gone.status_code == 201 and len(gone.json()['removed']) == 1 and gone.json()['ready_unavailable'] is True
    assert look(client, order)['ready_unavailable'] is True                   # the page alone, too
    monkeypatch.setattr(ready_from_pallets, 'source_of', working)
    seen = look(client, order)
    assert (seen['ready_unavailable'], seen['ready_from_pallets'], seen['ready_source']) == (False, True, None)


def test_a_notice_that_fails_never_undoes_the_ready_worked_out_after_a_shipment_change(client, db_cursor, both, notices_on, order, shipping, key, monkeypatch):
    add(client, order, 4)
    ship(client, order, shipping, key, 100)
    assert state(db_cursor, order) == (False, None)
    working = order_notices._tell_ready
    monkeypatch.setattr(order_notices, '_tell_ready', lambda api, cur, *a, **k: db_fault(cur))
    db_cursor.execute('SELECT transaction_id FROM sales_order_shipments WHERE sales_order_line_id=%s', (order['line']['id'],))
    void = client.post(f"/void/{db_cursor.fetchone()['transaction_id']}", json={'reason': 'TEST wrong truck'}, headers=headers(key))
    assert void.status_code == 200, void.text
    assert state(db_cursor, order) == (True, 'pallets')                       # Ready stands although its notice could not be made
    assert len(rows(db_cursor, kind='order_ready')) == 1
    monkeypatch.setattr(order_notices, '_tell_ready', working)
    assert ready_from_pallets.after_shipment_change(main, db_cursor, order['id'], 'Luz') is None
    assert len(rows(db_cursor, kind='order_ready')) == 2                      # the missed notice, once


def not_ready(cur):
    return rows(cur, kind='order_not_ready')


def test_luz_is_told_once_when_a_removed_pallet_line_takes_ready_off(client, db_cursor, both, notices_on, order):
    seen = add(client, order, 4).json()
    moment = flag(db_cursor, order)['ready_at']
    assert not_ready(db_cursor) == []
    assert remove(client, order, seen['pallets'][0]['lines'][0]['id']).status_code == 201
    assert state(db_cursor, order) == (False, None)
    [told] = not_ready(db_cursor)
    label = order_notices._label(order_notices.snapshot(db_cursor, order['id']))
    assert order['number'] in label
    assert told['recipient_name'] == 'Luz' and told['subject'] == f'No longer Ready: {label}' and told['subject_es'] == f'Ya no está listo: {label}'
    assert told['source_key'] == f"order_not_ready:{order['id']}:{moment.isoformat()}" and told['link'] == f"pallets.html?order={order['id']}"
    body, body_es = told['body'].split('\n'), told['body_es'].split('\n')
    assert body[:3] == [f'Order {label} is no longer Ready.',
                        'A pallet entry was changed. No pallet is entered for what is still to ship.',
                        'What is still to ship, and what is on the pallets:']
    assert body[3].startswith('- ') and body[3].endswith(': ordered 4 cases, on the pallets 0 cases')
    assert re.fullmatch(r'Changed by Arturo on \d{4}-\d\d-\d\d \d\d:\d\d\. Open Pallets for this order to see it\.', body[4]) and len(body) == 5
    assert body_es[:3] == [f'El pedido {label} ya no está listo.',
                           'Se cambió un registro de tarimas. No hay tarimas registradas para lo que falta por enviar.',
                           'Lo que falta por enviar, y lo que hay en las tarimas:']
    assert body_es[3].endswith(': pedido 4 cajas, en las tarimas 0 cajas')
    assert re.fullmatch(r'Cambio hecho por Arturo el \d{4}-\d\d-\d\d \d\d:\d\d\. Abre Tarimas en este pedido para verlo\.', body_es[4])
    # Nobody else hears it, and running the rule again says nothing more.
    db_cursor.execute("SELECT DISTINCT recipient_name FROM notices WHERE kind='order_not_ready'")
    assert [r['recipient_name'] for r in db_cursor.fetchall()] == ['Luz']
    assert ready_from_pallets.sync(db_cursor, order['id'], 'Arturo', api=main, cause='pallets') is None
    assert order_notices.not_ready(main, db_cursor, order['id'], 'Arturo', moment, 'pallets') == []   # the same Ready that ended: one notice
    assert len(not_ready(db_cursor)) == 1
    # Ready again and off again is another Ready that ended: a second notice.
    again = add(client, order, 4, pallet_number=2).json()
    assert again['ready_source'] == 'pallets'
    assert add(client, order, 1, pallet_number=3).json()['status'] == 'over'
    assert len(not_ready(db_cursor)) == 2 and 'The pallets hold more than the order asks for.' in not_ready(db_cursor)[-1]['body']
    assert 'Las tarimas tienen más de lo que pide el pedido.' in not_ready(db_cursor)[-1]['body_es']


def test_luz_is_told_when_an_order_change_takes_ready_off_also_when_she_made_it(client, db_cursor, both, notices_on, order, key):
    add(client, order, 4)
    set_cases(client, order, key, 5)                                          # the owner's key: the save is not Luz's
    assert state(db_cursor, order) == (False, None)
    [told] = not_ready(db_cursor)
    assert 'The order was changed. The pallets hold less than the order, and going out short is not confirmed for these pallets.' in told['body']
    assert ': ordered 5 cases, on the pallets 4 cases' in told['body'] and ': pedido 5 cajas, en las tarimas 4 cajas' in told['body_es']
    assert len(rows(db_cursor, kind='ready_order_changed')) == 1              # Arturo's own notice is as before
    set_cases(client, order, key, 4)
    assert state(db_cursor, order) == (True, 'pallets')
    # Luz's own save takes it off: she is told all the same (the owner said each time).
    db_cursor.execute('UPDATE sales_order_lines SET quantity_lb=150 WHERE id=%s', (order['line']['id'],))
    assert ready_from_pallets.sync(db_cursor, order['id'], 'Luz', api=main, cause='order') == 'off'
    assert len(not_ready(db_cursor)) == 2 and 'Changed by Luz on ' in not_ready(db_cursor)[-1]['body']


def test_luz_is_told_when_the_shortage_confirmation_no_longer_covers_the_pallets(client, db_cursor, both, notices_on, order):
    add(client, order, 2)
    confirm(client, order)
    assert state(db_cursor, order) == (True, 'pallets_short')
    add(client, order, 1, pallet_number=2)                                    # still short; this comparison was never confirmed
    assert state(db_cursor, order) == (False, None)
    [told] = not_ready(db_cursor)
    assert 'A pallet entry was changed. The pallets hold less than the order, and going out short is not confirmed for these pallets.' in told['body']
    assert ': ordered 4 cases, on the pallets 3 cases' in told['body']


def test_luz_is_told_when_a_recorded_or_a_voided_shipment_takes_ready_off(client, db_cursor, both, notices_on, order, shipping, key):
    add(client, order, 3)
    confirm(client, order)
    ship(client, order, shipping, key, 25)                                    # one case leaves: three to ship, two on the pallets
    assert state(db_cursor, order) == (False, None)                           # short in another way than was confirmed
    [told] = not_ready(db_cursor)
    assert ('A shipment was recorded. The pallets hold less than the order, and going out short is not confirmed for these pallets.'
            in told['body']) and 'Se registró un envío.' in told['body_es']
    assert ': ordered 3 cases, on the pallets 2 cases' in told['body']
    # Going out short is confirmed for what is there now; then the shipment is voided and that confirmation covers nothing.
    assert confirm(client, order).status_code == 201 and state(db_cursor, order) == (True, 'pallets_short')
    db_cursor.execute('SELECT transaction_id FROM sales_order_shipments WHERE sales_order_line_id=%s', (order['line']['id'],))
    void = client.post(f"/void/{db_cursor.fetchone()['transaction_id']}", json={'reason': 'TEST wrong truck'}, headers=headers(key))
    assert void.status_code == 200, void.text
    assert state(db_cursor, order) == (False, None) and len(not_ready(db_cursor)) == 2
    assert 'A shipment entry was voided or restored.' in not_ready(db_cursor)[-1]['body']
    assert 'Se anuló o se restauró un registro de envío.' in not_ready(db_cursor)[-1]['body_es']
    assert ': ordered 4 cases, on the pallets 3 cases' in not_ready(db_cursor)[-1]['body']


def test_no_not_ready_notice_when_the_order_shipped_in_full_was_closed_or_was_cancelled(client, db_cursor, both, notices_on, shipping, key):
    def new():
        made = make_order(client, db_cursor, shipping, key)
        db_cursor.execute('SELECT order_number FROM sales_orders WHERE id=%s', (made['id'],))
        made['number'] = db_cursor.fetchone()['order_number']
        add(client, made, 4)
        assert state(db_cursor, made) == (True, 'pallets')
        return made
    full = new()
    ship(client, full, shipping, key, 100)                                    # Luz has the shipment's own notice
    assert len(rows(db_cursor, kind='order_shipped')) == 1
    cancelled = new()
    save(client, f"/sales/orders/{cancelled['id']}/cancel/prepare", {'reason': 'customer_cancelled', 'note': 'TEST'}, key)
    assert len(rows(db_cursor, kind='ready_order_cancelled')) == 1            # Arturo's notice, as before
    closed = new()
    db_cursor.execute("UPDATE sales_orders SET state='closed', state_reason='short_closed' WHERE id=%s", (closed['id'],))
    assert ready_from_pallets.sync(db_cursor, closed['id'], 'Luz', api=main, cause='order') is None
    assert not_ready(db_cursor) == []


def test_a_not_ready_notice_that_fails_never_stops_the_save_or_puts_ready_back(client, db_cursor, both, notices_on, order, monkeypatch):
    seen = add(client, order, 4).json()
    monkeypatch.setattr(order_notices, 'not_ready', lambda api, cur, *a, **k: db_fault(cur))
    gone = remove(client, order, seen['pallets'][0]['lines'][0]['id'])
    assert gone.status_code == 201 and len(gone.json()['removed']) == 1 and gone.json()['ready_source'] is None
    assert state(db_cursor, order) == (False, None) and not_ready(db_cursor) == []


def test_without_130_nobody_hears_not_ready(client, db_cursor, on, notices_on, order, key):
    seen = add(client, order, 4).json()
    assert tick(client, order, key).status_code == 200
    assert remove(client, order, seen['pallets'][0]['lines'][0]['id']).status_code == 201
    assert ready_from_pallets.sync(db_cursor, order['id'], 'Arturo', api=main, cause='pallets') is None
    assert not_ready(db_cursor) == [] and flag(db_cursor, order)['ready'] is True   # the hand tick is as before
