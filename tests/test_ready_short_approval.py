""""Ready, short": the office chooses "ship as it is" (migration 131, ready_short.py; B65), LOCAL test database only."""
import io
import time
from pathlib import Path
from urllib.parse import urlencode
from uuid import uuid4

import pypdf
import pytest

import main
import packing_list
import ready_short
import ship_tickets
from tests.test_actor_attribution import client, actors  # noqa: F401  (fixtures)
from tests.test_order_notices import save
from tests.test_pallet_entry import add, code, confirm, key, look, make_order, on, remove  # noqa: F401
from tests.test_person_notices import notices_on, rows  # noqa: F401
from tests.test_ready_check import named, ship
from tests.test_ready_from_pallets import UP as UP_130, order, set_cases, short_shipment, state, void_short  # noqa: F401
from tests.test_ship_tickets import shipping, storage  # noqa: F401
from tests.test_trusted_browsers import migrated, people  # noqa: F401
from tests.test_write_tickets import commit, headers  # noqa: F401

pytestmark = pytest.mark.db
ROOT = Path(__file__).resolve().parents[1]
UP = ROOT / 'migrations/131_ready_short_approvals.sql'
DOWN = ROOT / 'migrations/down/131_ready_short_approvals_down.sql'
LOCKED = ("This order goes out short and the office has not chosen 'ship as it is' yet. Nothing can be printed until then.")


@pytest.fixture
def ready(db_cursor, on):
    """125 and 130: Ready comes from the pallets; "ship as it is" is still off."""
    db_cursor.execute(UP_130.read_text())


@pytest.fixture
def all_on(db_cursor, ready):
    db_cursor.execute(UP.read_text())


def short(client, order, cases=3, note=None):
    """Arturo puts 3 of the 4 cases on a pallet and confirms that the order goes out short."""
    add(client, order, cases)
    done = confirm(client, order, note=note)
    assert done.status_code == 201, done.text
    return done.json()


def approve(client, order, who='Luz', note=None, request_id=None, version=None, confirmation=None):
    """Chooses for what the page shows now, unless a test passes the version or the confirmation of an older page."""
    page = look(client, order)
    return client.post(f"/sales/orders/{order['id']}/pallets/ship-as-is", headers=named(who),
                       json={'note': note, 'version': version or page.get('version', 'none'),
                             'confirmation_id': confirmation or page.get('short_confirmation_id') or 0,
                             'client_request_id': request_id or uuid4().hex})


def slip(client, order, key):
    return client.get(f"/sales/orders/{order['id']}/packing-slip", headers={'X-API-Key': key})


def slip_text(response):
    """The words printed on the slip, one string."""
    assert printed(response), response.text
    return ' '.join(' '.join(page.extract_text() for page in pypdf.PdfReader(io.BytesIO(response.content)).pages).split())


def printed(response):
    return response.status_code == 200 and response.headers['content-type'] == 'application/pdf' and response.content.startswith(b'%PDF')


def approvals(cur, order):
    cur.execute('SELECT * FROM order_short_approvals WHERE sales_order_id=%s ORDER BY id', (order['id'],))
    return cur.fetchall()


def listed(client, order, who='Luz'):
    answer = client.get('/sales/orders?state=open&limit=200', headers=named(who)).json()
    return answer, next(o for o in answer['orders'] if o['order_id'] == order['id'])


def detail(client, order, who='Luz'):
    return client.get(f"/sales/orders/{order['id']}", headers=named(who)).json()


def test_off_without_131_everything_is_as_before(client, db_cursor, ready, notices_on, order, key):
    assert ready_short.active(db_cursor) is False
    seen = short(client, order)
    assert (seen['ready_source'], seen['ready_short_approval'], seen['short_waiting'], seen['short_approval'], seen['can_approve_short']) == (
        'pallets_short', False, False, None, False)
    assert look(client, order, 'Luz')['can_approve_short'] is False
    assert printed(slip(client, order, key))                                  # no lock
    refused = approve(client, order)
    assert refused.status_code == 409 and code(refused) == 'SHIP_AS_IS_UNAVAILABLE'
    assert 'aún no está activado' in refused.json()['detail']['message_es']
    answer, mine = listed(client, order)
    assert answer['ready_short_approval'] is False and (mine['short_waiting'], mine['short_approval']) == (False, None)
    one = detail(client, order)
    assert (one['ready_short_approval'], one['short_waiting'], one['short_approval']) == (False, False, None)
    # Luz's notice is the one of before: no sentence about printing, and it opens the order.
    [note] = rows(db_cursor, kind='order_ready')
    assert 'Ship as it is' not in note['body'] and note['link'].startswith('index.html?searchRecord=')


def test_off_with_131_alone_or_without_130(client, db_cursor, on, order, key):
    db_cursor.execute(UP.read_text())                                         # 125 and 131, no 130
    assert ready_short.active(db_cursor) is False
    add(client, order, 3)
    assert confirm(client, order).json()['ready_short_approval'] is False
    assert code(approve(client, order)) == 'SHIP_AS_IS_UNAVAILABLE' and printed(slip(client, order, key))


def test_luz_chooses_ship_as_it_is_and_arturo_gets_exactly_one_notice(client, db_cursor, all_on, notices_on, order, key):
    seen = short(client, order, note='Customer agreed to 3 cases')
    assert (seen['ready_source'], seen['ready_short_approval'], seen['short_waiting'], seen['short_approval']) == ('pallets_short', True, True, None)
    assert seen['can_approve_short'] is False                                 # Arturo looks; he cannot choose
    assert look(client, order, 'Luz')['can_approve_short'] is True and look(client, order, 'Michael')['can_approve_short'] is True
    assert look(client, order, 'Miriam')['can_approve_short'] is False
    # Luz's Ready notice says that nothing prints until she chooses, and opens the Pallets page of the order.
    [told] = rows(db_cursor, kind='order_ready')
    assert 'Nothing can be printed until you choose "Ship as it is" on the Pallets page of this order.' in told['body']
    assert 'No se puede imprimir nada hasta que elijas "Enviar como está" en la página de Tarimas de este pedido.' in told['body_es']
    assert told['link'] == f"pallets.html?order={order['id']}" and 'Missing on the pallets:' in told['body']
    answer, mine = listed(client, order)
    assert answer['ready_short_approval'] is True and (mine['ready_source'], mine['short_waiting'], mine['short_approval']) == ('pallets_short', True, None)
    assert (detail(client, order)['short_waiting'], detail(client, order)['short_approval']) == (True, None)
    assert rows(db_cursor, kind='order_short_approved') == []

    done = approve(client, order, note='  Rest follows next week ')
    assert done.status_code == 201, done.text
    page = done.json()
    assert (page['replayed'], page['short_waiting'], page['can_approve_short']) == (False, False, False)
    assert page['short_approval']['by'] == 'Luz' and page['short_approval']['note'] == 'Rest follows next week'
    assert page['ready_source'] == 'pallets_short' and state(db_cursor, order) == (True, 'pallets_short')
    [row] = approvals(db_cursor, order)
    db_cursor.execute('SELECT id FROM order_pallet_confirmations WHERE sales_order_id=%s', (order['id'],))
    assert (row['confirmation_id'], row['approved_by_actor_id'], row['note']) == (db_cursor.fetchone()['id'], notices_on['luz'], 'Rest follows next week')
    db_cursor.execute("SELECT actor_id FROM actor_write_audit WHERE target_table='order_short_approvals' AND target_id=%s", (row['id'],))
    assert db_cursor.fetchone()['actor_id'] == notices_on['luz']
    [note] = rows(db_cursor, kind='order_short_approved')
    assert note['recipient_name'] == 'Arturo' and note['source_key'] == f"order_short_approved:{row['id']}"
    assert note['subject'].startswith('Ship as it is, print the papers: ') and note['subject_es'].startswith('Enviar como está, imprime los papeles: ')
    assert f"Luz chose ship as it is for order {order['number']}" in note['body'] and 'Print the papers now.' in note['body']
    assert 'Note: Rest follows next week' in note['body'] and 'Missing on the pallets:\n- Granola ' in note['body'] and note['body'].endswith(': 1 case')
    assert f"Luz eligió enviar como está el pedido {order['number']}" in note['body_es'] and 'Imprime los papeles ahora.' in note['body_es']
    assert 'Falta en las tarimas:\n- Granola ' in note['body_es'] and note['body_es'].endswith(': 1 caja')
    assert note['link'].startswith('index.html?searchRecord=')
    answer, mine = listed(client, order, 'Arturo')
    assert (mine['short_waiting'], mine['short_approval']['by']) == (False, 'Luz') and mine['short_approval']['at']
    one = detail(client, order, 'Arturo')
    assert (one['short_waiting'], one['short_approval']['by']) == (False, 'Luz')
    # Nothing more to choose: a second choice is refused and Arturo is not told again.
    again = approve(client, order, who='Michael')
    assert again.status_code == 409 and code(again) == 'SHIP_AS_IS_ALREADY_CHOSEN' and 'by Luz' in again.json()['detail']['message']
    assert len(approvals(db_cursor, order)) == 1 and len(rows(db_cursor, kind='order_short_approved')) == 1
    assert len(rows(db_cursor, kind='order_ready')) == 1                      # and Luz hears nothing new


def test_michael_may_choose_and_arturo_and_miriam_are_refused(client, db_cursor, all_on, notices_on, order):
    short(client, order)
    for who in ('Arturo', 'Miriam'):
        refused = approve(client, order, who=who)
        assert refused.status_code == 403 and code(refused) == 'SHIP_AS_IS_LUZ_MICHAEL_ONLY'
        assert refused.json()['detail']['message'] == 'Only Luz or Michael choose "ship as it is". Nothing was recorded.'
        assert refused.json()['detail']['message_es'] == 'Solo Luz o Michael eligen "enviar como está". No se registró nada.'
    assert approvals(db_cursor, order) == [] and rows(db_cursor, kind='order_short_approved') == []
    done = approve(client, order, who='Michael')
    assert done.status_code == 201 and done.json()['short_approval']['by'] == 'Michael'
    [note] = rows(db_cursor, kind='order_short_approved')
    assert 'Michael chose ship as it is for order' in note['body']


def test_a_stale_page_is_refused_and_nothing_is_recorded(client, db_cursor, all_on, notices_on, order):
    add(client, order, 2)
    old = confirm(client, order).json()['version']                            # going out short with 2 of 4 cases
    add(client, order, 1, pallet_number=2)                                    # a third case arrives
    confirm(client, order)                                                    # short again, confirmed again
    refused = approve(client, order, version=old)                             # Luz's page still showed 2 cases
    assert refused.status_code == 409 and code(refused) == 'PALLETS_CHANGED'
    assert 'elige solo si sigue siendo correcto' in refused.json()['detail']['message_es']
    assert approvals(db_cursor, order) == [] and rows(db_cursor, kind='order_short_approved') == []
    assert approve(client, order).status_code == 201


def test_a_choice_names_the_confirmation_the_page_showed(client, db_cursor, all_on, notices_on, order, key):
    seen = short(client, order, note='Customer agreed to 3 cases')            # confirmation A: 3 of 4 cases
    first = look(client, order, 'Luz')                                        # Luz opens the page and waits
    assert first['short_confirmation_id'] and first['version'] == seen['version']
    set_cases(client, order, key, 5)
    assert confirm(client, order, who='Michael', note='5 now').status_code == 201      # confirmation B: 3 of 5
    set_cases(client, order, key, 4)                                          # back to 4: B does not cover it
    assert look(client, order)['short_confirmed'] is None
    assert confirm(client, order, who='Michael', note='Truck is full').status_code == 201   # confirmation C: 3 of 4 again
    now = look(client, order, 'Luz')
    assert now['version'] == first['version'] and now['short_confirmation_id'] != first['short_confirmation_id']
    assert now['short_confirmed']['note'] == 'Truck is full'
    # Her old page: the same numbers, another confirmation. Refused, nothing recorded, nobody told.
    stale = approve(client, order, version=first['version'], confirmation=first['short_confirmation_id'])
    assert stale.status_code == 409 and code(stale) == 'SHORT_CONFIRMATION_CHANGED'
    assert 'read the new confirmation' in stale.json()['detail']['message'] and 'lee la nueva confirmación' in stale.json()['detail']['message_es']
    assert approvals(db_cursor, order) == [] and rows(db_cursor, kind='order_short_approved') == []
    assert slip(client, order, key).status_code == 409
    # The request must name a confirmation at all.
    bare = client.post(f"/sales/orders/{order['id']}/pallets/ship-as-is", headers=named('Luz'),
                       json={'version': now['version'], 'client_request_id': uuid4().hex})
    assert bare.status_code == 422 and approvals(db_cursor, order) == []
    done = approve(client, order)                                             # the page of now
    assert done.status_code == 201
    [row] = approvals(db_cursor, order)
    assert row['confirmation_id'] == now['short_confirmation_id']


def test_the_same_click_sent_twice_is_one_choice(client, db_cursor, all_on, notices_on, order):
    short(client, order)
    first = approve(client, order, request_id='same-click-0001', note='ok')
    again = approve(client, order, request_id='same-click-0001', note='ok')
    assert first.status_code == 201 and again.status_code == 201
    assert (first.json()['replayed'], again.json()['replayed']) == (False, True) and again.json()['short_approval']['by'] == 'Luz'
    assert len(approvals(db_cursor, order)) == 1 and len(rows(db_cursor, kind='order_short_approved')) == 1
    # The same number for something else (another note, another person) is refused.
    assert code(approve(client, order, request_id='same-click-0001', note='other')) == 'REQUEST_ID_USED'
    assert code(approve(client, order, request_id='same-click-0001', note='ok', who='Michael')) == 'REQUEST_ID_USED'
    assert len(approvals(db_cursor, order)) == 1


def test_refused_when_the_order_is_not_ready_short_or_not_open(client, db_cursor, all_on, order, key):
    for expected in ('none', 'short'):                                        # no pallets; short and not confirmed
        refused = approve(client, order)
        assert refused.status_code == 409 and code(refused) == 'ORDER_NOT_READY_SHORT', expected
        assert 'no hay nada que decidir' in refused.json()['detail']['message_es']
        add(client, order, 2, pallet_number=1 if expected == 'none' else 2)
    assert look(client, order)['status'] == 'matches' and code(approve(client, order)) == 'ORDER_NOT_READY_SHORT'
    long_note = approve(client, order, note='x' * 501)
    assert long_note.status_code == 422 and code(long_note) == 'NOTE_TOO_LONG'
    missing = client.post('/sales/orders/999999999/pallets/ship-as-is', headers=named('Luz'),
                          json={'version': 'none', 'confirmation_id': 1, 'client_request_id': uuid4().hex})
    assert missing.status_code == 404 and code(missing) == 'ORDER_NOT_FOUND'
    db_cursor.execute("UPDATE sales_orders SET state='closed', state_reason='short_closed' WHERE id=%s", (order['id'],))
    closed = approve(client, order)
    assert closed.status_code == 409 and code(closed) == 'ORDER_NOT_OPEN' and approvals(db_cursor, order) == []
    assert printed(slip(client, order, key))                                  # a closed order prints as before


def test_the_slip_is_locked_while_waiting_and_prints_after_the_choice(client, db_cursor, all_on, order, key):
    assert printed(slip(client, order, key))                                  # no pallets: as before
    add(client, order, 3)
    assert printed(slip(client, order, key))                                  # short and not confirmed is not Ready: as before
    confirm(client, order)
    for who in ({'X-API-Key': key}, named('Arturo'), named('Luz')):
        refused = client.get(f"/sales/orders/{order['id']}/packing-slip", headers=who)
        assert refused.status_code == 409
        assert refused.json()['detail'] == (LOCKED + " / Este pedido sale incompleto y la oficina aún no ha elegido 'enviar como está'. "
                                            'No se puede imprimir nada hasta entonces.')
    # By its order number too (the route takes both).
    assert client.get(f"/sales/orders/{order['number']}/packing-slip", headers={'X-API-Key': key}).status_code == 409
    assert approve(client, order).status_code == 201
    assert printed(slip(client, order, key)) and printed(client.get(f"/sales/orders/{order['id']}/packing-slip", headers=named('Arturo')))


def test_matching_pallets_and_an_old_hand_tick_print_as_before(client, db_cursor, all_on, order, key):
    add(client, order, 4)
    assert state(db_cursor, order) == (True, 'pallets') and printed(slip(client, order, key))
    seen = look(client, order, 'Luz')
    assert (seen['ready_short_approval'], seen['short_waiting'], seen['can_approve_short']) == (True, False, False)
    # A tick made by hand before the rule, on an order whose pallets are short and confirmed: never locked.
    remove(client, order, seen['pallets'][0]['lines'][0]['id'])
    db_cursor.execute('''INSERT INTO sales_order_flags (so_number, ready, ready_at, ready_by) VALUES (%s, true, NOW(), 'Arturo')
                         ON CONFLICT (so_number) DO UPDATE SET ready=true, ready_at=NOW(), ready_by='Arturo', ready_source=NULL''', (order['number'],))
    add(client, order, 3, pallet_number=2)
    assert confirm(client, order).status_code == 201 and state(db_cursor, order) == (True, None)
    assert printed(slip(client, order, key)) and code(approve(client, order)) == 'ORDER_NOT_READY_SHORT'


def test_a_changed_pallet_makes_the_choice_old_and_the_slip_locks_again(client, db_cursor, all_on, notices_on, order, key):
    short(client, order)
    assert approve(client, order).status_code == 201 and printed(slip(client, order, key))
    # One more pallet line, taken out again: the pallets show the confirmed lines, but they changed since the
    # confirmation (owner, 2026-12-20, issue 490): it no longer stands, so neither does the choice that answered it.
    extra = add(client, order, 1, pallet_number=2).json()
    assert extra['ready_source'] == 'pallets' and extra['short_approval'] is None and printed(slip(client, order, key))
    back = remove(client, order, extra['pallets'][1]['lines'][0]['id']).json()
    assert (back['ready_source'], back['short_waiting'], back['short_confirmed'], back['short_approval']) == (None, False, None, None)
    # Other pallet lines: short again, a new confirmation, and that one needs a new choice.
    remove(client, order, back['pallets'][0]['lines'][0]['id'])
    add(client, order, 2, pallet_number=3)
    assert printed(slip(client, order, key))                                  # short, not confirmed, not Ready
    again = confirm(client, order).json()
    assert (again['ready_source'], again['short_waiting'], again['short_approval']) == ('pallets_short', True, None)
    assert slip(client, order, key).status_code == 409
    assert listed(client, order)[1]['short_waiting'] is True and detail(client, order)['short_approval'] is None
    assert approve(client, order, who='Michael').status_code == 201 and printed(slip(client, order, key))
    kept = approvals(db_cursor, order)
    assert len(kept) == 2 and kept[0]['confirmation_id'] != kept[1]['confirmation_id']   # the first choice stays on record
    assert len(rows(db_cursor, kind='order_short_approved')) == 2             # one notice for each choice


def test_a_changed_order_makes_the_choice_old_and_the_slip_locks_again(client, db_cursor, all_on, notices_on, order, key):
    short(client, order)
    assert approve(client, order).status_code == 201
    set_cases(client, order, key, 6)                                          # the office changes the order: 6 cases, 3 on the pallets
    assert state(db_cursor, order) == (False, None) and printed(slip(client, order, key))   # not Ready any more
    seen = look(client, order, 'Luz')
    assert (seen['status'], seen['short_confirmed'], seen['short_approval'], seen['short_waiting']) == ('short', None, None, False)
    assert code(approve(client, order)) == 'ORDER_NOT_READY_SHORT'
    assert confirm(client, order).status_code == 201                          # Arturo confirms the new shortage
    assert slip(client, order, key).status_code == 409 and look(client, order)['short_waiting'] is True
    assert approve(client, order).status_code == 201 and printed(slip(client, order, key))
    assert len(approvals(db_cursor, order)) == 2
    # Changed away and back to a comparison that was confirmed and answered: that answer stands, and Luz's
    # new Ready notice says so instead of asking her again.
    set_cases(client, order, key, 5)
    set_cases(client, order, key, 6)
    assert state(db_cursor, order) == (True, 'pallets_short') and printed(slip(client, order, key))
    last = rows(db_cursor, kind='order_ready')[-1]
    assert '"Ship as it is" was already chosen for these pallets by Luz. The papers can be printed.' in last['body']
    assert '"Enviar como está" ya fue elegido para estas tarimas por Luz.' in last['body_es']
    assert len(rows(db_cursor, kind='order_short_approved')) == 2


def test_recording_the_shipment_is_never_blocked_and_the_slip_of_a_recorded_shipment_opens(client, db_cursor, all_on, order, shipping, key):
    short(client, order)
    assert slip(client, order, key).status_code == 409                        # waiting for the office
    shipped = ship(client, order, shipping, key, 50)                          # two cases leave anyway
    assert shipped
    db_cursor.execute('SELECT id FROM shipments WHERE sales_order_id=%s', (order['id'],))
    shipment = db_cursor.fetchone()['id']
    # What is left (1 case on the pallet, 2 to ship) is short and not confirmed: not Ready, so it prints.
    assert state(db_cursor, order) == (False, None) and printed(slip(client, order, key))
    assert confirm(client, order).status_code == 201 and slip(client, order, key).status_code == 409
    # The signed link of the shipment already recorded (the Floor GPT slip) is not locked, and needs no key.
    expires, receipt = int(time.time()) + 300, f'shipment-{shipment}'
    link = f"/sales/orders/{order['id']}/packing-slip?" + urlencode(
        {'receipt': receipt, 'expires': expires, 'sig': ship_tickets._sign(order['id'], receipt, expires)})
    opened = client.get(link)
    assert printed(opened)
    # It prints only what left on that shipment: the 50 lb with their lot. The case still on the pallet and
    # the "going out short" the office has not answered are not on it; the ordinary print stays locked.
    words = slip_text(opened)
    assert '50 lb' in words and packing_list.ONE_SHIPMENT_NOTE in words
    assert 'PALLETS' not in words and 'Going out short' not in words and 'confirmed by' not in words and ' 1 case' not in words
    assert slip(client, order, key).status_code == 409
    assert client.get(f"/sales/orders/{order['id']}/packing-slip", headers=named('Arturo')).status_code == 409
    # Once the office chose, every print is the whole order again, this link too.
    assert approve(client, order).status_code == 201
    whole = slip_text(client.get(link))
    assert 'PALLETS STILL ON THE FLOOR' in whole and 'Going out short, confirmed by' in whole and packing_list.ONE_SHIPMENT_NOTE not in whole
    assert slip_text(slip(client, order, key)) == whole
    # A later shipment is not counted on the first shipment's own slip.
    assert ship(client, order, shipping, key, 25)
    granola = lambda only: [r['shipped'] for r in packing_list.build(db_cursor, order['id'], only_shipment=only)['rows']][0]
    assert '(75 lb)' in granola(None) and '(50 lb)' in granola(shipment)
    # A made-up signature is still refused, and "receipt" alone opens nothing.
    assert client.get(link[:-4] + '0000').status_code == 401
    assert client.get(f"/sales/orders/{order['id']}/packing-slip?receipt={receipt}", headers={'X-API-Key': key}).status_code == 401


def test_the_choice_and_arturos_notice_are_one_save_and_a_retry_gives_exactly_one_notice(client, db_cursor, all_on, notices_on, order, key, monkeypatch):
    short(client, order)
    working = ready_short._tell_arturo

    def broken(*a, **k):
        raise RuntimeError('TEST fault')
    monkeypatch.setattr(ready_short, '_tell_arturo', broken)
    failed = approve(client, order, request_id='one-click-0001')
    assert failed.status_code == 503 and code(failed) == 'SHIP_AS_IS_NOTICE_FAILED'
    assert failed.json()['detail']['message'] == "FL could not write Arturo's notice, so nothing was recorded. Choose \"Ship as it is\" again."
    assert 'no se registró nada' in failed.json()['detail']['message_es']
    # Neither is on record, and the order still waits.
    assert approvals(db_cursor, order) == [] and rows(db_cursor, kind='order_short_approved') == []
    assert look(client, order, 'Luz')['short_waiting'] is True and slip(client, order, key).status_code == 409
    # A notice that is silently not written (no error) refuses the choice the same way.
    monkeypatch.setattr(ready_short, '_tell_arturo', lambda *a, **k: None)
    assert code(approve(client, order, request_id='one-click-0001')) == 'SHIP_AS_IS_NOTICE_FAILED' and approvals(db_cursor, order) == []
    # The same click again, with the fault gone: one choice and exactly one notice.
    monkeypatch.setattr(ready_short, '_tell_arturo', working)
    done = approve(client, order, request_id='one-click-0001')
    assert done.status_code == 201 and (done.json()['replayed'], done.json()['short_arturo_told']) == (False, True)
    again = approve(client, order, request_id='one-click-0001')
    assert again.status_code == 201 and (again.json()['replayed'], again.json()['short_arturo_told']) == (True, True)
    assert len(approvals(db_cursor, order)) == 1 and len(rows(db_cursor, kind='order_short_approved')) == 1


def test_a_later_look_writes_a_missing_notice_once(client, db_cursor, all_on, notices_on, order, key):
    short(client, order)
    assert approve(client, order, request_id='one-click-0002').status_code == 201
    [row] = approvals(db_cursor, order)
    db_cursor.execute("DELETE FROM notices WHERE kind='order_short_approved'")           # the notice is gone (a fault of before)
    # A replay of the click, the Pallets page, the order page or the orders list: each makes sure it exists.
    for see in (lambda: approve(client, order, request_id='one-click-0002').json()['short_arturo_told'],
                lambda: look(client, order, 'Arturo')['short_arturo_told'],
                lambda: detail(client, order)['short_approval']['by'] == 'Luz',
                lambda: listed(client, order)[1]['short_approval']['by'] == 'Luz'):
        db_cursor.execute("DELETE FROM notices WHERE kind='order_short_approved'")
        assert see() is True
        [note] = rows(db_cursor, kind='order_short_approved')
        assert note['recipient_name'] == 'Arturo' and note['source_key'] == f"order_short_approved:{row['id']}"
        assert 'Luz chose ship as it is for order' in note['body'] and 'Missing on the pallets:' in note['body']
    look(client, order)
    look(client, order, 'Luz')
    assert len(rows(db_cursor, kind='order_short_approved')) == 1


def test_without_notices_the_choice_is_saved_and_the_page_does_not_say_arturo_was_told(client, db_cursor, all_on, order):
    short(client, order)                                                      # migration 109 is not applied here
    done = approve(client, order)
    assert done.status_code == 201 and done.json()['short_approval']['by'] == 'Luz' and done.json()['short_arturo_told'] is False


def test_a_voided_shipments_link_waits_for_the_office_like_every_other_print(client, db_cursor, all_on, order, shipping, key):
    short(client, order)                                                      # 3 of 4 cases, confirmed
    ship(client, order, shipping, key, 75)                                    # the three cases leave before the office chose
    db_cursor.execute('SELECT id FROM shipments WHERE sales_order_id=%s', (order['id'],))
    receipt, expires = f"shipment-{db_cursor.fetchone()['id']}", int(time.time()) + 300
    link = f"/sales/orders/{order['id']}/packing-slip?" + urlencode(
        {'receipt': receipt, 'expires': expires, 'sig': ship_tickets._sign(order['id'], receipt, expires)})
    assert printed(client.get(link))                                          # the shipment stands
    # The shipment is voided before the link runs out: the pallets are on the floor again, short and confirmed.
    db_cursor.execute('SELECT transaction_id FROM sales_order_shipments WHERE sales_order_line_id=%s', (order['line']['id'],))
    void = client.post(f"/void/{db_cursor.fetchone()['transaction_id']}", json={'reason': 'TEST wrong truck'}, headers=headers(key))
    assert void.status_code == 200, void.text
    assert state(db_cursor, order) == (True, 'pallets_short') and look(client, order)['short_waiting'] is True
    refused = client.get(link)
    assert refused.status_code == 409 and refused.json()['detail'].startswith(LOCKED)
    assert slip(client, order, key).status_code == 409
    assert approve(client, order).status_code == 201
    assert printed(client.get(link)) and printed(slip(client, order, key))


@pytest.mark.parametrize('chosen', [False, True])
def test_a_voided_short_shipment_leaves_the_print_lock_as_an_ordinary_void_does(client, db_cursor, all_on, order, shipping, key, chosen):
    short(client, order)                                                      # 3 of 4 cases, confirmed
    if chosen:
        assert approve(client, order).status_code == 201
    child, txn = short_shipment(client, db_cursor, order, shipping, key)      # a reviewed short shipment (124): a balance order
    void_short(client, db_cursor, order, child, txn, key, shipping['lot_id'])
    # The original order is open again, short and confirmed as before: it waits for the office unless the office had chosen.
    assert state(db_cursor, order) == (True, 'pallets_short') and look(client, order)['short_waiting'] is not chosen
    assert detail(client, order)['short_waiting'] is not chosen
    assert printed(slip(client, order, key)) if chosen else slip(client, order, key).status_code == 409


@pytest.mark.parametrize('chosen', [False, True])
def test_the_no_longer_ready_notice_says_when_an_earlier_ship_as_it_is_is_over(client, db_cursor, all_on, notices_on, order, chosen):
    seen = short(client, order)                                               # 3 of 4 cases, confirmed: Ready, short
    if chosen:
        assert approve(client, order).status_code == 201
    assert remove(client, order, seen['pallets'][0]['lines'][0]['id']).status_code == 201
    [told] = rows(db_cursor, kind='order_not_ready')
    en = ("Luz had chosen 'ship as it is' for the shortage that was confirmed. That choice no longer applies: "
          'a new confirmation needs a new choice.')
    es = ("Luz había elegido 'enviar como está' para la salida incompleta que estaba confirmada. Esa elección ya no vale: "
          'una nueva confirmación necesita una nueva elección.')
    assert told['recipient_name'] == 'Luz' and (en in told['body'].split('\n')) is chosen and (es in told['body_es'].split('\n')) is chosen
    assert 'A pallet entry was changed. No pallet is entered for what is still to ship.' in told['body']


class Recorded:
    """A cursor that notes every statement it runs."""

    def __init__(self, cur, log):
        self._cur, self._log = cur, log

    def execute(self, sql, params=None):
        self._log.append(' '.join(str(sql).split()))
        self.params = getattr(self, 'params', []) + [params]
        return self._cur.execute(sql, params)

    def __getattr__(self, name):
        return getattr(self._cur, name)


def test_the_print_holds_the_order_row_from_the_check_to_the_last_read(client, db_cursor, all_on, order, key, monkeypatch):
    # The tests share one connection, so two real writers cannot race here. What is checked instead: the print
    # runs in ONE transaction, its first statement takes the order row FOR SHARE, and the "ship as it is" check
    # and every read of what is printed come after it in that same transaction. FOR SHARE conflicts with the
    # FOR UPDATE of the pallet saves and of "ship as it is", and with the FOR NO KEY UPDATE of order saves and
    # shipments (main._lock_sales_order), so none of them can change the order between the check and the print.
    short(client, order)
    approve(client, order)
    runs, real = [], main.get_transaction

    from contextlib import contextmanager

    @contextmanager
    def recording():
        log = []
        runs.append(log)
        with real() as cur:
            yield Recorded(cur, log)
    monkeypatch.setattr(main, 'get_transaction', recording)
    assert printed(slip(client, order, key))
    [log] = runs                                                              # one transaction for the whole print
    locks = [n for n, sql in enumerate(log) if 'FOR SHARE' in sql]
    assert locks == [1] and log[1] == 'SELECT id FROM sales_orders WHERE id=%s FOR SHARE'
    assert 'migration_markers' in log[0]                                      # only "is the rule on?" comes before it
    check = next(n for n, sql in enumerate(log) if 'order_short_approvals' in sql)
    header = next(n for n, sql in enumerate(log) if 'c.address AS customer_address' in sql)
    lines = next(n for n, sql in enumerate(log) if 'FROM sales_order_lines sol' in sql)
    pallets = max(n for n, sql in enumerate(log) if 'order_pallet_entries' in sql)
    assert 1 < header < check < lines and check < pallets                     # the check, then what is printed
    # A refused print takes the same lock first.
    runs.clear()
    remove(client, order, look(client, order)['pallets'][0]['lines'][0]['id'])
    add(client, order, 2, pallet_number=2)
    confirm(client, order)
    runs.clear()
    assert slip(client, order, key).status_code == 409
    assert 'FOR SHARE' in runs[0][1]
    # While the rule is off nothing is locked: the print is the one of before.
    db_cursor.execute("DELETE FROM migration_markers WHERE name='131_ready_short_approvals'")
    runs.clear()
    assert printed(slip(client, order, key)) and not any('FOR SHARE' in sql for sql in runs[0])


def test_the_page_shows_and_sends_one_confirmation_read_once(client, db_cursor, all_on, order, key, monkeypatch):
    import pallet_entry
    short(client, order, note='Customer agreed to 3 cases')                   # confirmation A
    a = look(client, order, 'Luz')
    real, calls = pallet_entry._confirmation, []

    def moving(cur, order_id, status, snapshot):
        """The first read finds A; any later read in the same answer would find another confirmation (C)."""
        calls.append(1)
        found = real(cur, order_id, status, snapshot)
        return found if len(calls) == 1 else {**found, 'id': found['id'] + 1000, 'by': 'Michael', 'note': 'Truck is full'}
    monkeypatch.setattr(pallet_entry, '_confirmation', moving)
    seen = look(client, order, 'Luz')
    assert len(calls) == 1                                                    # one read for the whole answer
    assert (seen['short_confirmed']['by'], seen['short_confirmed']['note']) == ('Arturo', 'Customer agreed to 3 cases')
    assert seen['short_confirmation_id'] == a['short_confirmation_id'] and seen['short_waiting'] is True
    assert 'id' not in seen['short_confirmed']


def test_a_missing_notice_is_recovered_under_the_order_lock_from_the_approved_numbers(client, db_cursor, all_on, notices_on, order, shipping, key, monkeypatch):
    import ready_from_pallets
    short(client, order)
    assert approve(client, order, note='Rest next week').status_code == 201
    [row] = approvals(db_cursor, order)
    wanted = (order['id'], row['id'])
    # The notice is there: a look locks nothing.
    seen = Recorded(db_cursor, [])
    assert ready_short.recover_notices(seen, [wanted]) is True and not any('FOR SHARE' in sql for sql in seen._log)
    # The notice is missing: the order row is held before the approval is rechecked and the notice written,
    # and its words come from the numbers stored with the approved confirmation, not from a fresh comparison.
    db_cursor.execute("DELETE FROM notices WHERE kind='order_short_approved'")
    monkeypatch.setattr(ready_from_pallets, 'missing', lambda *a, **k: (_ for _ in ()).throw(RuntimeError('TEST a fresh comparison is not used')))
    seen = Recorded(db_cursor, [])
    assert ready_short.recover_notices(seen, [wanted]) is True
    lock = next(n for n, sql in enumerate(seen._log) if 'FROM sales_orders WHERE id=%s FOR SHARE' in sql)
    recheck = next(n for n, sql in enumerate(seen._log) if 'order_short_approvals' in sql)
    written = next(n for n, sql in enumerate(seen._log) if 'INSERT INTO notices' in sql)
    assert lock < recheck < written
    [note] = rows(db_cursor, kind='order_short_approved')
    assert 'Luz chose ship as it is for order' in note['body'] and 'Note: Rest next week' in note['body']
    assert 'Missing on the pallets:\n- Granola ' in note['body'] and note['body'].endswith(': 1 case') and note['body_es'].endswith(': 1 caja')
    # The order moved on while the notice was missing (6 cases now): nothing is written for the old approval.
    db_cursor.execute("DELETE FROM notices WHERE kind='order_short_approved'")
    set_cases(client, order, key, 6)
    assert ready_short.recover_notices(db_cursor, [wanted]) is False and rows(db_cursor, kind='order_short_approved') == []
    # A new shortage confirmed and not yet chosen: still nothing for the old approval, on any look.
    assert confirm(client, order).status_code == 201
    assert ready_short.recover_notices(db_cursor, [wanted]) is False
    look(client, order, 'Luz'), detail(client, order), listed(client, order)
    assert rows(db_cursor, kind='order_short_approved') == []
    # Several orders in one request: the rows are taken in id order, whatever order they were found in.
    second = make_order(client, db_cursor, shipping, key)
    db_cursor.execute('SELECT order_number FROM sales_orders WHERE id=%s', (second['id'],))
    second['number'] = db_cursor.fetchone()['order_number']
    assert approve(client, order).status_code == 201
    short(client, second)
    assert approve(client, second).status_code == 201
    db_cursor.execute("DELETE FROM notices WHERE kind='order_short_approved'")
    db_cursor.execute('SELECT sales_order_id, max(id) AS id FROM order_short_approvals GROUP BY 1')
    found = sorted(((r['sales_order_id'], r['id']) for r in db_cursor.fetchall()), reverse=True)
    seen = Recorded(db_cursor, [])
    assert ready_short.recover_notices(seen, found) is True
    held = [params[0] for sql, params in zip(seen._log, seen.params) if 'FOR SHARE' in sql]
    assert held == sorted([order['id'], second['id']]) and len(rows(db_cursor, kind='order_short_approved')) == 2
    # The orders list makes them the same way.
    db_cursor.execute("DELETE FROM notices WHERE kind='order_short_approved'")
    listed(client, order)
    assert len(rows(db_cursor, kind='order_short_approved')) == 2


def test_a_replayed_click_after_the_order_moved_on_carries_no_current_choice(client, db_cursor, all_on, notices_on, order, key):
    short(client, order)
    assert approve(client, order, request_id='lost-answer-0001').status_code == 201      # saved; the answer is lost
    set_cases(client, order, key, 6)
    assert confirm(client, order).status_code == 201                          # a new shortage, confirmed, not chosen
    again = approve(client, order, request_id='lost-answer-0001', version='old', confirmation=1)
    assert again.status_code == 201
    page = again.json()
    assert (page['replayed'], page['short_waiting'], page['short_approval'], page['short_arturo_told']) == (True, True, None, False)
    assert slip(client, order, key).status_code == 409 and len(rows(db_cursor, kind='order_short_approved')) == 1


def test_the_pallet_saves_and_the_order_saves_take_a_lock_that_waits_for_the_print():
    # The strengths the shared lock relies on, read from the code that takes them.
    import inspect
    import pallet_entry
    assert 'FROM sales_orders WHERE id=%s FOR UPDATE' in inspect.getsource(pallet_entry._start)
    assert 'FROM sales_orders WHERE id=%s FOR UPDATE' in inspect.getsource(ready_short.register_routes)
    assert 'FOR NO KEY UPDATE' in inspect.getsource(main._lock_sales_order)
    assert 'FOR SHARE' in inspect.getsource(ready_short.hold_for_print)


def test_the_way_back_locks_its_own_table_before_the_audit_table_and_checks_after():
    """A choice writes its own row first and the audit row second; the way back must lock in that order."""
    code = '\n'.join(line for line in DOWN.read_text().splitlines() if not line.lstrip().startswith('--'))
    own, audit = code.index('LOCK TABLE order_short_approvals IN ACCESS EXCLUSIVE MODE'), code.index('LOCK TABLE actor_write_audit IN ACCESS EXCLUSIVE MODE')
    assert code.count('LOCK TABLE') == 2 and own < audit < code.index('SELECT EXISTS') < code.index('RAISE EXCEPTION')
    assert audit < code.index('FROM actor_write_audit') < code.index('DELETE FROM migration_markers')


def test_migration_reruns_rows_are_only_added_and_the_way_back_refuses_once_used(client, db_cursor, all_on, order, key):
    db_cursor.execute(UP.read_text())                                         # safe to rerun
    db_cursor.execute(DOWN.read_text())
    db_cursor.execute(DOWN.read_text())                                       # a second run is a no-op
    assert ready_short.active(db_cursor) is False
    db_cursor.execute("SELECT to_regclass('public.order_short_approvals') AS t")
    assert db_cursor.fetchone()['t'] is None
    short(client, order)
    assert printed(slip(client, order, key))                                  # off again: no lock
    db_cursor.execute(UP.read_text())
    assert slip(client, order, key).status_code == 409
    assert approve(client, order).status_code == 201
    [row] = approvals(db_cursor, order)
    for change in ("UPDATE order_short_approvals SET note='changed' WHERE id=%s", 'DELETE FROM order_short_approvals WHERE id=%s'):
        db_cursor.execute('SAVEPOINT guard')
        with pytest.raises(Exception):
            db_cursor.execute(change, (row['id'],))
        db_cursor.execute('ROLLBACK TO SAVEPOINT guard')
    # One approval for a confirmation.
    db_cursor.execute('SAVEPOINT twice')
    with pytest.raises(Exception, match='confirmation_id'):
        db_cursor.execute('''INSERT INTO order_short_approvals(sales_order_id, confirmation_id, approved_by_actor_id, client_request_id)
                             VALUES (%s,%s,%s,%s)''', (order['id'], row['confirmation_id'], row['approved_by_actor_id'], uuid4().hex))
    db_cursor.execute('ROLLBACK TO SAVEPOINT twice')
    db_cursor.execute('SAVEPOINT back')
    with pytest.raises(Exception, match='keep it'):
        db_cursor.execute(DOWN.read_text())
    db_cursor.execute('ROLLBACK TO SAVEPOINT back')
    assert len(approvals(db_cursor, order)) == 1
