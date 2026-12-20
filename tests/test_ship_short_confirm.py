"""Ship and a short load (owner's decision of 2026-12-20, issue 496).

1. Pallets short of the order and "going out short" not confirmed for them: Ship is refused
   (`SHIP_SHORT_NOT_CONFIRMED`), on the draft and again at Record. Arturo confirms on the Pallets page and
   ships the same draft.
2. Confirmed, and the order still waits for the office's "Ship as it is": Ship is not refused. Luz and Michael
   get one notice that it shipped before the office chose.

A shortage corrected at the door, one the office answered, an order with no pallets, with matching pallets,
with an old hand tick, a ticket that differs from the pallets, and every case with a switch off: as before."""
import inspect
import json
from pathlib import Path

import pytest

import main
import pallet_entry
import ready_short
import ship_short
import ship_tickets
from tests.test_actor_attribution import client, actors  # noqa: F401  (fixtures)
from tests.test_pallet_entry import add, confirm, key, look, make_order, on, remove  # noqa: F401
from tests.test_person_notices import notices_on, rows  # noqa: F401
from tests.test_ready_check import named
from tests.test_ready_from_pallets import UP as UP_130, old_tick
from tests.test_ready_short_approval import UP as UP_131, approve
from tests.test_reprint_papers import enforce, papers, print_both, record  # noqa: F401
from tests.test_ship_tickets import ship_body, shipping, storage  # noqa: F401
from tests.test_trusted_browsers import migrated, people  # noqa: F401
from tests.test_write_tickets import commit, headers

pytestmark = pytest.mark.db
ROOT = Path(__file__).resolve().parents[1]
CODE, KIND, FACT = 'SHIP_SHORT_NOT_CONFIRMED', 'order_shipped_before_choice', 'shipped_before_office_choice'
EN = ('This order is going out short and that is not confirmed yet. Confirm it on the Pallets page, then ship. '
      'Nothing was recorded.')
ES = ('Este pedido sale incompleto y eso aún no está confirmado. Confírmalo en la página de Tarimas y luego envía. '
      'No se registró nada.')
UP_124 = ROOT / 'migrations/124_ship_balances.sql'


@pytest.fixture
def all_on(db_cursor, enforce, notices_on):
    """125, 130, 131, 133, 134, notices (109) and the short-shipment rule (124): production as it is."""
    db_cursor.execute(UP_131.read_text())
    db_cursor.execute(UP_124.read_text())


@pytest.fixture
def order(client, db_cursor, shipping, key):
    made = make_order(client, db_cursor, shipping, key)                       # four 25 lb cases and a pallet charge
    db_cursor.execute('SELECT order_number FROM sales_orders WHERE id=%s', (made['id'],))
    return {**made, 'number': db_cursor.fetchone()['order_number']}


def prep(client, order, shipping, key, lb=75):
    r = client.post(f"/sales/orders/{order['id']}/ship/prepare", headers=headers(key),
                    json=ship_body(shipping, lines=[{'line_id': order['line']['id'], 'quantity_lb': lb}]))
    assert r.status_code == 200, r.text
    return r.json()


def codes(draft, what='blockers'):
    return [b['code'] for b in draft[what]]


def shipments(cur, order):
    cur.execute('SELECT count(*) AS n FROM shipments WHERE sales_order_id=%s', (order['id'],))
    return cur.fetchone()['n']


def ticket(cur, draft):
    cur.execute('SELECT status, operator_id, response FROM write_tickets WHERE id=%s', (draft['ticket_id'],))
    return cur.fetchone()


def enter_again(client, order, cases=3):
    """The pallet line is taken out and entered again with the same count: the same numbers, another load."""
    entry = look(client, order)['pallets'][0]['lines'][0]['id']
    assert remove(client, order, entry).status_code == 201
    assert add(client, order, cases).status_code == 201


def product_name(cur, product_id):
    cur.execute('SELECT name FROM products WHERE id=%s', (product_id,))
    return cur.fetchone()['name']


def told(cur):
    return rows(cur, kind=KIND)


def test_short_and_not_confirmed_is_refused_on_the_draft_and_at_record_then_ships_once_confirmed(client, db_cursor, all_on, order, shipping, key):
    assert add(client, order, 3).json()['status'] == 'short'                 # three of four cases; nobody confirmed
    draft = prep(client, order, shipping, key)                               # the ticket ships what is on the pallets
    assert codes(draft) == [CODE] and draft['can_commit'] is False
    [said] = draft['blockers']
    assert said == {'code': CODE, 'message': EN, 'message_es': ES, 'link': f"pallets.html?order={order['id']}"}
    assert said == draft['draft']['blockers'][0]
    refused = record(client, draft, key)
    assert refused.status_code == 409, refused.text
    detail = refused.json()['detail']
    assert (detail['error_code'], detail['message'], detail['message_es']) == (CODE, EN, ES) and detail['blockers'] == [said]
    assert shipments(db_cursor, order) == 0 and ticket(db_cursor, draft)['status'] == 'prepared'   # the same draft goes on
    assert main.lot_on_hand(db_cursor, shipping['lot_id']) == 2000 and told(db_cursor) == []
    # Arturo's one tap on the Pallets page; nobody else is needed. The same draft is recorded.
    assert confirm(client, order).json()['ready_source'] == 'pallets_short'
    assert codes(prep(client, order, shipping, key)) == []
    done = record(client, draft, key)
    assert done.status_code == 200, done.text
    assert shipments(db_cursor, order) == 1 and main.lot_on_hand(db_cursor, shipping['lot_id']) == 1925


def test_a_confirmation_that_ended_between_the_draft_and_record_refuses_record(client, db_cursor, all_on, order, shipping, key):
    add(client, order, 3)
    assert confirm(client, order).status_code == 201 and approve(client, order).status_code == 201
    draft = prep(client, order, shipping, key)
    assert draft['blockers'] == [] and draft['can_commit'] is True
    enter_again(client, order)                                               # a pallet line entered after the confirmation
    assert (look(client, order)['status'], look(client, order)['short_confirmed']) == ('short', None)
    refused = record(client, draft, key)
    assert refused.status_code == 409 and refused.json()['detail']['error_code'] == CODE
    assert shipments(db_cursor, order) == 0 and ticket(db_cursor, draft)['status'] == 'prepared'
    assert confirm(client, order).status_code == 201                         # confirmed again: the same draft is recorded
    assert record(client, draft, key).status_code == 200 and shipments(db_cursor, order) == 1


def test_the_office_case_ships_and_luz_and_michael_are_told_once(client, db_cursor, all_on, order, shipping, key):
    granola = product_name(db_cursor, order['food'])
    add(client, order, 3)
    page = confirm(client, order).json()                                     # known short before any paper was printed
    assert (page['short_waiting'], page['short_at_door']) == (True, False)
    draft = prep(client, order, shipping, key)
    assert draft['blockers'] == [] and CODE not in codes(draft, 'warnings')
    done = record(client, draft, key)
    assert done.status_code == 200, done.text
    answer, who = done.json(), ticket(db_cursor, draft)['operator_id']
    db_cursor.execute('SELECT id FROM order_pallet_confirmations WHERE sales_order_id=%s', (order['id'],))
    assert answer[FACT] == {'confirmation_id': db_cursor.fetchone()['id'], 'by': who}
    notices = told(db_cursor)
    assert sorted(n['recipient_name'] for n in notices) == ['Luz', 'Michael']
    for n in notices:
        assert n['source_key'] == f"{KIND}:{answer['shipment_id']}"
        assert n['subject'] == f"Shipped before the office chose: {order['number']}"
        assert n['subject_es'] == f"Enviado antes de que la oficina eligiera: {order['number']}"
        assert n['body'] == (f'{order["number"]} was shipped by {who} while it was still waiting for "Ship as it is". The load was short:\n'
                             f'- {granola}: 1 case\nNothing is blocked; check the shipment.')
        assert n['body_es'] == (f'{order["number"]} fue enviado por {who} mientras aún esperaba "Enviar como está". La carga salió incompleta:\n'
                                f'- {granola}: 1 caja\nNada está bloqueado; revisa el envío.')
        assert n['link'] == main.order_notices.order_link(order['id'])
    # The same Record sent again answers the same receipt and tells nobody again; neither does a later read or the job.
    again = record(client, draft, key)
    assert again.status_code == 200 and again.json()['receipt_number'] == answer['receipt_number']
    assert client.get('/sales/orders', headers=named('Luz')).status_code == 200
    assert ship_short.recover(main, db_cursor) == 0 and ready_short.door_reminders(db_cursor, None) == []
    assert len(told(db_cursor)) == 2 and shipments(db_cursor, order) == 1
    # Nothing is left waiting for the office: the order closed short, its balance order has no pallets.
    db_cursor.execute('SELECT state FROM sales_orders WHERE id=%s', (order['id'],))
    assert db_cursor.fetchone()['state'] == 'closed'
    after = look(client, order)
    assert (after['short_waiting'], after['can_approve_short']) == (False, False)
    assert ready_short.print_locked(db_cursor, order['id']) is False and ship_short.waiting(db_cursor, answer['balance_order']['id']) is None
    listed = client.get('/sales/orders', headers=named('Luz')).json()['orders']
    assert not any(o.get('short_waiting') for o in listed)


def test_after_the_office_chose_and_in_the_door_case_it_ships_with_no_new_notice(client, db_cursor, all_on, shipping, key):
    chosen = make_order(client, db_cursor, shipping, key)
    add(client, chosen, 3)
    assert confirm(client, chosen).status_code == 201 and approve(client, chosen).status_code == 201
    draft = prep(client, chosen, shipping, key)
    assert draft['blockers'] == []
    done = record(client, draft, key)
    assert done.status_code == 200 and FACT not in done.json() and told(db_cursor) == []
    # The door case: the papers were printed for the whole load, then a pallet came off and Arturo confirmed.
    door = make_order(client, db_cursor, shipping, key)
    add(client, door, 4)
    print_both(client, door)
    enter_again(client, door, cases=3)
    assert codes(prep(client, door, shipping, key)) == ['PAPERS_CHANGED', CODE]   # not confirmed yet: also refused
    page = confirm(client, door).json()
    assert (page['short_waiting'], page['short_at_door']) == (False, True)
    print_both(client, door)
    draft = prep(client, door, shipping, key)
    assert draft['blockers'] == []
    done = record(client, draft, key)
    assert done.status_code == 200 and FACT not in done.json() and told(db_cursor) == []
    assert sorted(n['recipient_name'] for n in rows(db_cursor, kind='order_short_at_door')) == ['Luz', 'Michael']


def test_no_pallets_matching_pallets_an_old_tick_and_a_ticket_that_differs_are_as_before(client, db_cursor, all_on, shipping, key):
    none = make_order(client, db_cursor, shipping, key)                       # no pallets at all: a short shipment as always
    draft = prep(client, none, shipping, key)
    assert draft['blockers'] == [] and record(client, draft, key).status_code == 200
    whole = make_order(client, db_cursor, shipping, key)                      # the pallets match the order
    assert add(client, whole, 4).json()['status'] == 'matches'
    draft = prep(client, whole, shipping, key, 100)
    assert draft['blockers'] == [] and record(client, draft, key).status_code == 200
    ticked = make_order(client, db_cursor, shipping, key)                     # Ready ticked by hand before the rule, no pallets
    db_cursor.execute('SELECT order_number FROM sales_orders WHERE id=%s', (ticked['id'],))
    old_tick(db_cursor, {'number': db_cursor.fetchone()['order_number']})
    draft = prep(client, ticked, shipping, key)
    assert draft['blockers'] == [] and record(client, draft, key).status_code == 200
    # A ticket that is not what is on the pallets is the pallet check's alone, short pallets or not.
    differs = make_order(client, db_cursor, shipping, key)
    add(client, differs, 3)
    assert codes(prep(client, differs, shipping, key, 100)) == ['SHIP_NOT_AS_PALLETS']
    assert codes(prep(client, differs, shipping, key, 50)) == ['SHIP_NOT_AS_PALLETS']
    over = make_order(client, db_cursor, shipping, key)                       # more on the pallets than the order asks for
    assert add(client, over, 5).json()['status'] == 'over'
    assert codes(prep(client, over, shipping, key, 100)) == ['SHIP_NOT_AS_PALLETS']
    assert told(db_cursor) == []


def test_with_only_pallet_entry_on_nothing_is_refused(client, db_cursor, on, order, shipping, key):
    assert add(client, order, 3).json()['status'] == 'short'                 # 125 alone: "going out short" decides nothing yet
    draft = prep(client, order, shipping, key)
    assert draft['blockers'] == [] and CODE not in codes(draft, 'warnings')
    assert record(client, draft, key).status_code == 200 and shipments(db_cursor, order) == 1


def test_without_pallet_entry_nothing_is_asked(client, db_cursor, people, order, shipping, key):
    draft = prep(client, order, shipping, key)
    assert draft['blockers'] == [] and record(client, draft, key).status_code == 200
    assert ship_short.blocker(db_cursor, order['id']) is None and ship_short.waiting(db_cursor, order['id']) is None


def test_with_ready_from_the_pallets_and_no_office_step_it_is_refused_and_nobody_is_told(client, db_cursor, on, notices_on, order, shipping, key):
    db_cursor.execute(UP_130.read_text())                                    # 125 and 130; no office step (131), no papers
    add(client, order, 3)
    draft = prep(client, order, shipping, key)
    assert codes(draft) == [CODE] and record(client, draft, key).status_code == 409 and shipments(db_cursor, order) == 0
    assert confirm(client, order).json()['ready_source'] == 'pallets_short'
    done = record(client, draft, key)
    assert done.status_code == 200 and FACT not in done.json() and told(db_cursor) == []
    assert ship_short.recover(main, db_cursor) == 0


def test_without_the_shipment_check_and_without_the_papers(client, db_cursor, on, notices_on, shipping, key):
    db_cursor.execute(UP_130.read_text())
    db_cursor.execute(UP_131.read_text())                                    # 125, 130, 131: no print records (133), no check (134)
    order = make_order(client, db_cursor, shipping, key)
    add(client, order, 3)
    more = prep(client, order, shipping, key, 100)                           # the ticket differs: a note as before, nothing refused
    assert more['blockers'] == [] and 'SHIP_NOT_AS_PALLETS' in codes(more, 'warnings')
    assert codes(prep(client, order, shipping, key)) == [CODE]               # the ticket ships the pallets: refused
    assert confirm(client, order).json()['short_waiting'] is True            # without 133 there is no door case
    done = record(client, prep(client, order, shipping, key), key)
    assert done.status_code == 200 and sorted(n['recipient_name'] for n in told(db_cursor)) == ['Luz', 'Michael']


def test_without_notices_the_office_case_still_ships(client, db_cursor, papers, order, shipping, key):
    db_cursor.execute(UP_131.read_text())                                    # no migration 109: there is no notices list
    add(client, order, 3)
    assert confirm(client, order).json()['short_waiting'] is True
    done = record(client, prep(client, order, shipping, key), key)
    assert done.status_code == 200 and done.json()[FACT]['confirmation_id'] and shipments(db_cursor, order) == 1
    assert ship_short.recover(main, db_cursor) == 0


def test_a_second_partial_shipment_asks_again(client, db_cursor, papers, notices_on, order, shipping, key):
    db_cursor.execute(UP_131.read_text())                                    # no short-shipment rule (124): the order stays open
    add(client, order, 2)
    assert confirm(client, order).status_code == 201 and approve(client, order).status_code == 201
    first = record(client, prep(client, order, shipping, key, 50), key)
    assert first.status_code == 200 and told(db_cursor) == []
    assert look(client, order)['status'] == 'none'                           # what left no longer counts as on the pallets
    assert codes(prep(client, order, shipping, key, 25)) == []               # no pallet on the floor: as always
    assert add(client, order, 1, pallet_number=2).json()['status'] == 'short'   # one of the two cases left
    draft = prep(client, order, shipping, key, 25)
    assert codes(draft) == [CODE] and record(client, draft, key).status_code == 409 and shipments(db_cursor, order) == 1
    assert confirm(client, order).json()['short_waiting'] is True            # a new confirmation: the earlier choice does not answer it
    second = record(client, draft, key)
    assert second.status_code == 200 and shipments(db_cursor, order) == 2
    assert {n['source_key'] for n in told(db_cursor)} == {f"{KIND}:{second.json()['shipment_id']}"} and len(told(db_cursor)) == 2


def test_a_voided_shipment_tells_nobody_and_shipping_again_tells_for_the_new_shipment(client, db_cursor, all_on, order, shipping, key):
    add(client, order, 3)
    confirm(client, order)
    first = record(client, prep(client, order, shipping, key), key).json()
    assert len(told(db_cursor)) == 2
    db_cursor.execute('SELECT transaction_id FROM shipment_lines WHERE shipment_id=%s', (first['shipment_id'],))
    review = client.post(f"/void/{db_cursor.fetchone()['transaction_id']}/prepare", json={'reason': 'TEST wrong truck'}, headers=headers(key))
    assert review.status_code == 200, review.text
    assert commit(client, review.json(), key).status_code == 200
    assert len(told(db_cursor)) == 2 and main.lot_on_hand(db_cursor, shipping['lot_id']) == 2000   # the void: no notice of this kind
    assert ship_short.recover(main, db_cursor) == 0 and len(told(db_cursor)) == 2
    # The order is open again with the same pallets and the same confirmation: still waiting for the office.
    page = look(client, order)
    assert (page['status'], page['short_waiting']) == ('short', True)
    again = record(client, prep(client, order, shipping, key), key)
    assert again.status_code == 200 and again.json()['shipment_id'] != first['shipment_id']
    assert sorted(n['source_key'] for n in told(db_cursor)) == sorted([f"{KIND}:{first['shipment_id']}"] * 2 + [f"{KIND}:{again.json()['shipment_id']}"] * 2)


def test_a_notice_that_could_not_be_written_never_stops_the_shipment_and_is_made_later(client, db_cursor, all_on, order, shipping, key, monkeypatch):
    add(client, order, 3)
    confirm(client, order)
    real = ship_short.person_notices.notify

    def lost(*args, **kwargs):                                               # the write fails and is swallowed, as notify does
        return [] if kwargs.get('kind') == KIND else real(*args, **kwargs)

    def only_luz(*args, **kwargs):
        return real(*args, **({**kwargs, 'to': ['Luz']} if kwargs.get('kind') == KIND else kwargs))
    monkeypatch.setattr(ship_short.person_notices, 'notify', lost)
    draft = prep(client, order, shipping, key)
    done = record(client, draft, key)
    assert done.status_code == 200 and shipments(db_cursor, order) == 1 and told(db_cursor) == []
    assert ticket(db_cursor, draft)['response'][FACT] == done.json()[FACT]   # kept with the ticket: what the later notice is made from
    monkeypatch.setattr(ship_short.person_notices, 'notify', only_luz)
    assert client.get('/sales/orders', headers=named('Luz')).status_code == 200   # the next read of the orders list
    assert [n['recipient_name'] for n in told(db_cursor)] == ['Luz']
    monkeypatch.setattr(ship_short.person_notices, 'notify', real)
    import scripts.notice_reminders as job
    assert job.DOOR_RULE == ('short_at_door', ready_short.door_reminders)
    assert ready_short.door_reminders(db_cursor, None) == []                 # the weekday job: only the person still missing
    notices = told(db_cursor)
    assert sorted(n['recipient_name'] for n in notices) == ['Luz', 'Michael'] and len({n['body'] for n in notices}) == 1
    assert f'was shipped by {done.json()[FACT]["by"]} while' in notices[0]['body'] and ': 1 caja' in notices[0]['body_es']
    assert ship_short.recover(main, db_cursor) == 0 and len(told(db_cursor)) == 2


def test_a_fault_in_either_rule_lets_the_shipment_go(client, db_cursor, all_on, shipping, key, monkeypatch):
    def broken(*args, **kwargs):
        raise RuntimeError('TEST fault')
    unconfirmed = make_order(client, db_cursor, shipping, key)
    add(client, unconfirmed, 3)
    real_confirmation = pallet_entry._confirmation
    monkeypatch.setattr(ship_short.pallet_entry, '_confirmation', broken)
    assert ship_short.blocker(db_cursor, unconfirmed['id']) is None          # like the papers and the pallet check
    draft = prep(client, unconfirmed, shipping, key)
    assert draft['blockers'] == [] and record(client, draft, key).status_code == 200
    monkeypatch.setattr(ship_short.pallet_entry, '_confirmation', real_confirmation)
    waits = make_order(client, db_cursor, shipping, key)
    add(client, waits, 3)
    confirm(client, waits)
    real_locked = ready_short.print_locked
    monkeypatch.setattr(ship_short.ready_short, 'print_locked', broken)
    done = record(client, prep(client, waits, shipping, key), key)
    assert done.status_code == 200 and FACT not in done.json() and told(db_cursor) == []
    monkeypatch.setattr(ship_short.ready_short, 'print_locked', real_locked)
    third = make_order(client, db_cursor, shipping, key)
    add(client, third, 3)
    confirm(client, third)
    real_tell = ship_short._tell
    monkeypatch.setattr(ship_short, '_tell', broken)
    done = record(client, prep(client, third, shipping, key), key)
    assert done.status_code == 200 and done.json()[FACT] and told(db_cursor) == []
    monkeypatch.setattr(ship_short, '_tell', real_tell)
    assert ship_short.recover(main, db_cursor) == 1 and len(told(db_cursor)) == 2


@pytest.mark.parametrize('path', ['/ship/commit', '/ship'])
def test_the_direct_ship_routes_ask_the_same(client, db_cursor, enforce, notices_on, order, shipping, key, path):
    db_cursor.execute(UP_131.read_text())                                    # without 124: with it these routes record no short shipment at all
    mode = {'mode': 'commit'} if path == '/ship' else {}
    body = {'lines': [{'line_id': order['line']['id'], 'quantity_lb': 75}], **mode}
    send = lambda b: client.post(f"/sales/orders/{order['id']}{path}", headers={'X-API-Key': key}, json=b)  # noqa: E731
    add(client, order, 3)
    whole = send({'ship_all': True, **mode})                                 # the whole remainder is not the load: the pallet check's
    assert whole.status_code == 409 and whole.json()['detail']['error_code'] == 'SHIP_NOT_AS_PALLETS'
    refused = send(body)
    assert refused.status_code == 409, refused.text
    assert refused.json()['detail'] == {'error_code': CODE, 'message': f'{EN} / {ES}'} and shipments(db_cursor, order) == 0
    assert confirm(client, order).json()['short_waiting'] is True
    done = send(body)
    assert done.status_code == 200, done.text
    assert shipments(db_cursor, order) == 1 and sorted(n['recipient_name'] for n in told(db_cursor)) == ['Luz', 'Michael']


def test_with_the_short_shipment_rule_the_direct_routes_still_refuse_first(client, db_cursor, all_on, order, shipping, key):
    add(client, order, 3)
    refused = client.post(f"/sales/orders/{order['id']}/ship/commit", headers={'X-API-Key': key},
                          json={'lines': [{'line_id': order['line']['id'], 'quantity_lb': 75}]})
    assert refused.status_code == 409 and refused.json()['detail']['error_code'] == CODE and shipments(db_cursor, order) == 0


def direct(client, order, key, lb=75):
    return client.post(f"/sales/orders/{order['id']}/ship/commit", headers={'X-API-Key': key},
                       json={'lines': [{'line_id': order['line']['id'], 'quantity_lb': lb}]})


REAL_GUARD = main._ship_order_retry_guard


def in_the_gap(monkeypatch, change):
    """Something changes after the direct route started and before its core takes the order row."""
    def guard(cur, order_id, req):
        change(cur)
        return REAL_GUARD(cur, order_id, req)
    monkeypatch.setattr(main, '_ship_order_retry_guard', guard)


def test_the_direct_routes_read_the_office_step_under_the_order_lock(client, db_cursor, enforce, notices_on, shipping, key, monkeypatch):
    """Review round 1, finding 1: the fact is read in the core, after the order row is held, never before."""
    db_cursor.execute(UP_131.read_text())
    # The office chooses in the gap: the order did not ship before the office chose. No notice, no fact.
    chosen = make_order(client, db_cursor, shipping, key)
    add(client, chosen, 3)
    confirmation = look(client, chosen)['short_confirmation_id'] if confirm(client, chosen).status_code == 201 else None
    assert ship_short.waiting(db_cursor, chosen['id']) == confirmation and confirmation

    def approve_now(cur):
        cur.execute("""INSERT INTO order_short_approvals(sales_order_id, confirmation_id, approved_by_actor_id, client_request_id)
                       VALUES (%s, %s, %s, 'TEST-496-gap-approval')""",
                    (chosen['id'], confirmation, ship_short.person_notices.recipient_actor(cur, 'Luz')))
    in_the_gap(monkeypatch, approve_now)
    done = direct(client, chosen, key)
    assert done.status_code == 200, done.text
    assert FACT not in done.json() and told(db_cursor) == []
    # Arturo confirms in the gap: the order waits for the office when it ships. The notice is written.
    late = make_order(client, db_cursor, shipping, key)
    add(client, late, 3)
    assert ship_short.waiting(db_cursor, late['id']) is None                 # not confirmed when the request starts

    def confirm_now(cur):
        _, _, _, _, snapshot, _ = pallet_entry.compare(cur, late['id'])
        cur.execute("""INSERT INTO order_pallet_confirmations(sales_order_id, confirmed_by_actor_id, differences, client_request_id)
                       VALUES (%s, %s, %s::jsonb, 'TEST-496-gap-confirmation')""",
                    (late['id'], ship_short.person_notices.recipient_actor(cur, 'Arturo'), json.dumps(snapshot)))
        ship_short.ready_from_pallets.sync(cur, late['id'], 'Arturo')
    in_the_gap(monkeypatch, confirm_now)
    done = direct(client, late, key)
    assert done.status_code == 200, done.text
    assert done.json()[FACT]['confirmation_id'] and sorted(n['recipient_name'] for n in told(db_cursor)) == ['Luz', 'Michael']
    assert {n['source_key'] for n in told(db_cursor)} == {f"{KIND}:{done.json()['shipment_id']}"}
    core, route = inspect.getsource(main._ship_order_commit_core), inspect.getsource(main.ship_order)
    assert 'ship_short.waiting(cur, order_id) if ticket_id is None else None' in core and 'ship_short.waiting' not in route
    assert core.index('FOR NO KEY UPDATE OF so') < core.index('ship_short.waiting(') < core.index('INSERT INTO shipment_lines')


def test_a_direct_route_notice_that_could_not_be_written_is_made_later_from_its_receipt(client, db_cursor, enforce, notices_on, order, shipping, key, monkeypatch):
    """Review round 1, finding 2: the retry receipt keeps the fact, and recovery reads those receipts too."""
    db_cursor.execute(UP_131.read_text())
    add(client, order, 3)
    confirm(client, order)
    real = ship_short.person_notices.notify
    monkeypatch.setattr(ship_short.person_notices, 'notify', lambda *a, **k: [] if k.get('kind') == KIND else real(*a, **k))
    done = direct(client, order, key)
    assert done.status_code == 200 and shipments(db_cursor, order) == 1 and told(db_cursor) == []
    db_cursor.execute('SELECT response_json FROM ship_order_commit_receipts WHERE shipment_id=%s', (done.json()['shipment_id'],))
    assert db_cursor.fetchone()['response_json'][FACT] == done.json()[FACT]
    db_cursor.execute('SELECT ticket_id FROM shipments WHERE id=%s', (done.json()['shipment_id'],))
    assert db_cursor.fetchone()['ticket_id'] is None                         # no ship ticket: only the receipt has the fact
    again = direct(client, order, key)                                       # the same request again: the same shipment, still no notice
    assert again.status_code == 200 and again.json()['idempotent_replay'] is True and told(db_cursor) == []
    monkeypatch.setattr(ship_short.person_notices, 'notify', real)
    assert client.get('/sales/orders', headers=named('Luz')).status_code == 200
    notices = told(db_cursor)
    assert sorted(n['recipient_name'] for n in notices) == ['Luz', 'Michael']
    assert all(n['source_key'] == f"{KIND}:{done.json()['shipment_id']}" and ': 1 case' in n['body'] for n in notices)
    assert ship_short.recover(main, db_cursor) == 0 and len(told(db_cursor)) == 2


def test_a_shipment_voided_before_its_notice_could_be_written_gets_no_late_notice(client, db_cursor, all_on, order, shipping, key, monkeypatch):
    """Review round 1, finding 3: recovery never says "was shipped" for a shipment that no longer stands."""
    add(client, order, 3)
    confirm(client, order)
    real = ship_short.person_notices.notify
    monkeypatch.setattr(ship_short.person_notices, 'notify', lambda *a, **k: [] if k.get('kind') == KIND else real(*a, **k))
    done = record(client, prep(client, order, shipping, key), key)
    assert done.status_code == 200 and done.json()[FACT] and told(db_cursor) == []
    monkeypatch.setattr(ship_short.person_notices, 'notify', real)
    db_cursor.execute('SELECT transaction_id FROM shipment_lines WHERE shipment_id=%s', (done.json()['shipment_id'],))
    review = client.post(f"/void/{db_cursor.fetchone()['transaction_id']}/prepare", json={'reason': 'TEST wrong truck'}, headers=headers(key))
    assert review.status_code == 200 and commit(client, review.json(), key).status_code == 200
    assert client.get('/sales/orders', headers=named('Luz')).status_code == 200   # the orders list is opened
    assert told(db_cursor) == [] and ship_short.recover(main, db_cursor) == 0
    assert ready_short.door_reminders(db_cursor, None) == [] and told(db_cursor) == []


def test_recovery_writes_at_most_once_for_each_shipment(client, db_cursor, all_on, order, shipping, key, monkeypatch):
    add(client, order, 3)
    confirm(client, order)
    real = ship_short.person_notices.notify
    monkeypatch.setattr(ship_short.person_notices, 'notify', lambda *a, **k: [] if k.get('kind') == KIND else real(*a, **k))
    done = record(client, prep(client, order, shipping, key), key)
    assert done.status_code == 200 and told(db_cursor) == []
    monkeypatch.setattr(ship_short.person_notices, 'notify', real)
    for _ in range(2):                                                       # the orders list read twice
        assert client.get('/sales/orders', headers=named('Luz')).status_code == 200
        assert sorted(n['recipient_name'] for n in told(db_cursor)) == ['Luz', 'Michael']
    # The weekday job and the list back to back, either way round: nothing more.
    assert ready_short.door_reminders(db_cursor, None) == []
    assert client.get('/sales/orders', headers=named('Luz')).status_code == 200
    assert ready_short.door_reminders(db_cursor, None) == [] and ship_short.recover(main, db_cursor) == 0
    assert len(told(db_cursor)) == 2
    # And when the job comes first for another shipment: one pair, then the list adds nothing.
    db_cursor.execute('DELETE FROM notices WHERE kind=%s', (KIND,))
    assert ready_short.door_reminders(db_cursor, None) == [] and len(told(db_cursor)) == 2
    assert client.get('/sales/orders', headers=named('Luz')).status_code == 200 and len(told(db_cursor)) == 2


def test_the_draft_and_record_give_the_same_answer_for_the_same_state(client, db_cursor, all_on, shipping, key):
    """Prepare always answers 200: a refusal is in the draft's `blockers` with `can_commit` false. Whatever the
    draft says about this rule, Record of that draft says the same while nothing changed in between."""
    def agree(order, lb, refused):
        draft = prep(client, order, shipping, key, lb)
        assert (CODE in codes(draft)) is refused and (draft['can_commit'] is False if refused else CODE not in codes(draft, 'warnings'))
        before = shipments(db_cursor, order)
        answer = record(client, draft, key)
        if refused:
            assert answer.status_code == 409 and answer.json()['detail']['error_code'] == CODE
            assert [b['code'] for b in answer.json()['detail']['blockers']] == codes(draft)
            assert shipments(db_cursor, order) == before and ticket(db_cursor, draft)['status'] == 'prepared'
        else:
            assert answer.status_code == 200, answer.text
    short = make_order(client, db_cursor, shipping, key)
    add(client, short, 3)
    agree(short, 75, True)                                                   # short, not confirmed
    confirm(client, short)
    agree(short, 75, False)                                                  # confirmed (waiting for the office)
    again = make_order(client, db_cursor, shipping, key)
    add(client, again, 3)
    confirm(client, again)
    enter_again(client, again)
    agree(again, 75, True)                                                   # a confirmation that ended
    agree(make_order(client, db_cursor, shipping, key), 75, False)           # no pallets
    whole = make_order(client, db_cursor, shipping, key)
    add(client, whole, 4)
    agree(whole, 100, False)                                                 # the pallets match
    # One line in `validate` asks, with nothing that depends on whether it is the draft or Record.
    check = inspect.getsource(ship_tickets.validate)
    asked = next(line for line in check.splitlines() if 'ship_short.blocker(' in line)
    assert 'if lock' not in asked and 'lock=' not in asked and check.count('ship_short.blocker(') == 1
    assert check.index('ship_short.blocker(') < check.index('if refused and lock:') < check.index('blockers.extend(refused)')


def test_a_record_refused_as_a_changed_plan_rejects_the_ticket_and_tells_nobody(client, db_cursor, papers, notices_on, shipping, key):
    """With issue 497 (pull request 498): Record posts inside a savepoint, finds the posting differs from the
    draft and undoes it. For an order that waits for the office nothing of this rule survives that: no notice,
    no fact, nothing for recovery, and the ticket is rejected (only this rule's own refusal keeps a draft)."""
    from tests.test_ship_posts_the_draft import issue, refused_as_changed, request
    from tests.test_ship_pallet_lots import prep_lines
    db_cursor.execute(UP_131.read_text())
    w = issue(client, db_cursor, shipping, key)                              # 100 lb on the pallets of a 150 lb order, confirmed
    assert look(client, w['order'])['short_waiting'] is True and ship_short.waiting(db_cursor, w['order']['id'])
    draft = prep_lines(client, w['order'], shipping, key, request(w, 'a'), [w['new'], w['old']]).json()
    assert draft['blockers'] == [] and draft['can_commit'] is True
    assert refused_as_changed(record(client, draft, key))
    row = ticket(db_cursor, draft)
    assert row['status'] == 'rejected' and row['response'] is None
    assert shipments(db_cursor, w['order']) == 0 and told(db_cursor) == []
    assert client.get('/sales/orders', headers=named('Luz')).status_code == 200
    assert ship_short.recover(main, db_cursor) == 0 and ready_short.door_reminders(db_cursor, None) == [] and told(db_cursor) == []
    assert look(client, w['order'])['short_waiting'] is True                 # still waiting: nothing left
    # A draft FL can post as shown is recorded, and that shipment is the one Luz and Michael are told about.
    fresh = prep_lines(client, w['order'], shipping, key, request(w, ''), [w['new'], w['old']]).json()
    done = record(client, fresh, key)
    assert done.status_code == 200, done.text
    assert {n['source_key'] for n in told(db_cursor)} == {f"{KIND}:{done.json()['shipment_id']}"} and len(told(db_cursor)) == 2
    source = inspect.getsource(ship_tickets.commit)
    assert source.index("'SHIP_PLAN_CHANGED'") < source.index('ship_short.shipped(') < source.index('ROLLBACK TO SAVEPOINT ticket_post')


def test_one_place_decides_and_ship_asks_it():
    check, record_ = inspect.getsource(ship_tickets.validate), inspect.getsource(ship_tickets.commit)
    assert "ship_short.blocker(cur,order['id'],not_as_pallets)" in check and "ship_short.waiting(cur,order['id']) if order and lock else None" in check
    assert "ship_short.shipped(api,cur,ctx['short_waiting'],result," in record_ and 'ship_short.CODE' in record_
    assert record_.index('ready_from_pallets.after_shipment') < record_.index('ship_short.shipped')
    rule = inspect.getsource(ship_short.blocker)
    assert 'pallet_entry.compare(' in rule and 'pallet_entry._confirmation(' in rule and 'ready_from_pallets.active(' in rule
    assert 'ready_short.print_locked(' in inspect.getsource(ship_short.waiting)
    assert 'ship_short.blocker(cur, order_id, not_as_pallets)' in inspect.getsource(main._ship_order_commit_core)
    assert (ship_short.REFUSED_EN, ship_short.REFUSED_ES, ship_short.CODE, ship_short.KIND) == (EN, ES, CODE, KIND)
    assert 'ship_short.recover(None, cur)' in inspect.getsource(ready_short.door_reminders)
