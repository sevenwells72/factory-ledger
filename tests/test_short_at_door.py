"""A pallet taken out at the door (owner's decision of 2026-12-18, issue 419).

When the papers of the load were already printed and the order then goes out short, Arturo corrects the
pallet entry, confirms, reprints and ships at once: nothing waits for the office. Luz and Michael get one
notice afterwards, and the part left behind becomes its own open order (migration 124, already live).
The office's "Ship as it is" step (card B65) stays for an order known to be short before its papers are
printed. `ready_short.at_door` is the one rule; everything else asks it."""
import inspect
import json
from pathlib import Path

import pytest

import bill_of_lading
import main
import order_notices
import order_status
import pallet_entry
import ready_short
from tests.test_actor_attribution import client, actors  # noqa: F401  (fixtures)
from tests.test_bill_of_lading import bill, detail, printed, prints, slip
from tests.test_pallet_entry import add, code, confirm, key, look, make_order, on, order, remove  # noqa: F401
from tests.test_person_notices import notices_on, rows  # noqa: F401
from tests.test_ready_check import named, ship
from tests.test_ready_short_approval import UP as UP_131, approve
from tests.test_reprint_papers import enforce, papers, prepare, print_both, record, states  # noqa: F401
from tests.test_ship_tickets import ship_body, shipping, storage  # noqa: F401
from tests.test_trusted_browsers import migrated, people  # noqa: F401
from tests.test_write_tickets import commit, headers  # noqa: F401

pytestmark = pytest.mark.db
ROOT = Path(__file__).resolve().parents[1]
SLIP, BILL = 'packing_slip', 'bill_of_lading'
DOOR_EN = 'Going out short, corrected at the door. No office step is needed.'


@pytest.fixture
def office(db_cursor, papers):
    """125, 130, 131 and 133: pallets, Ready from them, the office step and the print records."""
    db_cursor.execute(UP_131.read_text())


@pytest.fixture
def all_on(db_cursor, enforce, notices_on):
    """Everything: also 134 (Ship waits for a reprint), notices (109) and the short-shipment rule (124)."""
    db_cursor.execute(UP_131.read_text())
    db_cursor.execute((ROOT / 'migrations/124_ship_balances.sql').read_text())


def take_one_out(client, order, cases=3):
    """At the door: the pallet line is removed and entered again with fewer cases."""
    entry = look(client, order)['pallets'][0]['lines'][0]['id']
    assert remove(client, order, entry).status_code == 201
    assert add(client, order, cases).status_code == 201


def the_order(cur, order_id):
    cur.execute('SELECT state, state_reason, status FROM sales_orders WHERE id=%s', (order_id,))
    return cur.fetchone()


def test_the_door_case_from_printed_papers_to_a_short_shipment_and_a_balance_order(client, db_cursor, all_on, order, shipping, key):
    assert add(client, order, 4).json()['ready_source'] == 'pallets'          # the whole order is on the pallet: Ready
    print_both(client, order)                                                 # the papers are printed, the truck is at the door
    take_one_out(client, order)
    waiting = look(client, order)
    assert (waiting['status'], waiting['ready_source'], waiting['short_at_door']) == ('short', None, False)   # not confirmed yet
    assert states(waiting) == {SLIP: 'changed', BILL: 'changed'}
    done = confirm(client, order, note='One pallet stays, damaged')
    assert done.status_code == 201, done.text
    page = done.json()
    # Arturo's confirmation is enough: Ready short, nothing waits, nothing is locked, no choice is offered to anyone.
    assert (page['ready_source'], page['short_waiting'], page['short_at_door'], page['short_approval']) == ('pallets_short', False, True, None)
    assert page['papers_prompt'] is True and page['papers_enforced'] is True and states(page) == {SLIP: 'changed', BILL: 'changed'}
    for who in ('Luz', 'Michael', 'Arturo'):
        seen = look(client, order, who)
        assert (seen['can_approve_short'], seen['short_waiting'], seen['short_at_door']) == (False, False, True)
    shown = detail(client, order)
    assert (shown['short_waiting'], shown['short_at_door'], shown['short_approval']) == (False, True, None)
    listed = [o for o in client.get('/sales/orders', headers=named('Luz')).json()['orders'] if o['order_id'] == order['id']][0]
    assert (listed['short_waiting'], listed['short_at_door']) == (False, True)
    # Card B27: the one status reads plain "Ready short" on every answer: never "waiting for the office" or "ship as it is".
    plain = {'code': 'ready_short', 'en': 'Ready short', 'es': 'Listo, incompleto'}
    assert page['order_status'] == shown['order_status'] == listed['order_status'] == plain
    assert order_status.read(main, db_cursor, order['id']) == plain           # read by id alone (the duplicate panel)
    assert ready_short.print_rule(db_cursor, order['id']) == (False, None) and ready_short.print_locked(db_cursor, order['id']) is False
    refused = approve(client, order)
    assert refused.status_code == 409 and code(refused) == 'SHIP_AS_IS_NOT_NEEDED'
    db_cursor.execute('SELECT count(*) AS n FROM order_short_approvals WHERE sales_order_id=%s', (order['id'],))
    assert db_cursor.fetchone()['n'] == 0

    # The notice afterwards: one to Luz and one to Michael, once, in both languages. No "waiting for your choice".
    told = rows(db_cursor, kind='order_short_at_door')
    assert sorted(n['recipient_name'] for n in told) == ['Luz', 'Michael']
    number = look(client, order)['order']['order_number']
    for n in told:
        assert n['subject'] == f'Order {number} goes out short: corrected at the door'
        assert n['subject_es'] == f'El pedido {number} sale incompleto: corregido en la puerta'
        assert 'Arturo confirmed it on ' in n['body'] and 'after correcting the pallets at the door.' in n['body']
        assert ('The papers were already printed, so nothing waits for the office. Arturo reprints and ships. '
                'The part left behind becomes its own open order when the shipment is recorded.') in n['body']
        assert 'Note: One pallet stays, damaged' in n['body'] and 'Missing on the pallets:' in n['body'] and ': 1 case' in n['body']
        assert ('Los papeles ya estaban impresos, así que nada espera a la oficina. Arturo imprime de nuevo y envía. '
                'La parte que se queda se convierte en su propio pedido abierto cuando se registra el envío.') in n['body_es']
        assert 'Falta en las tarimas:' in n['body_es'] and 'Ship as it is' not in n['body'] and 'until you choose' not in n['body']
        assert n['link'] == order_notices.order_link(order['id'])
    ready_told = rows(db_cursor, kind='order_ready')
    assert len(ready_told) == 1 and 'match the order' in ready_told[0]['body']   # only the first, whole Ready; none for the short one
    assert rows(db_cursor, kind='order_short_approved') == []
    # Looked at again, saved again, the confirmation sent again: still one notice each.
    look(client, order, 'Luz'); detail(client, order); client.get('/sales/orders', headers=named('Luz'))
    assert len(rows(db_cursor, kind='order_short_at_door')) == 2

    # With 134 Ship waits only for the reprint.
    draft = prepare(client, order, shipping, key, 75)
    assert [b['code'] for b in draft['blockers']] == ['PAPERS_CHANGED'] and draft['blockers'][0]['papers'] == [SLIP, BILL]
    assert record(client, draft, key).status_code == 409
    assert printed(slip(client, order, headers=named('Arturo')))              # prints are open: no office step
    assert printed(bill(client, order))
    after = look(client, order)
    assert states(after) == {SLIP: 'current', BILL: 'current'} and after['papers_prompt'] is False
    shipped = record(client, draft, key)
    assert shipped.status_code == 200, shipped.text
    # The short-shipment rule that is live (migration 124): the order closes short and the rest is its own open order.
    balance = shipped.json()['balance_order']['id']
    assert the_order(db_cursor, order['id'])['state'] == 'closed'
    rest = the_order(db_cursor, balance)
    assert rest['state'] == 'open' and rest['status'] == 'confirmed'
    db_cursor.execute("SELECT COALESCE(sum(quantity_lb), 0) AS lb FROM sales_order_lines WHERE sales_order_id=%s AND product_id=%s", (balance, order['food']))
    assert float(db_cursor.fetchone()['lb']) == 25
    assert len(rows(db_cursor, kind='order_short_at_door')) == 2


def test_known_short_before_any_paper_is_printed_waits_for_the_office_as_before(client, db_cursor, all_on, order, shipping, key):
    add(client, order, 3)
    page = confirm(client, order).json()                                      # confirmed before any print
    assert (page['ready_source'], page['short_waiting'], page['short_at_door']) == ('pallets_short', True, False)
    assert look(client, order, 'Luz')['can_approve_short'] is True
    assert slip(client, order, headers=named('Arturo')).status_code == 409 and code(bill(client, order)) == 'PRINT_LOCKED'
    [told] = rows(db_cursor, kind='order_ready')
    assert 'Nothing can be printed until you choose "Ship as it is"' in told['body'] and rows(db_cursor, kind='order_short_at_door') == []
    assert approve(client, order).status_code == 201
    assert printed(slip(client, order, headers=named('Arturo'))) and printed(bill(client, order))
    # After the office chose and the papers were printed, a second pallet is taken out at the door: the door case.
    take_one_out(client, order, cases=2)
    again = confirm(client, order).json()
    assert (again['short_waiting'], again['short_at_door'], again['short_approval']) == (False, True, None)
    assert sorted(n['recipient_name'] for n in rows(db_cursor, kind='order_short_at_door')) == ['Luz', 'Michael']
    assert printed(slip(client, order, headers=named('Arturo')))


def test_a_second_correction_at_the_door_is_the_door_case_again_with_its_own_notice(client, db_cursor, all_on, order, shipping, key):
    add(client, order, 4)
    print_both(client, order)
    take_one_out(client, order)
    assert confirm(client, order).json()['short_at_door'] is True
    print_both(client, order)                                                 # reprinted for three cases
    take_one_out(client, order, cases=2)                                      # and one more comes off
    again = confirm(client, order).json()
    assert (again['short_waiting'], again['short_at_door']) == (False, True)
    assert len(rows(db_cursor, kind='order_short_at_door')) == 4              # one for each confirmation and person


def test_a_packing_slip_printed_for_a_ready_load_counts_like_a_bill_of_lading(client, db_cursor, all_on, order, shipping, key):
    """Owner, 2026-12-18, issue 429: "A packing slip printed after the order became Ready counts as 'the papers
    were printed', the same as a bill of lading." A pickup: only the slip is printed, never a bill."""
    assert add(client, order, 4).json()['ready_source'] == 'pallets'          # Ready: the pallets match the order
    assert printed(slip(client, order, headers=named('Luz')))                 # whoever printed it, for whatever reason
    assert slip_load(db_cursor, order)['covered'] == 'complete'
    assert [(p['product_id'], p['unit'], float(p['ordered']), float(p['on_pallets'])) for p in slip_load(db_cursor, order)['products']] == [(order['food'], 'cases', 4.0, 4.0)]
    take_one_out(client, order)
    page = confirm(client, order, note='One case stays').json()
    assert (page['ready_source'], page['short_waiting'], page['short_at_door'], page['short_approval']) == ('pallets_short', False, True, None)
    assert page['order_status']['code'] == 'ready_short'
    # No office step: nobody is offered a choice, the choice is refused, nothing is locked.
    assert look(client, order, 'Luz')['can_approve_short'] is False and code(approve(client, order)) == 'SHIP_AS_IS_NOT_NEEDED'
    assert ready_short.print_locked(db_cursor, order['id']) is False
    # The notice afterwards, once, to Luz and Michael; never the "waiting for your choice" notice.
    told = rows(db_cursor, kind='order_short_at_door')
    assert sorted(n['recipient_name'] for n in told) == ['Luz', 'Michael']
    assert all('The papers were already printed, so nothing waits for the office.' in n['body'] and 'Note: One case stays' in n['body'] for n in told)
    assert len(rows(db_cursor, kind='order_ready')) == 1 and rows(db_cursor, kind='order_short_approved') == []
    look(client, order, 'Luz'); detail(client, order); client.get('/sales/orders', headers=named('Luz'))
    assert len(rows(db_cursor, kind='order_short_at_door')) == 2
    # With 134 on Ship is refused only until the reprint: the slip is the one paper that was printed.
    assert states(look(client, order)) == {SLIP: 'changed', BILL: 'never'}
    draft = prepare(client, order, shipping, key, 75)
    assert [b['code'] for b in draft['blockers']] == ['PAPERS_CHANGED'] and draft['blockers'][0]['papers'] == [SLIP]
    assert record(client, draft, key).status_code == 409
    assert printed(slip(client, order, headers=named('Arturo')))              # the reprint is open, with no office step
    assert slip_load(db_cursor, order)['covered'] == 'door'                   # the reprinted slip is itself a paper of a load ready to go
    assert states(look(client, order))[SLIP] == 'current'
    # A second correction at the door, after the reprint, is again the door case.
    take_one_out(client, order, cases=2)
    again = confirm(client, order).json()
    assert (again['short_waiting'], again['short_at_door']) == (False, True)
    assert printed(slip(client, order, headers=named('Arturo')))
    shipped = record(client, prepare(client, order, shipping, key, 50), key)
    assert shipped.status_code == 200, shipped.text
    assert the_order(db_cursor, order['id'])['state'] == 'closed' and shipped.json()['balance_order']['id']
    db_cursor.execute('SELECT count(*) AS n FROM order_short_approvals')
    assert db_cursor.fetchone()['n'] == 0


def slip_load(cur, order):
    """The load fact of the order's newest packing slip record."""
    cur.execute("SELECT load FROM order_paper_prints WHERE sales_order_id=%s AND document='packing_slip' ORDER BY id DESC LIMIT 1", (order['id'],))
    return cur.fetchone()['load']


def test_a_slip_printed_while_the_order_was_not_ready_never_counts(client, db_cursor, all_on, order):
    add(client, order, 3)                                                     # three of four: not Ready, not confirmed
    assert printed(slip(client, order, headers=named('Arturo')))              # days before the order became Ready
    assert slip_load(db_cursor, order)['covered'] is None
    assert add(client, order, 1, pallet_number=2).json()['ready_source'] == 'pallets'   # then the order becomes Ready; nothing is printed
    off = look(client, order)['pallets'][1]['lines'][0]['id']
    assert remove(client, order, off).status_code == 201                      # and a pallet comes off
    page = confirm(client, order).json()
    assert (page['short_waiting'], page['short_at_door']) == (True, False)    # no paper of a Ready load: the office step
    assert slip(client, order, headers=named('Arturo')).status_code == 409 and look(client, order, 'Luz')['can_approve_short'] is True
    assert rows(db_cursor, kind='order_short_at_door') == []


def test_a_slip_printed_for_a_short_unconfirmed_load_is_no_way_around_the_office(client, db_cursor, all_on, order):
    """The reviewer's old example with a slip instead of a bill: three of four cases entered, the slip printed
    before confirming, the entry removed and the same three cases entered again, then confirmed."""
    add(client, order, 3)
    assert printed(slip(client, order, headers=named('Arturo')))
    assert slip_load(db_cursor, order)['covered'] is None
    take_one_out(client, order, cases=3)                                      # a new entry id, the same three cases
    page = confirm(client, order).json()
    assert (page['short_waiting'], page['short_at_door']) == (True, False)
    assert slip(client, order, headers=named('Arturo')).status_code == 409 and look(client, order, 'Luz')['can_approve_short'] is True
    take_one_out(client, order, cases=2)                                      # nor with fewer cases afterwards
    assert confirm(client, order).json()['short_at_door'] is False
    assert rows(db_cursor, kind='order_short_at_door') == []


def test_removing_and_entering_the_same_pallets_again_after_a_slip_is_not_a_correction(client, db_cursor, all_on, order):
    add(client, order, 4)
    assert printed(slip(client, order, headers=named('Arturo')))
    take_one_out(client, order, cases=4)                                      # the same four cases under a new entry: nothing went down
    page = look(client, order)
    assert (page['status'], page['short_at_door'], page['short_waiting']) == ('matches', False, False)
    db_cursor.execute('SELECT count(*) AS n FROM order_pallet_confirmations WHERE sales_order_id=%s', (order['id'],))
    assert db_cursor.fetchone()['n'] == 0 and rows(db_cursor, kind='order_short_at_door') == []


def test_a_slip_from_before_a_shipment_that_stands_and_the_slip_of_one_shipment_never_count(client, db_cursor, office, order, shipping, key):
    add(client, order, 2)
    add(client, order, 2, pallet_number=2)
    assert printed(slip(client, order, headers=named('Arturo')))              # the whole order, four cases
    receipt = ship(client, order, shipping, key, 25)                          # one case leaves on that slip
    entry = look(client, order)['pallets'][-1]['lines'][0]['id']
    assert remove(client, order, entry).status_code == 201                    # then more comes off, with no new paper
    page = confirm(client, order).json()
    assert (page['status'], page['short_waiting'], page['short_at_door']) == ('short', True, False)
    # The signed slip of the shipment that left prints (its own shipment only) and leaves no record: no evidence.
    before = len(prints(db_cursor, order, SLIP))
    link = main.ship_tickets.signed_packing_path(order['id'], receipt['receipt_number'])[0]
    assert printed(client.get(link))
    assert len(prints(db_cursor, order, SLIP)) == before and look(client, order)['short_at_door'] is False


def test_a_slip_and_a_bill_both_printed_is_the_door_case_as_before_and_a_record_without_the_fact_is_no_evidence(client, db_cursor, all_on, order):
    add(client, order, 4)
    print_both(client, order)
    db_cursor.execute("SELECT document, load->>'covered' AS covered FROM order_paper_prints WHERE sales_order_id=%s ORDER BY document", (order['id'],))
    assert [tuple(r.values()) for r in db_cursor.fetchall()] == [(BILL, 'complete'), (SLIP, 'complete')]
    take_one_out(client, order)
    assert confirm(client, order).json()['short_at_door'] is True
    # Records from before the fact was kept (no `load`) never count, slip or bill.
    db_cursor.execute('ALTER TABLE order_paper_prints DISABLE TRIGGER USER')
    db_cursor.execute('UPDATE order_paper_prints SET load=NULL WHERE sales_order_id=%s', (order['id'],))
    db_cursor.execute('ALTER TABLE order_paper_prints ENABLE TRIGGER USER')
    db_cursor.execute('SELECT id FROM order_pallet_confirmations WHERE sales_order_id=%s ORDER BY id DESC LIMIT 1', (order['id'],))
    assert ready_short.at_door(db_cursor, order['id'], db_cursor.fetchone()['id']) is False
    # One function decides, for both papers.
    source = inspect.getsource(ready_short.at_door)
    assert "r.document IN ('bill_of_lading', 'packing_slip')" in source and '_went_down' in source
    assert 'load=slip_load(cur, order_id, pallet_version)' in inspect.getsource(bill_of_lading.record_slip)
    assert 'ready_short.load_fact(cur, order_id, status, snapshot)' in inspect.getsource(bill_of_lading.slip_load)


def test_a_paper_on_record_from_after_the_confirmation_does_not_count(client, db_cursor, all_on, order):
    add(client, order, 3)
    page = confirm(client, order).json()                                      # known short before any paper
    assert (page['short_waiting'], page['short_at_door']) == (True, False)
    db_cursor.execute('SELECT id, confirmed_by_actor_id FROM order_pallet_confirmations WHERE sales_order_id=%s ORDER BY id DESC LIMIT 1', (order['id'],))
    confirmation = db_cursor.fetchone()
    for document in (BILL, SLIP):                                             # a paper of a complete load, printed afterwards
        db_cursor.execute("""INSERT INTO order_paper_prints(sales_order_id, document, version, pallet_version, order_fingerprint, carrier, copies,
                                                             printed_by_actor_id, client_request_id, load)
                             VALUES (%s, %s, 1, 'another-load', 'mark-0001', %s, 1, %s, %s, %s::jsonb)""",
                          (order['id'], document, 'Fast Freight' if document == BILL else None, confirmation['confirmed_by_actor_id'], 'later-' + document,
                           json.dumps({'covered': 'complete', 'products': [{'product_id': order['food'], 'unit': 'cases', 'ordered': 4, 'on_pallets': 4}]})))
    assert ready_short.at_door(db_cursor, order['id'], confirmation['id']) is False


def test_a_bill_printed_for_the_very_load_that_is_then_confirmed_short_is_no_door_case(client, db_cursor, all_on, order):
    add(client, order, 3)                                                     # short, not confirmed: prints are open
    assert printed(bill(client, order))                                       # printing first is no way around the office
    page = confirm(client, order).json()
    assert (page['short_waiting'], page['short_at_door']) == (True, False)
    assert code(bill(client, order)) == 'PRINT_LOCKED'


def test_a_bill_from_before_the_last_shipment_does_not_count(client, db_cursor, office, order, shipping, key):
    add(client, order, 2)
    add(client, order, 2, pallet_number=2)
    assert printed(bill(client, order))                                       # the whole order, four cases
    assert ship(client, order, shipping, key, 25)                             # one case leaves on that bill
    assert look(client, order)['status'] == 'matches'                         # three to ship, three on the floor
    entry = look(client, order)['pallets'][-1]['lines'][0]['id']
    assert remove(client, order, entry).status_code == 201                    # then more comes off, with no new bill printed
    page = confirm(client, order).json()
    # The only bill on record was the paper of the load that left: no door case, the office step as before.
    assert (page['status'], page['short_waiting'], page['short_at_door']) == ('short', True, False)
    # A new bill for what is on the floor now, approved by the office; a further correction is the door case.
    assert approve(client, order).status_code == 201 and printed(bill(client, order))
    db_cursor.execute("SELECT load FROM order_paper_prints WHERE sales_order_id=%s ORDER BY id DESC LIMIT 1", (order['id'],))
    assert db_cursor.fetchone()['load']['covered'] == 'approved'
    # A confirmation of another order, or none: never.
    db_cursor.execute('SELECT id FROM order_pallet_confirmations WHERE sales_order_id=%s ORDER BY id DESC LIMIT 1', (order['id'],))
    confirmation = db_cursor.fetchone()['id']
    assert ready_short.at_door(db_cursor, order['id'] + 100000, confirmation) is False
    assert ready_short.at_door(db_cursor, order['id'], 0) is False


def test_printing_before_confirming_and_entering_the_same_pallets_again_is_no_way_around_the_office(client, db_cursor, all_on, order):
    """The reviewer's example: four cases ordered, three entered, the bill printed before confirming, the entry
    removed and the same three cases entered again, then confirmed. The shortage existed before printing."""
    add(client, order, 3)
    assert printed(bill(client, order))
    db_cursor.execute('SELECT load FROM order_paper_prints WHERE sales_order_id=%s', (order['id'],))
    assert db_cursor.fetchone()['load']['covered'] is None                    # short and not confirmed: evidence of nothing
    take_one_out(client, order, cases=3)                                      # new entry id, same three cases
    page = confirm(client, order).json()
    assert (page['short_waiting'], page['short_at_door']) == (True, False)
    assert slip(client, order, headers=named('Arturo')).status_code == 409 and look(client, order, 'Luz')['can_approve_short'] is True
    assert rows(db_cursor, kind='order_short_at_door') == []
    # Nor with fewer cases afterwards: that bill never covered a load that was ready to go.
    take_one_out(client, order, cases=2)
    again = confirm(client, order).json()
    assert (again['short_waiting'], again['short_at_door']) == (True, False)


def test_what_the_bill_keeps_of_its_load(client, db_cursor, all_on, order):
    add(client, order, 4)
    assert printed(bill(client, order))
    db_cursor.execute('SELECT load FROM order_paper_prints WHERE sales_order_id=%s ORDER BY id DESC LIMIT 1', (order['id'],))
    load = db_cursor.fetchone()['load']
    assert load['covered'] == 'complete'
    assert [(p['product_id'], p['unit'], float(p['ordered']), float(p['on_pallets'])) for p in load['products']] == [(order['food'], 'cases', 4.0, 4.0)]
    take_one_out(client, order)
    assert confirm(client, order).json()['short_at_door'] is True
    assert printed(bill(client, order))                                       # the reprint of the door case
    db_cursor.execute('SELECT load FROM order_paper_prints WHERE sales_order_id=%s ORDER BY id DESC LIMIT 1', (order['id'],))
    assert db_cursor.fetchone()['load']['covered'] == 'door'
    assert printed(slip(client, order, headers=named('Arturo')))
    assert slip_load(db_cursor, order)['covered'] == 'door'                   # the packing slip keeps the same fact (issue 429)


def test_an_order_made_larger_after_printing_is_the_offices_to_decide(client, db_cursor, all_on, order, key):
    from tests.test_ready_from_pallets import set_cases
    add(client, order, 4)
    assert printed(bill(client, order))
    set_cases(client, order, key, 5)                                          # the office adds a case: 4 on the pallets, 5 ordered
    page = confirm(client, order).json()
    assert (page['status'], page['short_waiting'], page['short_at_door']) == ('short', True, False)   # nothing came off the load
    # Also when a pallet comes off as well: part of that shortage is the office's own change.
    take_one_out(client, order)
    again = confirm(client, order).json()
    assert (again['short_waiting'], again['short_at_door']) == (True, False)


def test_an_order_made_smaller_after_printing_then_a_pallet_off_is_the_door_case(client, db_cursor, all_on, order, key):
    from tests.test_ready_from_pallets import set_cases
    add(client, order, 4)
    assert printed(bill(client, order))
    set_cases(client, order, key, 3)                                          # the office takes a case off the order
    assert look(client, order)['status'] == 'over'                            # four on the pallets: no shortage, nothing to decide
    take_one_out(client, order, cases=2)                                      # at the door two cases are loaded
    page = confirm(client, order).json()
    assert (page['status'], page['short_waiting'], page['short_at_door']) == ('short', False, True)


def test_a_print_record_without_the_fact_is_no_evidence_and_the_first_form_of_133_keeps_printing(client, db_cursor, all_on, order):
    db_cursor.execute('ALTER TABLE order_paper_prints DROP COLUMN load')      # a database that ran the first form of 133
    add(client, order, 4)
    assert printed(bill(client, order)) and len(prints(db_cursor, order)) == 1
    take_one_out(client, order)
    page = confirm(client, order).json()
    assert (page['short_waiting'], page['short_at_door']) == (True, False)    # no evidence: the office step, as before
    # The file run again adds the column, twice without harm; records from before it stay without the fact.
    up = (ROOT / 'migrations/133_shipping_papers.sql').read_text()
    db_cursor.execute(up)
    db_cursor.execute(up)
    db_cursor.execute('SELECT load FROM order_paper_prints WHERE sales_order_id=%s', (order['id'],))
    assert db_cursor.fetchone()['load'] is None
    assert look(client, order)['short_at_door'] is False


def test_a_door_notice_that_could_not_be_written_is_made_later_also_after_the_order_closed(client, db_cursor, all_on, order, shipping, key, monkeypatch):
    add(client, order, 4)
    print_both(client, order)
    take_one_out(client, order)
    real = ready_short.person_notices.notify

    def lost(*args, **kwargs):                                                # the write fails and is swallowed, as notify does
        return [] if kwargs.get('kind') == 'order_short_at_door' else real(*args, **kwargs)
    monkeypatch.setattr(ready_short.person_notices, 'notify', lost)
    page = confirm(client, order).json()
    assert (page['short_waiting'], page['short_at_door']) == (False, True)    # the confirmation stands, nothing waits
    assert rows(db_cursor, kind='order_short_at_door') == []
    assert len(rows(db_cursor, kind='order_ready')) == 1                      # and no "waiting for your choice" notice instead
    print_both(client, order)
    shipped = record(client, prepare(client, order, shipping, key, 75), key)
    assert shipped.status_code == 200 and the_order(db_cursor, order['id'])['state'] == 'closed'
    assert rows(db_cursor, kind='order_short_at_door') == []
    monkeypatch.setattr(ready_short.person_notices, 'notify', real)
    # The next read of the orders list writes it from the saved confirmation: one for Luz, one for Michael.
    assert client.get('/sales/orders', headers=named('Luz')).status_code == 200
    told = rows(db_cursor, kind='order_short_at_door')
    assert sorted(n['recipient_name'] for n in told) == ['Luz', 'Michael']
    assert all('Arturo confirmed it on ' in n['body'] and ': 1 case' in n['body'] and 'Falta en las tarimas:' in n['body_es'] for n in told)
    # Read again, and the weekday job: nothing more. Nothing else was written: no confirmation, no approval.
    client.get('/sales/orders', headers=named('Luz'))
    assert ready_short.door_reminders(db_cursor, None) == [] and ready_short.recover_door_notices(main, db_cursor) == 0
    assert len(rows(db_cursor, kind='order_short_at_door')) == 2 and len(rows(db_cursor, kind='order_ready')) == 1
    db_cursor.execute('SELECT (SELECT count(*) FROM order_pallet_confirmations WHERE sales_order_id=%s) AS k, (SELECT count(*) FROM order_short_approvals) AS v', (order['id'],))
    assert tuple(db_cursor.fetchone().values()) == (1, 0)


def test_the_weekday_job_writes_a_missing_door_notice_and_only_one_person_missing_gets_only_theirs(client, db_cursor, all_on, order, monkeypatch):
    add(client, order, 4)
    print_both(client, order)
    take_one_out(client, order)
    real = ready_short.person_notices.notify

    def only_luz(*args, **kwargs):
        if kwargs.get('kind') == 'order_short_at_door':
            kwargs = {**kwargs, 'to': ['Luz']}
        return real(*args, **kwargs)
    monkeypatch.setattr(ready_short.person_notices, 'notify', only_luz)
    assert confirm(client, order).json()['short_at_door'] is True
    assert [n['recipient_name'] for n in rows(db_cursor, kind='order_short_at_door')] == ['Luz']
    monkeypatch.setattr(ready_short.person_notices, 'notify', real)
    import scripts.notice_reminders as job
    assert job.DOOR_RULE == ('short_at_door', ready_short.door_reminders) and 'DOOR_RULE]' in inspect.getsource(job.main)
    assert ready_short.door_reminders(db_cursor, None) == []                  # the order is still open, the confirmation current
    assert sorted(n['recipient_name'] for n in rows(db_cursor, kind='order_short_at_door')) == ['Luz', 'Michael']
    # A confirmation the pallets have moved on from, with nothing shipped on it, gets no late notice.
    db_cursor.execute("DELETE FROM notices WHERE kind='order_short_at_door'")
    assert add(client, order, 1, pallet_number=2).json()['status'] == 'matches'
    assert ready_short.recover_door_notices(main, db_cursor) == 0 and rows(db_cursor, kind='order_short_at_door') == []


def test_without_133_there_is_no_door_case(client, db_cursor, on, order, notices_on):
    from tests.test_ready_from_pallets import UP as UP_130
    db_cursor.execute(UP_130.read_text())
    db_cursor.execute(UP_131.read_text())
    add(client, order, 4)
    take_one_out(client, order)
    page = confirm(client, order).json()
    assert (page['short_waiting'], page['short_at_door']) == (True, False)
    assert slip(client, order, headers=named('Arturo')).status_code == 409
    assert ready_short.PAPERS_MARKER == bill_of_lading.MARKER


def test_a_fault_reading_the_print_records_falls_back_to_the_office_step(client, db_cursor, office, order, monkeypatch):
    add(client, order, 4)
    assert printed(bill(client, order))
    take_one_out(client, order)
    assert confirm(client, order).json()['short_at_door'] is True
    monkeypatch.setattr(ready_short, '_went_down', lambda printed, confirmed: 1 / 0)
    db_cursor.execute('SELECT id FROM order_pallet_confirmations WHERE sales_order_id=%s ORDER BY id DESC LIMIT 1', (order['id'],))
    assert ready_short.at_door(db_cursor, order['id'], db_cursor.fetchone()['id']) is False
    db_cursor.execute('SELECT 1 AS ok')                                       # the transaction is whole
    assert db_cursor.fetchone()['ok'] == 1


def test_one_function_decides_and_everything_else_asks_it():
    source = inspect.getsource(ready_short)
    assert source.count('at_door(cur, order_id, confirmation[') == 1         # only `_case` asks the rule
    for asks in (ready_short.of_order, ready_short.for_page, ready_short.print_rule, ready_short.ready_notice, ready_short.tell_door):
        assert '_case(cur, ' in inspect.getsource(asks)
    assert '_case(cur, order_id, confirmation, approval)[1]' in inspect.getsource(ready_short.register_routes)
    assert 'print_rule(cur, order_id, signed_receipt)[0]' in inspect.getsource(ready_short.print_locked)
    # The reprint check, the paper prompt, the bill route and the slip route ask the print rule.
    assert 'ready_short.print_locked(cur, order_id)' in inspect.getsource(bill_of_lading.ship_blocker)
    assert 'ready_short.print_locked(cur, order_id)' in inspect.getsource(bill_of_lading.papers)
    assert 'ready_short.print_locked(cur, order_id)' in inspect.getsource(bill_of_lading.register_routes)
    assert 'ready_short.print_rule(' in inspect.getsource(main.generate_packing_slip)
    assert (ready_short.DOOR_EN, ready_short.DOOR_ES) == (DOOR_EN, 'Sale incompleto, corregido en la puerta. No hace falta ningún paso de la oficina.')
