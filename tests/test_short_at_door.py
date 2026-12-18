"""A pallet taken out at the door (owner's decision of 2026-12-18, issue 419).

When the papers of the load were already printed and the order then goes out short, Arturo corrects the
pallet entry, confirms, reprints and ships at once: nothing waits for the office. Luz and Michael get one
notice afterwards, and the part left behind becomes its own open order (migration 124, already live).
The office's "Ship as it is" step (card B65) stays for an order known to be short before its papers are
printed. `ready_short.at_door` is the one rule; everything else asks it."""
import inspect
from pathlib import Path

import pytest

import bill_of_lading
import main
import order_notices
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


def test_a_packing_slip_alone_never_makes_a_door_case(client, db_cursor, all_on, order):
    add(client, order, 4)
    assert printed(slip(client, order, headers=named('Luz')))                 # the office printed a slip early, for another reason
    take_one_out(client, order)
    page = confirm(client, order).json()
    assert (page['short_waiting'], page['short_at_door']) == (True, False)
    assert slip(client, order, headers=named('Arturo')).status_code == 409 and rows(db_cursor, kind='order_short_at_door') == []
    # A bill of lading on record from after the confirmation (of another load) does not count either.
    db_cursor.execute('SELECT id FROM order_pallet_confirmations WHERE sales_order_id=%s ORDER BY id DESC LIMIT 1', (order['id'],))
    confirmation = db_cursor.fetchone()['id']
    db_cursor.execute("""INSERT INTO order_paper_prints(sales_order_id, document, version, pallet_version, order_fingerprint, carrier, copies,
                                                         printed_by_actor_id, client_request_id)
                         SELECT sales_order_id, 'bill_of_lading', 1, 'another-load', order_fingerprint, 'Fast Freight', 2, printed_by_actor_id, 'later-bill-0001'
                         FROM order_paper_prints WHERE sales_order_id=%s LIMIT 1""", (order['id'],))
    assert ready_short.at_door(db_cursor, order['id'], confirmation) is False


def test_a_bill_printed_for_the_very_load_that_is_then_confirmed_short_is_no_door_case(client, db_cursor, all_on, order):
    add(client, order, 3)                                                     # short, not confirmed: prints are open
    assert printed(bill(client, order))                                       # printing first is no way around the office
    page = confirm(client, order).json()
    assert (page['short_waiting'], page['short_at_door']) == (True, False)
    assert code(bill(client, order)) == 'PRINT_LOCKED'


def test_a_bill_from_before_the_last_shipment_does_not_count(client, db_cursor, office, order, shipping, key):
    add(client, order, 4)
    assert printed(bill(client, order))
    # (A test runs in one transaction, whose shipments all carry its start time: the bill is put an hour back.)
    db_cursor.execute("""INSERT INTO order_paper_prints(sales_order_id, document, version, pallet_version, order_fingerprint, carrier, copies,
                                                         printed_by_actor_id, client_request_id, printed_at)
                         SELECT sales_order_id, document, 2, pallet_version, order_fingerprint, carrier, copies, printed_by_actor_id,
                                'earlier-bill-0001', now() - interval '1 hour'
                         FROM order_paper_prints WHERE sales_order_id=%s""", (order['id'],))
    take_one_out(client, order)
    assert confirm(client, order).json()['short_at_door'] is True
    db_cursor.execute('SELECT id FROM order_pallet_confirmations WHERE sales_order_id=%s ORDER BY id DESC LIMIT 1', (order['id'],))
    confirmation = db_cursor.fetchone()['id']
    assert ready_short.at_door(db_cursor, order['id'], confirmation) is True
    # The mark stored with the bill and the mark of the confirmed comparison are the same kind: here they differ.
    assert look(client, order)['version'] not in [row['pallet_version'] for row in prints(db_cursor, order)]
    # Only the earlier bill is left to count, and a shipment recorded after it stands: it was the paper of the load that left.
    db_cursor.execute("SELECT id FROM order_paper_prints WHERE sales_order_id=%s AND client_request_id <> 'earlier-bill-0001'", (order['id'],))
    later = db_cursor.fetchone()['id']
    db_cursor.execute('ALTER TABLE order_paper_prints DISABLE TRIGGER USER')
    db_cursor.execute('DELETE FROM order_paper_prints WHERE id=%s', (later,))
    db_cursor.execute('ALTER TABLE order_paper_prints ENABLE TRIGGER USER')
    assert ready_short.at_door(db_cursor, order['id'], confirmation) is True
    assert ship(client, order, shipping, key, 25)
    assert ready_short.at_door(db_cursor, order['id'], confirmation) is False
    # A confirmation of another order, or none: never.
    assert ready_short.at_door(db_cursor, order['id'] + 100000, confirmation) is False
    assert ready_short.at_door(db_cursor, order['id'], 0) is False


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
    monkeypatch.setattr(pallet_entry, '_version', lambda snapshot: 1 / 0)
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
