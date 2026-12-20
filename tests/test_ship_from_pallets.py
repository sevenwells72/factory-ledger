"""Ship follows the pallets (rehearsal finding of 2026-12-18, issue 419).

A pallet came off at the door, the short load was confirmed and both papers were printed again for one
5 lb case. Ship's "Fill all remaining quantities" still filled the order's 10 lb, Record took it, and FL
posted 10 lb with no balance order. Now, with pallets on the floor (migration 125):

* the order answer the Ship form reads says how much of each line is on the pallets (`on_pallets_lb`,
  `ship_from_pallets`), and the fill button fills that;
* a ticket whose quantities are not what is on the pallets says so: a blocker `SHIP_NOT_AS_PALLETS` with the
  shipment check on (134), refused again at Record; the same words as a warning without 134;
* an order with no pallet on the floor ships exactly as before. The office is never needed for any of it."""
import inspect
from pathlib import Path

import pytest

import main
import pallet_entry
import ship_tickets
from tests.test_actor_attribution import client, actors  # noqa: F401  (fixtures)
from tests.test_bill_of_lading import detail
from tests.test_order_tickets import create_order, line_rows
from tests.test_pallet_entry import add, confirm, key, look, make_order, on, remove  # noqa: F401
from tests.test_person_notices import notices_on  # noqa: F401
from tests.test_ready_short_approval import UP as UP_131
from tests.test_reprint_papers import enforce, papers, print_both, record, states  # noqa: F401
from tests.test_ship_tickets import ship_body, shipping, storage  # noqa: F401
from tests.test_trusted_browsers import migrated, people  # noqa: F401
from tests.test_write_tickets import headers

pytestmark = pytest.mark.db
ROOT = Path(__file__).resolve().parents[1]
CODE = 'SHIP_NOT_AS_PALLETS'
LEAD_EN, LEAD_ES = 'This ticket does not ship what is on the pallets.', 'Este envío no lleva lo que está en las tarimas.'
BLOCK_EN = ("Nothing is recorded until they agree. Either change the quantity on the Ship form to what is on the pallets and prepare again, "
            "or correct the pallets on the Pallets page, print the papers again and tap 'I corrected the pallets. Check again'. "
            "The office is not needed.")
BLOCK_ES = ("No se registra nada hasta que coincidan. Cambie la cantidad en el formulario de Enviar a lo que está en las tarimas y prepare de nuevo, "
            "o corrija las tarimas en la página de Tarimas, imprima los papeles de nuevo y toque 'Ya corregí las tarimas. Verificar otra vez'. "
            "No se necesita a la oficina.")
WARN_EN = ('Check before you record: change the quantity on the Ship form to what is on the pallets and prepare again, or correct '
           'the pallets on the Pallets page and print the papers again. The office is not needed.')
WARN_ES = ('Revise antes de registrar: cambie la cantidad en el formulario de Enviar a lo que está en las tarimas y prepare de '
           'nuevo, o corrija las tarimas en la página de Tarimas e imprima los papeles de nuevo. No se necesita a la oficina.')


@pytest.fixture
def all_on(db_cursor, enforce, notices_on):
    """125, 130, 133, 134, and the office step (131), notices (109) and the short-shipment rule (124)."""
    db_cursor.execute(UP_131.read_text())
    db_cursor.execute((ROOT / 'migrations/124_ship_balances.sql').read_text())


@pytest.fixture
def balances(db_cursor, papers):
    """125, 130 and 133 with the short-shipment rule (124); the shipment check (134) is off."""
    db_cursor.execute((ROOT / 'migrations/124_ship_balances.sql').read_text())


def stock(cur, product_id):
    cur.execute("""SELECT COALESCE(sum(tl.quantity_lb), 0) AS lb FROM transaction_lines tl
                   JOIN ledger_current_transactions t ON t.id = tl.transaction_id AND t.effective_status = 'posted'
                   WHERE tl.product_id = %s""", (product_id,))
    return float(cur.fetchone()['lb'])


@pytest.fixture
def five(client, db_cursor, shipping, key):
    """The rehearsal's order: two 5 lb cases of Granola, with 10 lb of it in stock."""
    food = shipping['products']['food']
    db_cursor.execute('UPDATE products SET case_size_lb=5 WHERE id=%s', (food,))
    db_cursor.execute("INSERT INTO transactions(type) VALUES('adjust') RETURNING id")
    db_cursor.execute('INSERT INTO transaction_lines(transaction_id,product_id,lot_id,quantity_lb) VALUES(%s,%s,%s,-1990)',
                      (db_cursor.fetchone()['id'], food, shipping['lot_id']))
    assert stock(db_cursor, food) == 10
    return make_order(client, db_cursor, shipping, key, cases=2)


@pytest.fixture
def order(client, db_cursor, shipping, key):
    return make_order(client, db_cursor, shipping, key)                       # four 25 lb cases


def prep(client, order, shipping, key, lb=None, lines=None, **extra):
    body = ship_body(shipping, lines=lines or [{'line_id': order['line']['id'], 'quantity_lb': lb}], **extra)
    r = client.post(f"/sales/orders/{order['id']}/ship/prepare", headers=headers(key), json=body)
    assert r.status_code == 200, r.text
    return r.json()


def name(cur, product_id):
    cur.execute('SELECT name FROM products WHERE id=%s', (product_id,))
    return cur.fetchone()['name']


def codes(draft, what='blockers'):
    return [b['code'] for b in draft[what]]


def flag(draft, what='blockers'):
    return next(b for b in draft[what] if b['code'] == CODE)


def food_line(view, order):
    return next(l for l in view['lines'] if l['line_id'] == order['line']['id'])


def shipments(cur, order):
    cur.execute('SELECT count(*) AS n FROM shipments WHERE sales_order_id=%s', (order['id'],))
    return cur.fetchone()['n']


def ticket_status(cur, draft):
    cur.execute('SELECT status FROM write_tickets WHERE id=%s', (draft['ticket_id'],))
    return cur.fetchone()['status']


def test_the_rehearsal_a_pallet_off_at_the_door_ships_what_is_on_the_pallets(client, db_cursor, all_on, five, shipping, key):
    granola = name(db_cursor, shipping['products']['food'])
    order, food = five, five['food']
    assert add(client, order, 1).status_code == 201
    assert add(client, order, 1, pallet_number=2).json()['ready_source'] == 'pallets'   # two 5 lb pallets: the whole order
    print_both(client, order)
    whole = detail(client, order)
    assert whole['ship_from_pallets'] is True and food_line(whole, order)['on_pallets_lb'] == 10
    off = look(client, order)['pallets'][1]['lines'][0]['id']
    assert remove(client, order, off, reason='Stays behind').status_code == 201   # one comes off at the door
    page = confirm(client, order).json()
    assert (page['short_waiting'], page['short_at_door']) == (False, True)    # the door case: no office step
    print_both(client, order)                                                 # both papers again: 1 pallet, 1 case, 5 lb
    assert states(look(client, order)) == {'packing_slip': 'current', 'bill_of_lading': 'current'}

    # The Ship form's answer: 10 lb left on the line, 5 lb of it on the pallets. The fill button fills 5.
    shown = detail(client, order)
    line = food_line(shown, order)
    assert shown['ship_from_pallets'] is True and (line['remaining_lb'], line['on_pallets_lb']) == (10, 5)
    assert all('on_pallets_lb' not in l for l in shown['lines'] if l['product_id'] == order['pallet'])   # the pallet charge: as before

    # A ticket for the whole remainder is not what the papers and the pallets say: a blocker, and Record refuses.
    wrong = prep(client, order, shipping, key, 10)
    assert codes(wrong) == [CODE] and wrong['can_commit'] is False
    said = flag(wrong)
    assert said['message'] == f'{LEAD_EN} {granola}: on the pallets 5 lb (1 case), on this ticket 10 lb (2 cases). {BLOCK_EN}'
    assert said['message_es'] == f'{LEAD_ES} {granola}: en las tarimas 5 lb (1 caja), en este envío 10 lb (2 cajas). {BLOCK_ES}'
    assert said['products'] == [{'product_id': food, 'product': granola, 'on_pallets_lb': 5.0, 'on_ticket_lb': 10.0}] and 'enforced' not in said
    refused = record(client, wrong, key)
    assert refused.status_code == 409 and refused.json()['detail']['error_code'] == CODE, refused.text
    assert (stock(db_cursor, food), shipments(db_cursor, order)) == (10, 0)   # nothing posted

    # The ticket for what is on the pallets records, with nobody from the office.
    right = prep(client, order, shipping, key, 5)
    assert codes(right) == [] and right['can_commit'] is True and CODE not in codes(right, 'warnings')
    done = record(client, right, key)
    assert done.status_code == 200, done.text
    receipt = done.json()
    # Together: the receipt posts 5 lb, the stock goes from 10 to 5, the order closes short, 5 lb is its own open order.
    db_cursor.execute("""SELECT sum(sl.quantity_lb) AS lb, sum(tl.quantity_lb) AS posted FROM shipments s
                         JOIN shipment_lines sl ON sl.shipment_id = s.id
                         JOIN transaction_lines tl ON tl.transaction_id = sl.transaction_id AND tl.product_id = %s
                         WHERE s.id = %s""", (food, receipt['shipment_id']))
    posted = db_cursor.fetchone()
    assert (float(posted['lb']), float(posted['posted'])) == (5, -5)
    assert stock(db_cursor, food) == 5
    db_cursor.execute('SELECT quantity_shipped_lb FROM sales_order_lines WHERE id=%s', (order['line']['id'],))
    assert float(db_cursor.fetchone()['quantity_shipped_lb']) == 5
    db_cursor.execute('SELECT state FROM sales_orders WHERE id=%s', (order['id'],))
    assert db_cursor.fetchone()['state'] == 'closed'
    balance = receipt['balance_order']['id']
    db_cursor.execute('SELECT state, status FROM sales_orders WHERE id=%s', (balance,))
    assert tuple(db_cursor.fetchone().values()) == ('open', 'confirmed')
    db_cursor.execute('SELECT sum(quantity_lb) AS lb FROM sales_order_lines WHERE sales_order_id=%s AND product_id=%s', (balance, food))
    assert float(db_cursor.fetchone()['lb']) == 5
    db_cursor.execute('SELECT count(*) AS n FROM order_short_approvals')
    assert db_cursor.fetchone()['n'] == 0                                     # the office chose nothing


def test_without_the_shipment_check_the_same_words_are_a_warning_and_record_goes_on(client, db_cursor, balances, five, shipping, key):
    granola = name(db_cursor, shipping['products']['food'])
    order, food = five, five['food']
    add(client, order, 1)
    assert food_line(detail(client, order), order)['on_pallets_lb'] == 5      # the fill amount needs only 125
    draft = prep(client, order, shipping, key, 10)
    assert CODE not in codes(draft) and draft['can_commit'] is True
    said = flag(draft, 'warnings')
    assert said['requires_ack'] is False and 'enforced' not in said
    assert said['message'] == f'{LEAD_EN} {granola}: on the pallets 5 lb (1 case), on this ticket 10 lb (2 cases). {WARN_EN}'
    assert said['message_es'] == f'{LEAD_ES} {granola}: en las tarimas 5 lb (1 caja), en este envío 10 lb (2 cajas). {WARN_ES}'
    done = record(client, draft, key)                                         # nothing new refuses until 134 is on
    assert done.status_code == 200 and stock(db_cursor, food) == 0, done.text
    # The direct ship route is not refused either.
    other = make_order(client, db_cursor, shipping, key, cases=1)
    db_cursor.execute("INSERT INTO transactions(type) VALUES('adjust') RETURNING id")
    db_cursor.execute('INSERT INTO transaction_lines(transaction_id,product_id,lot_id,quantity_lb) VALUES(%s,%s,%s,5)',
                      (db_cursor.fetchone()['id'], food, shipping['lot_id']))
    direct = client.post(f"/sales/orders/{other['id']}/ship/commit", headers={'X-API-Key': key}, json={'ship_all': True})
    assert direct.status_code == 200, direct.text


def test_an_order_with_no_pallets_entered_ships_exactly_as_before(client, db_cursor, all_on, five, shipping, key):
    order, food = five, five['food']
    shown = detail(client, order)
    assert shown['ship_from_pallets'] is False and all('on_pallets_lb' not in l for l in shown['lines'])
    assert pallet_entry.ship_check(db_cursor, order['id'], [{'line_id': order['line']['id'], 'quantity_lb': 10}]) is None
    draft = prep(client, order, shipping, key, 10)
    assert codes(draft) == [] and CODE not in codes(draft, 'warnings')
    assert record(client, draft, key).status_code == 200 and stock(db_cursor, food) == 0


def test_markers_absent_behave_as_on_main(client, db_cursor, people, five, shipping, key):
    order, food = five, five['food']
    assert pallet_entry.active(db_cursor) is False
    shown = detail(client, order)
    assert shown['ship_from_pallets'] is False and all('on_pallets_lb' not in l for l in shown['lines'])
    draft = prep(client, order, shipping, key, 10)
    assert codes(draft) == [] and CODE not in codes(draft, 'warnings')
    assert record(client, draft, key).status_code == 200 and stock(db_cursor, food) == 0


def test_a_ticket_prepared_before_the_pallet_came_off_is_refused_at_record_and_goes_on_on_the_same_draft(client, db_cursor, all_on, order, shipping, key):
    granola = name(db_cursor, shipping['products']['food'])
    add(client, order, 3)
    add(client, order, 1, pallet_number=2)
    draft = prep(client, order, shipping, key, 100)                           # the whole order is on the pallets
    assert codes(draft) == [] and draft['can_commit'] is True
    off = look(client, order)['pallets'][1]['lines'][0]['id']
    assert remove(client, order, off).status_code == 201                      # then a pallet comes off
    refused = record(client, draft, key)
    assert refused.status_code == 409, refused.text
    said = refused.json()['detail']
    assert said['error_code'] == CODE and codes(said) == [CODE]
    assert said['message'] == f'{LEAD_EN} {granola}: on the pallets 75 lb (3 cases), on this ticket 100 lb (4 cases). {BLOCK_EN}'
    assert said['message_es'] == f'{LEAD_ES} {granola}: en las tarimas 75 lb (3 cajas), en este envío 100 lb (4 cajas). {BLOCK_ES}'
    assert (ticket_status(db_cursor, draft), shipments(db_cursor, order)) == ('prepared', 0)   # the draft stays: retryable
    # One way out: the pallets are corrected (the case goes back on), and the same draft records.
    assert add(client, order, 1, pallet_number=2).status_code == 201
    assert record(client, draft, key).status_code == 200
    assert 'pallet_entry.SHIP_CODE' in inspect.getsource(ship_tickets.commit)


def test_out_of_date_papers_and_a_different_load_are_both_shown(client, db_cursor, all_on, order, shipping, key):
    add(client, order, 3)
    add(client, order, 1, pallet_number=2)
    print_both(client, order)
    draft = prep(client, order, shipping, key, 100)
    assert codes(draft) == []
    off = look(client, order)['pallets'][1]['lines'][0]['id']
    assert remove(client, order, off).status_code == 201
    assert confirm(client, order).json()['short_at_door'] is True
    again = prep(client, order, shipping, key, 100)
    assert codes(again) == ['PAPERS_CHANGED', CODE]                           # the papers first, then the load
    refused = record(client, draft, key)
    said = refused.json()['detail']
    assert refused.status_code == 409 and said['error_code'] == 'PAPERS_CHANGED' and codes(said) == ['PAPERS_CHANGED', CODE]
    assert said['papers'] == ['packing_slip', 'bill_of_lading'] and said['products'][0]['on_pallets_lb'] == 75
    print_both(client, order)
    only = record(client, draft, key)                                         # the papers are current: the load still differs
    assert only.status_code == 409 and only.json()['detail']['error_code'] == CODE and codes(only.json()['detail']) == [CODE]
    # The other way out: the quantity on the form becomes what is on the pallets.
    right = prep(client, order, shipping, key, 75)
    assert codes(right) == [] and record(client, right, key).status_code == 200


def test_several_lines_of_one_product_share_the_pallets_in_line_order(client, db_cursor, all_on, shipping, key):
    granola = name(db_cursor, shipping['products']['food'])
    p = shipping['products']
    oid = create_order(client, shipping, key, lines=[
        {'product_id': p['food'], 'quantity': 2, 'unit': 'cases', 'unit_price': 30, 'amount': 60},
        {'product_id': p['food'], 'quantity': 2, 'unit': 'cases', 'unit_price': 31, 'amount': 62}])['order_id']
    first, second = line_rows(db_cursor, oid)
    order = {'id': oid, 'food': p['food'], 'line': first}
    add(client, order, 3)                                                     # three of the four cases
    shown = {l['line_id']: l for l in detail(client, order)['lines']}
    assert (shown[first['id']]['on_pallets_lb'], shown[second['id']]['on_pallets_lb']) == (50, 25)   # each up to what it has left
    assert confirm(client, order).status_code == 201                          # issue 496: a short load ships only once confirmed
    both = lambda a, b: [{'line_id': first['id'], 'quantity_lb': a}, {'line_id': second['id'], 'quantity_lb': b}]
    draft = prep(client, order, shipping, key, lines=both(50, 50))
    assert flag(draft)['message'] == f'{LEAD_EN} {granola}: on the pallets 75 lb (3 cases), on this ticket 100 lb (4 cases). {BLOCK_EN}'
    # The product's total decides, not which line carries it.
    assert codes(prep(client, order, shipping, key, lines=both(50, 25))) == []
    assert codes(prep(client, order, shipping, key, lines=both(25, 50))) == []
    assert codes(prep(client, order, shipping, key, lines=[{'line_id': first['id'], 'quantity_lb': 50}])) == [CODE]
    # More on the pallets than the order has left: the fill never goes above the lines, and the ticket says so.
    add(client, order, 2, pallet_number=2)
    shown = {l['line_id']: l for l in detail(client, order)['lines']}
    assert (shown[first['id']]['on_pallets_lb'], shown[second['id']]['on_pallets_lb']) == (50, 50)
    over = prep(client, order, shipping, key, lines=both(50, 50))
    assert flag(over)['message'].startswith(f'{LEAD_EN} {granola}: on the pallets 125 lb (5 cases), on this ticket 100 lb (4 cases).')


def test_by_the_case_and_by_the_pound_and_a_product_that_is_not_on_the_pallets(client, db_cursor, all_on, shipping, key):
    granola, coconut = name(db_cursor, shipping['products']['food']), name(db_cursor, shipping['products']['bulk'])
    order = make_order(client, db_cursor, shipping, key, cases=4, bulk_lb=40)
    bulk_line = next(l for l in order['lines'] if l['product_id'] == order['bulk'])
    db_cursor.execute('INSERT INTO lots(product_id,lot_code) VALUES(%s,%s) RETURNING id', (order['bulk'], 'BULK-' + shipping['lot_code']))
    lot = db_cursor.fetchone()['id']
    db_cursor.execute("INSERT INTO transactions(type) VALUES('receive') RETURNING id")
    db_cursor.execute('INSERT INTO transaction_lines(transaction_id,product_id,lot_id,quantity_lb) VALUES(%s,%s,%s,500)',
                      (db_cursor.fetchone()['id'], order['bulk'], lot))
    add(client, order, 4)                                                     # Granola by the 25 lb case
    lines = lambda food, bulk: [l for l in ({'line_id': order['line']['id'], 'quantity_lb': food}, {'line_id': bulk_line['id'], 'quantity_lb': bulk}) if l['quantity_lb']]
    shown = {l['line_id']: l for l in detail(client, order)['lines']}
    assert (shown[order['line']['id']]['on_pallets_lb'], shown[bulk_line['id']]['on_pallets_lb']) == (100, 0)   # nothing of the coconut is on a pallet
    # The coconut is on the ticket and not on the pallets.
    said = flag(prep(client, order, shipping, key, lines=lines(100, 40)))
    assert said['message'] == f'{LEAD_EN} {coconut}: on the pallets nothing, on this ticket 40 lb. {BLOCK_EN}'
    assert said['message_es'] == f'{LEAD_ES} {coconut}: en las tarimas nada, en este envío 40 lb. {BLOCK_ES}'
    assert codes(prep(client, order, shipping, key, lines=lines(100, 0))) == ['SHIP_SHORT_NOT_CONFIRMED']   # issue 496: short, not confirmed
    assert confirm(client, order).status_code == 201
    assert codes(prep(client, order, shipping, key, lines=lines(100, 0))) == []   # only what is on the pallets
    # By the pound: 30.5 lb on a pallet. Compared in pounds, with the tolerance of the pallet comparison.
    assert add(client, order, 30.5, pallet_number=2, product_id=order['bulk']).status_code == 201
    assert {l['line_id']: l for l in detail(client, order)['lines']}[bulk_line['id']]['on_pallets_lb'] == 30.5
    assert CODE not in codes(prep(client, order, shipping, key, lines=lines(100, 30.5)))
    assert CODE not in codes(prep(client, order, shipping, key, lines=lines(100, 30.50004)))
    said = flag(prep(client, order, shipping, key, lines=lines(75, 30)))
    assert said['message'] == (f'{LEAD_EN} {coconut}: on the pallets 30.5 lb, on this ticket 30 lb. '
                               f'{granola}: on the pallets 100 lb (4 cases), on this ticket 75 lb (3 cases). {BLOCK_EN}')
    # On the pallets and not on the ticket at all.
    said = flag(prep(client, order, shipping, key, lines=lines(100, 0)))
    assert f'{coconut}: on the pallets 30.5 lb, on this ticket nothing.' in said['message']
    assert f'{coconut}: en las tarimas 30.5 lb, en este envío nada.' in said['message_es']


def test_the_direct_ship_routes_ask_the_same_with_the_shipment_check_on(client, db_cursor, all_on, order, shipping, key):
    granola = name(db_cursor, shipping['products']['food'])
    add(client, order, 3)
    for path, body in (('/ship/commit', {'ship_all': True}), ('/ship', {'mode': 'commit', 'ship_all': True}),
                       ('/ship/commit', {'lines': [{'line_id': order['line']['id'], 'quantity_lb': 100}]})):
        refused = client.post(f"/sales/orders/{order['id']}{path}", headers={'X-API-Key': key}, json=body)   # "ship all": the whole remainder
        assert refused.status_code == 409, refused.text
        said = refused.json()['detail']
        assert said['error_code'] == CODE and said['products'][0]['on_pallets_lb'] == 75
        assert said['message'] == (f'{LEAD_EN} {granola}: on the pallets 75 lb (3 cases), on this ticket 100 lb (4 cases). {BLOCK_EN} / '
                                   f'{LEAD_ES} {granola}: en las tarimas 75 lb (3 cajas), en este envío 100 lb (4 cajas). {BLOCK_ES}')
    assert shipments(db_cursor, order) == 0
    assert add(client, order, 1, pallet_number=2).status_code == 201          # the pallets are the whole order now
    done = client.post(f"/sales/orders/{order['id']}/ship/commit", headers={'X-API-Key': key}, json={'ship_all': True})
    assert done.status_code == 200 and done.json()['shipment_id'], done.text
    assert 'pallet_entry.ship_check(cur, order_id, lines_to_ship)' in inspect.getsource(main._ship_order_commit_core)
    assert "pallet_entry.ship_check(cur,order['id'],payload['lines'])" in inspect.getsource(ship_tickets.validate)


def test_after_a_shipment_took_every_pallet_the_rest_ships_as_before(client, db_cursor, enforce, order, shipping, key):
    add(client, order, 3)
    assert confirm(client, order).status_code == 201                          # issue 496: a short load ships only once confirmed
    assert record(client, prep(client, order, shipping, key, 75), key).status_code == 200   # without 124 the order stays open
    shown = detail(client, order)
    assert shown['ship_from_pallets'] is False and 'on_pallets_lb' not in food_line(shown, order)   # nothing on the floor
    assert codes(prep(client, order, shipping, key, 25)) == []


def test_a_fault_in_the_check_never_stops_the_order_page_or_a_shipment(client, db_cursor, all_on, order, shipping, key, monkeypatch):
    add(client, order, 3)
    monkeypatch.setattr(pallet_entry, '_load', lambda cur, order_id: 1 / 0)
    shown = detail(client, order)
    assert shown['ship_from_pallets'] is False and 'on_pallets_lb' not in food_line(shown, order)
    draft = prep(client, order, shipping, key, 100)
    assert CODE not in codes(draft) and CODE not in codes(draft, 'warnings')
    assert pallet_entry.ship_check(db_cursor, order['id'], [{'line_id': order['line']['id'], 'quantity_lb': 100}]) is None


def take_stock(cur, shipping, lb):
    """FL's stock of Granola drops (an adjustment on the one lot)."""
    cur.execute("INSERT INTO transactions(type) VALUES('adjust') RETURNING id")
    cur.execute('INSERT INTO transaction_lines(transaction_id,product_id,lot_id,quantity_lb) VALUES(%s,%s,%s,%s)',
                (cur.fetchone()['id'], shipping['products']['food'], shipping['lot_id'], -lb))


STOCK_EN = ('FL has less stock on file than the pallets hold. {name}: on the pallets 100 lb (4 cases), FL can post 50 lb (2 cases). '
            'Nothing was recorded. Record the stock that is missing in FL first (a receipt, a make or a count), '
            'or correct the pallets to what FL has, then ship again.')
STOCK_ES = ('FL tiene menos inventario registrado que lo que hay en las tarimas. {name}: en las tarimas 100 lb (4 cajas), FL puede registrar 50 lb (2 cajas). '
            'No se registró nada. Registre primero en FL el inventario que falta (un recibo, una producción o un conteo), '
            'o corrija las tarimas a lo que FL tiene, y envíe de nuevo.')


@pytest.mark.parametrize('path, body', [('/ship/commit', {'ship_all': True}), ('/ship', {'mode': 'commit', 'ship_all': True}),
                                        ('/ship/commit', 'lines')])
def test_the_direct_routes_never_post_less_than_the_pallets_when_fl_has_less_stock(client, db_cursor, enforce, order, shipping, key, path, body):
    """The review's example: the order and its pallets hold 100 lb, FL has 50 lb. The pallet check passes for
    100 lb; the posting loop would post the 50 lb FL has. Refused before anything posts."""
    granola, food = name(db_cursor, shipping['products']['food']), shipping['products']['food']
    add(client, order, 4)
    take_stock(db_cursor, shipping, 1950)
    assert stock(db_cursor, food) == 50
    if body == 'lines':
        body = {'lines': [{'line_id': order['line']['id'], 'quantity_lb': 100}]}
    refused = client.post(f"/sales/orders/{order['id']}{path}", headers={'X-API-Key': key}, json=body)
    assert refused.status_code == 409, refused.text
    said = refused.json()['detail']
    assert said['error_code'] == 'INSUFFICIENT_STOCK' and said['message'] == f'{STOCK_EN.format(name=granola)} / {STOCK_ES.format(name=granola)}'
    assert (said['product'], said['needed_lb'], said['available_lb']) == (granola, 100, 50)
    assert (stock(db_cursor, food), shipments(db_cursor, order)) == (50, 0)   # nothing posted, no shipment header
    db_cursor.execute('SELECT quantity_shipped_lb FROM sales_order_lines WHERE id=%s', (order['line']['id'],))
    assert float(db_cursor.fetchone()['quantity_shipped_lb']) == 0
    # The stock that was missing is recorded: the same shipment posts all of it.
    take_stock(db_cursor, shipping, -50)
    done = client.post(f"/sales/orders/{order['id']}{path}", headers={'X-API-Key': key}, json=body)
    assert done.status_code == 200, done.text
    assert stock(db_cursor, food) == 0


def test_without_pallets_or_without_the_shipment_check_the_direct_route_posts_what_fl_has_as_before(client, db_cursor, papers, shipping, key):
    food = shipping['products']['food']
    take_stock(db_cursor, shipping, 1950)
    with_pallets = make_order(client, db_cursor, shipping, key)               # 134 off: pallets on the floor change nothing here
    add(client, with_pallets, 4)
    done = client.post(f"/sales/orders/{with_pallets['id']}/ship/commit", headers={'X-API-Key': key}, json={'ship_all': True})
    assert done.status_code == 200 and stock(db_cursor, food) == 0, done.text   # the 50 lb FL has, as on main
    take_stock(db_cursor, shipping, -50)
    db_cursor.execute((ROOT / 'migrations/134_reprint_papers.sql').read_text())
    no_pallets = make_order(client, db_cursor, shipping, key)                 # 134 on, no pallets entered: as on main too
    done = client.post(f"/sales/orders/{no_pallets['id']}/ship/commit", headers={'X-API-Key': key}, json={'ship_all': True})
    assert done.status_code == 200 and stock(db_cursor, food) == 0, done.text


def test_the_ship_ticket_never_posts_less_than_its_pounds(client, db_cursor, enforce, order, shipping, key):
    """The ticket path has no such hole: its plan must supply the whole quantity at prepare and again, under
    the locks, at Record (INSUFFICIENT_STOCK from the same plan that posts)."""
    food = shipping['products']['food']
    add(client, order, 4)
    draft = prep(client, order, shipping, key, 100)                           # 2,000 lb in FL: the draft is fine
    assert codes(draft) == [] and draft['can_commit'] is True
    take_stock(db_cursor, shipping, 1950)                                     # then FL's stock drops to 50 lb
    refused = record(client, draft, key)
    assert refused.status_code == 409, refused.text
    assert 'INSUFFICIENT_STOCK' in refused.text
    assert (stock(db_cursor, food), shipments(db_cursor, order)) == (50, 0)
    again = client.post(f"/sales/orders/{order['id']}/ship/prepare", headers=headers(key),
                        json=ship_body(shipping, lines=[{'line_id': order['line']['id'], 'quantity_lb': 100}]))
    assert again.status_code == 409 and again.json()['detail']['error_code'] == 'INSUFFICIENT_STOCK'
    assert "float(allocation['actual_ship_lb'])+api.BALANCE_EPSILON<qty" in inspect.getsource(ship_tickets.validate)
