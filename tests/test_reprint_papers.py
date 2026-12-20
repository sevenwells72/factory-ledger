"""Prompt, log and enforce reprints (card B69; bill_of_lading.py, migration 134), LOCAL test database only.

The state of each paper (never printed, current, changed since printed), the prompt when an order is
Ready, and, only with migration 134, the refusal at Ship while a printed paper has changed."""
import inspect
import logging
import time
from pathlib import Path

import psycopg2
import pytest

import bill_of_lading
import main
import packing_list
import ship_tickets
from tests.test_actor_attribution import client, actors  # noqa: F401  (fixtures)
from tests import conftest
from tests.test_bill_of_lading import UP as UP_133, bill, detail, printed, prints, slip, text
from tests.test_pallet_entry import add, code, confirm, key, look, make_order, on, order, remove  # noqa: F401
from tests.test_ready_check import named, ship
from tests.test_ready_from_pallets import UP as UP_130
from tests.test_ready_short_approval import UP as UP_131, approve
from tests.test_ship_tickets import ship_body, shipping, storage  # noqa: F401
from tests.test_trusted_browsers import migrated, people  # noqa: F401
from tests.test_write_tickets import commit, headers  # noqa: F401

pytestmark = pytest.mark.db
ROOT = Path(__file__).resolve().parents[1]
UP = ROOT / 'migrations/134_reprint_papers.sql'
DOWN = ROOT / 'migrations/down/134_reprint_papers_down.sql'
SLIP, BILL = 'packing_slip', 'bill_of_lading'
EN = 'The order changed after its papers were printed. Print them again, then ship.'
ES = 'El pedido cambió después de imprimir los papeles. Imprímalos de nuevo y luego envíe.'
# On a ship ticket the words name the ticket's own button.
TICKET_EN = "The order changed after its papers were printed. Print them again, then tap 'I printed them again. Check again'."
TICKET_ES = "El pedido cambió después de imprimir los papeles. Imprímalos de nuevo y luego toque 'Ya los imprimí. Verificar otra vez'."


@pytest.fixture
def papers(db_cursor, on):
    """125, 130 and 133: pallets, Ready from the pallets, the print record. Nothing is refused."""
    db_cursor.execute(UP_130.read_text())
    db_cursor.execute(UP_133.read_text())


@pytest.fixture
def enforce(db_cursor, papers):
    """And 134: Ship is refused while a printed paper has changed."""
    db_cursor.execute(UP.read_text())


def states(view):
    return {name: paper['state'] for name, paper in view['papers'].items()}


def print_both(client, order, who='Arturo'):
    assert printed(slip(client, order, headers=named(who)))
    assert printed(bill(client, order, who=who))


def prepare(client, order, shipping, key, lb):
    r = client.post(f"/sales/orders/{order['id']}/ship/prepare", headers=headers(key),
                    json=ship_body(shipping, lines=[{'line_id': order['line']['id'], 'quantity_lb': lb}]))
    assert r.status_code == 200, r.text
    return r.json()


def record(client, draft, key):
    return commit(client, draft, key, acknowledged_warnings=[w['code'] for w in draft['warnings'] if w.get('requires_ack')])


def blockers(draft):
    return [b['code'] for b in draft['blockers']]


def note(cur, order, words):
    """The order changes: its notes are printed on the packing slip."""
    cur.execute('UPDATE sales_orders SET notes=%s WHERE id=%s', (words, order['id']))


def older_lot(cur, shipping):
    """Stock moves and the order does not change: an older lot of the product arrives, so the slip's forecast names it."""
    cur.execute("INSERT INTO lots(product_id, lot_code, received_at) VALUES(%s, %s, now() - interval '30 days') RETURNING id",
                (shipping['products']['food'], 'OLDER-' + shipping['suffix'].upper()))
    lot = cur.fetchone()['id']
    cur.execute("INSERT INTO transactions(type) VALUES('receive') RETURNING id")
    cur.execute('INSERT INTO transaction_lines(transaction_id, product_id, lot_id, quantity_lb) VALUES(%s,%s,%s,500)',
                (cur.fetchone()['id'], shipping['products']['food'], lot))


# ───────────────────────── the switches ─────────────────────────

def test_without_133_there_is_no_state_and_no_prompt(client, db_cursor, on, order):
    db_cursor.execute(UP_130.read_text())
    add(client, order, 4)                                                     # Ready, and still nothing about papers
    page, one = look(client, order), detail(client, order)
    for answer in (page, one):
        assert (answer['papers'], answer['papers_prompt'], answer['papers_enforced']) == (None, False, False)
    assert bill_of_lading.enforced(db_cursor) is False


def test_134_alone_or_without_133_enforces_nothing(client, db_cursor, on, order, shipping, key):
    db_cursor.execute(UP.read_text())                                         # 125 and 134, no 133
    assert bill_of_lading.enforced(db_cursor) is False
    assert bill_of_lading.ship_blocker(db_cursor, order['id']) is None
    assert look(client, order)['papers_enforced'] is False
    ship(client, order, shipping, key, 25)


def test_the_134_files_add_only_the_marker_and_can_run_twice(db_cursor, papers):
    db_cursor.execute("SELECT count(*) AS n FROM information_schema.columns WHERE table_schema='public'")
    before = db_cursor.fetchone()['n']
    for _ in range(2):
        db_cursor.execute(UP.read_text())
    db_cursor.execute("SELECT count(*) AS n FROM migration_markers WHERE name='134_reprint_papers'")
    assert db_cursor.fetchone()['n'] == 1 and bill_of_lading.enforced(db_cursor) is True
    db_cursor.execute("SELECT count(*) AS n FROM information_schema.columns WHERE table_schema='public'")
    assert db_cursor.fetchone()['n'] == before
    for _ in range(2):
        db_cursor.execute(DOWN.read_text())
    assert bill_of_lading.enforced(db_cursor) is False and bill_of_lading.active(db_cursor) is True
    up, down = UP.read_text(), DOWN.read_text()
    statements = [line for line in (up + down).splitlines() if line.strip() and not line.startswith('--')]
    assert statements == ["INSERT INTO migration_markers(name) VALUES ('134_reprint_papers') ON CONFLICT (name) DO NOTHING;",
                          "DELETE FROM migration_markers WHERE name='134_reprint_papers';"]


# ───────────────────────── the state of each paper ─────────────────────────

def test_each_paper_goes_from_never_to_current_to_changed_and_back(client, db_cursor, papers, order):
    assert states(look(client, order)) == {SLIP: 'never', BILL: 'none'}       # no pallet on the floor: no bill to print
    add(client, order, 3)
    page = look(client, order)
    assert states(page) == {SLIP: 'never', BILL: 'never'}
    assert page['papers'][SLIP] == {'state': 'never', 'version': None, 'printed_by': None, 'printed_at': None}
    # The slip is printed: current, with the time, the person and the version.
    assert printed(slip(client, order, headers=named('Arturo')))
    page = look(client, order)
    assert states(page) == {SLIP: 'current', BILL: 'never'}
    row = prints(db_cursor, order, SLIP)[0]
    assert page['papers'][SLIP] == {'state': 'current', 'version': 1, 'printed_by': 'Arturo', 'printed_at': row['printed_at'].isoformat()}
    # The bill is printed by Michael: current.
    assert printed(bill(client, order, who='Michael', carrier='Fast Freight'))
    page = look(client, order)
    assert states(page) == {SLIP: 'current', BILL: 'current'}
    assert (page['papers'][BILL]['printed_by'], page['papers'][BILL]['version']) == ('Michael', 1)
    # A pallet is added: both papers would show something else now. The answer of the save says so at once.
    saved = add(client, order, 1, pallet_number=2).json()
    assert states(saved) == {SLIP: 'changed', BILL: 'changed'}
    assert saved['papers'][SLIP]['version'] == 1 and saved['papers'][SLIP]['printed_by'] == 'Arturo'
    # Printed again: current, version 2. The order page says the same.
    print_both(client, order)
    one = detail(client, order)
    assert states(one) == {SLIP: 'current', BILL: 'current'}
    assert one['papers'][SLIP]['version'] == 2 and one['papers'][BILL]['version'] == 2
    # The order itself changes (its notes are on the slip, not on the bill): only the slip changed.
    note(db_cursor, order, 'Deliver to the back door')
    assert states(look(client, order)) == {SLIP: 'changed', BILL: 'current'}
    # The change is taken back: what the slip would show is what was printed, so it is current again.
    note(db_cursor, order, None)
    assert states(look(client, order)) == {SLIP: 'current', BILL: 'current'}


def test_the_bill_is_compared_with_the_carrier_of_its_last_print(client, db_cursor, papers, order):
    add(client, order, 4)
    assert printed(bill(client, order, carrier='Fast Freight'))
    assert printed(bill(client, order, carrier='Other Lines'))                # another carrier: version 2
    assert look(client, order)['papers'][BILL] | {'printed_at': None} == {'state': 'current', 'version': 2, 'printed_by': 'Arturo', 'printed_at': None}
    last = prints(db_cursor, order, BILL)[-1]
    assert last['carrier'] == 'Other Lines'
    db_cursor.execute(bill_of_lading.HEADER_SQL, (order['id'],))
    header = db_cursor.fetchone()
    current = bill_of_lading.pallet_entry.compare(db_cursor, order['id'])[1]
    assert bill_of_lading.bill_fingerprint(bill_of_lading.contents(header, current), 'Other Lines') == last['order_fingerprint']


def test_stock_that_moves_does_not_change_the_slip_and_the_slip_prints_as_before(client, db_cursor, papers, order, shipping):
    assert printed(slip(client, order, headers=named('Arturo')))              # no pallets: the slip of before
    mark = prints(db_cursor, order, SLIP)[0]['order_fingerprint']
    order_part, colon, whole = mark.partition(':')
    assert colon and len(order_part) == 20 and len(whole) == 20               # <order part>:<whole paper>
    assert bill_of_lading.slip_now(db_cursor, order['id'], forecast=True) == (order_part, whole)
    assert bill_of_lading.slip_now(db_cursor, order['id']) == (order_part, None)     # the state reads no forecast
    older_lot(db_cursor, shipping)
    # The forecast names another lot now: the whole paper differs, the order part does not, the state is current.
    now = bill_of_lading.slip_now(db_cursor, order['id'], forecast=True)
    assert now[0] == order_part and now[1] != whole
    assert states(look(client, order))[SLIP] == 'current'
    # With pallets too.
    add(client, order, 4)
    assert printed(slip(client, order, headers=named('Michael')))
    older = prints(db_cursor, order, SLIP)[-1]
    db_cursor.execute("UPDATE lots SET received_at = now() - interval '60 days' WHERE id=%s", (shipping['lot_id'],))
    assert states(look(client, order))[SLIP] == 'current'
    assert bill_of_lading.slip_now(db_cursor, order['id'], forecast=True)[1] != older['order_fingerprint'].partition(':')[2]
    # The quantity a line asks for is the order's: a changed line changes the slip.
    db_cursor.execute('UPDATE sales_order_lines SET quantity_lb = quantity_lb + 25 WHERE id=%s', (order['line']['id'],))
    assert states(look(client, order))[SLIP] == 'changed'


def test_a_line_of_an_order_without_pallets_that_changes_changes_the_slip(client, db_cursor, papers, order):
    assert printed(slip(client, order, headers=named('Arturo')))
    assert states(look(client, order))[SLIP] == 'current'
    db_cursor.execute('UPDATE sales_order_lines SET quantity_lb = quantity_lb - 25 WHERE id=%s', (order['line']['id'],))
    assert states(look(client, order))[SLIP] == 'changed'


def test_a_print_record_from_before_this_card_is_compared_as_a_whole(client, db_cursor, papers, order, shipping):
    header = packing_list.slip_order(db_cursor, order['id'])
    lines, lots, shipped = packing_list.slip_lots(main, db_cursor, order['id'])
    whole = bill_of_lading.fingerprint({'slip': bill_of_lading.slip_shown(header, lots, packing_list.build(db_cursor, order['id']))})
    db_cursor.execute("SELECT actor_id FROM person_choices WHERE display_name='Arturo'")
    arturo = db_cursor.fetchone()['actor_id']
    db_cursor.execute("""INSERT INTO order_paper_prints(sales_order_id, document, version, order_fingerprint, copies, printed_by_actor_id, client_request_id)
                         VALUES(%s, 'packing_slip', 1, %s, 1, %s, 'slip-from-before-b69')""", (order['id'], whole, arturo))
    assert states(look(client, order))[SLIP] == 'current'
    older_lot(db_cursor, shipping)                                            # that paper printed the forecast, and it is compared whole
    assert states(look(client, order))[SLIP] == 'changed'


# ───────────── slips printed before the slip showed the customer's purchase order number ─────────────

def slip_shown_before(order, lots, pallets):
    """`bill_of_lading.slip_shown` exactly as it was when the slip did not print the customer's purchase order
    number (main `2794006b`), kept here so the marks of that time can be made without the code under test."""
    head = [order['order_number'], str(order['order_date'] or ''), str(order['requested_ship_date'] or 'TBD'), order['notes'] or '',
            order['customer_name'] or '', order['customer_address'] or 'Address on file']
    real = lambda a: a['lot_code'] not in ('N/A', 'INSUFFICIENT')
    if not pallets:
        return {'order': head, 'lots': [[a['product_name'], a['lot_code'], a.get('supplier_lot_code') if real(a) else None,
                                         a['qty_display'], a.get('batch_hint')] for a in lots]}
    after, grouped = pallets['after_shipment'], packing_list.lots_by_product(lots)
    block = lambda rows: [[r['pallet_number'], r['product'], r['label_date'], r['count']] for r in rows]
    lot = lambda a: [a['lot_code'], a.get('supplier_lot_code') if real(a) else None,
                     a['qty_display'].split(' \u00b7 ')[0] if real(a) and after else None, a.get('batch_hint')]
    return {'order': head, 'after_shipment': after,
            'rows': [[row['product'], row['ordered'], row['shipped'], [lot(a) for a in grouped.get(row['product'], [])] or [['N/A', None, None, None]]]
                     for row in pallets['rows']],
            'notes': list(pallets['notes']), 'pallets': block(pallets['pallets']), 'pallets_left': block(pallets['pallets_left'])}


def printed_before(cur, order, who='Arturo', whole_only=False):
    """A print record of the packing slip as the code of before made it, for the order as it is now:
    `<order part>:<whole paper>` (`whole_only`: a row from before card B69, the whole paper's mark alone)."""
    header = packing_list.slip_order(cur, order['id'])
    lines, lots, shipped = packing_list.slip_lots(main, cur, order['id'])
    pallets = packing_list.build(cur, order['id'])
    whole = bill_of_lading.fingerprint({'slip': slip_shown_before(header, lots, pallets)})
    if shipped:
        part = slip_shown_before(header, lots, pallets)
    else:
        part = slip_shown_before(header, [], pallets)
        if not pallets:
            part['asked'] = [bill_of_lading._asked(line) for line in lines]
    mark = whole if whole_only else bill_of_lading.fingerprint({'slip_order': part}) + ':' + whole
    cur.execute("SELECT actor_id FROM person_choices WHERE display_name=%s", (who,))
    cur.execute("""INSERT INTO order_paper_prints(sales_order_id, document, version, pallet_version, order_fingerprint, copies, printed_by_actor_id, client_request_id)
                   SELECT %s, 'packing_slip', COALESCE(MAX(version), 0) + 1, %s, %s, 1, %s, %s FROM order_paper_prints
                   WHERE sales_order_id = %s AND document = 'packing_slip' RETURNING order_fingerprint""",
                (order['id'], pallets['pallet_version'] if pallets else None, mark, cur.fetchone()['actor_id'], 'slip-before-po-' + mark, order['id']))
    return cur.fetchone()['order_fingerprint']


def po_and_note(cur, order, po, words, address='12 Sample Road'):
    cur.execute('UPDATE sales_orders SET customer_po=%s, notes=%s WHERE id=%s RETURNING customer_id', (po, words, order['id']))
    cur.execute('UPDATE customers SET address=%s WHERE id=%s', (address, cur.fetchone()['customer_id']))


def test_the_marks_of_before_are_made_as_they_were(client, db_cursor, papers, order):
    """`before_po=True` is the header of that time, whatever the order holds; today's header is never equal to it."""
    for po, words, address in (('PO-1', 'Back door', '12 Sample Road'), (None, None, None), ('PO-1', None, '  ')):
        po_and_note(db_cursor, order, po, words, address)
        header = packing_list.slip_order(db_cursor, order['id'])
        lines, lots, shipped = packing_list.slip_lots(main, db_cursor, order['id'])
        assert bill_of_lading.slip_shown(header, lots, None, before_po=True) == slip_shown_before(header, lots, None)
        assert len(bill_of_lading.slip_shown(header, lots, None)['order']) == 7 and len(slip_shown_before(header, lots, None)['order']) == 6
        assert bill_of_lading.slip_now(db_cursor, order['id'], forecast=True, before_po=True) != bill_of_lading.slip_now(db_cursor, order['id'], forecast=True)


@pytest.mark.parametrize('pallets', [True, False])
@pytest.mark.parametrize('po, words, address', [('PO-7781', 'Deliver to the back door', '12 Sample Road'), ('PO-7781', None, None), (None, 'PO 5512', '12 Sample Road')])
def test_a_slip_printed_before_the_purchase_order_number_was_on_it_is_not_changed_by_the_new_code(client, db_cursor, enforce, order, shipping, key,
                                                                                                    pallets, po, words, address):
    po_and_note(db_cursor, order, po, words, address)
    if pallets:
        add(client, order, 4)
        assert printed(bill(client, order))
    printed_before(db_cursor, order)                                          # the record as the code of before made it
    # Nothing on the order changed: the slip is current, the page does not ask, and Ship is not refused.
    page = look(client, order)
    assert states(page)[SLIP] == 'current' and page['papers'][SLIP]['version'] == 1
    assert page['papers_prompt'] is False and detail(client, order)['papers'][SLIP]['state'] == 'current'
    assert bill_of_lading.changed_papers(db_cursor, order['id']) == [] and bill_of_lading.ship_blocker(db_cursor, order['id']) is None
    draft = prepare(client, order, shipping, key, 100)
    assert 'PAPERS_CHANGED' not in blockers(draft) and draft['can_commit'] is True
    assert record(client, draft, key).status_code == 200


def test_a_slip_printed_before_still_changes_with_what_it_showed_and_a_new_print_marks_the_purchase_order_number(client, db_cursor, enforce, order, shipping, key):
    po_and_note(db_cursor, order, 'PO-7781', 'Deliver to the back door')
    add(client, order, 4)
    assert printed(bill(client, order))
    before = printed_before(db_cursor, order)
    assert states(look(client, order)) == {SLIP: 'current', BILL: 'current'}
    # What that slip showed changes (its note): changed, and Ship is refused, as for any slip.
    note(db_cursor, order, 'Call before delivery')
    assert states(look(client, order))[SLIP] == 'changed' and bill_of_lading.ship_blocker(db_cursor, order['id'])['papers'] == [SLIP]
    note(db_cursor, order, 'Deliver to the back door')                        # taken back: current again
    assert states(look(client, order))[SLIP] == 'current'
    # Its mark never held a purchase order number: a number changed after that print is not seen until the next print.
    # (The bill of lading prints the number too and is marked with it: the bill says "changed".)
    db_cursor.execute("UPDATE sales_orders SET customer_po='PO-OTHER' WHERE id=%s", (order['id'],))
    assert states(look(client, order)) == {SLIP: 'current', BILL: 'changed'}
    db_cursor.execute("UPDATE sales_orders SET customer_po='PO-7781' WHERE id=%s", (order['id'],))
    # Printed again with today's code: a new version with a mark of today.
    again = slip(client, order, headers=named('Arturo'))
    assert 'PURCHASE ORDER PO-7781 NOTE Deliver to the back door' in text(again) and ' · version 2' in text(again)
    last = prints(db_cursor, order, SLIP)[-1]
    assert last['order_fingerprint'] != before
    assert tuple(last['order_fingerprint'].split(':')) == bill_of_lading.slip_now(db_cursor, order['id'], forecast=True)
    assert states(look(client, order))[SLIP] == 'current'


def test_a_purchase_order_number_changed_after_the_slip_was_printed_asks_for_a_reprint(client, db_cursor, enforce, order, shipping, key):
    po_and_note(db_cursor, order, 'PO-7781', 'Deliver to the back door')
    add(client, order, 4)
    print_both(client, order)
    assert states(look(client, order)) == {SLIP: 'current', BILL: 'current'}
    db_cursor.execute("UPDATE sales_orders SET customer_po='PO-9000' WHERE id=%s", (order['id'],))
    page = look(client, order)
    assert states(page) == {SLIP: 'changed', BILL: 'changed'} and page['papers_prompt'] is True
    draft = prepare(client, order, shipping, key, 100)
    assert draft['can_commit'] is False and next(b for b in draft['blockers'] if b['code'] == 'PAPERS_CHANGED')['papers'] == [SLIP, BILL]
    print_both(client, order)                                                 # printed again: current, and Ship goes on
    assert states(look(client, order)) == {SLIP: 'current', BILL: 'current'}
    assert 'PURCHASE ORDER PO-9000' in text(slip(client, order, headers=named('Arturo')))
    assert record(client, prepare(client, order, shipping, key, 100), key).status_code == 200
    # A number given to an order printed without one, and a number taken away, are changes too.
    for first, then in ((None, 'PO-1'), ('PO-1', None)):
        other = make_order(client, db_cursor, shipping, key)
        po_and_note(db_cursor, other, first, 'Deliver to the back door')
        assert printed(slip(client, other, headers=named('Arturo'))) and states(look(client, other))[SLIP] == 'current'
        db_cursor.execute('UPDATE sales_orders SET customer_po=%s WHERE id=%s', (then, other['id']))
        assert states(look(client, other))[SLIP] == 'changed'


def test_a_whole_paper_record_from_before_both_cards_is_not_changed_by_the_new_code(client, db_cursor, papers, order, shipping):
    po_and_note(db_cursor, order, 'PO-7781', 'Deliver to the back door')
    printed_before(db_cursor, order, whole_only=True)
    assert states(look(client, order))[SLIP] == 'current'
    older_lot(db_cursor, shipping)                                            # that paper printed the forecast, and it is compared whole
    assert states(look(client, order))[SLIP] == 'changed'


def test_the_slip_route_and_the_state_read_the_same_functions():
    route = inspect.getsource(main.generate_packing_slip)
    assert 'order = packing_list.slip_order(cur, order_id)' in route
    assert 'lines, line_allocations, has_shipments = packing_list.slip_lots(\n                sys.modules[__name__], cur, order_id, only_shipment=only_shipment)' in route
    assert 'order_mark=bill_of_lading.slip_order_mark(order, lines, line_allocations, pallet_list, has_shipments)' in route
    assert 'FROM sales_order_lines' not in route and 'POSTED_LINES' not in route          # the route keeps no copy of the rule
    now = inspect.getsource(bill_of_lading.slip_now)
    for call in ('packing_list.slip_order(cur, order_id)', 'packing_list.slip_lots(_API, cur, order_id, forecast=forecast, by_label_date=by_label_date)',
                 'packing_list.build(cur, order_id)', 'slip_order_mark(order, lines, lots, pallets, shipped, before_po)'):
        assert call in now
    assert bill_of_lading._API is main


def test_an_order_that_is_not_open_has_no_state(client, db_cursor, papers, order):
    add(client, order, 4)
    print_both(client, order)
    db_cursor.execute("UPDATE sales_orders SET state='closed', state_reason='shipped_recorded' WHERE id=%s", (order['id'],))
    page, one = look(client, order), detail(client, order)
    assert (page['papers'], page['papers_prompt']) == (None, False) and (one['papers'], one['papers_prompt']) == (None, False)
    assert len(one['papers_printed']) == 2                                    # the list of prints stays


def test_a_fault_reading_the_state_never_stops_a_page_or_a_pallet_save(client, db_cursor, papers, order, monkeypatch):
    def broken(cur, order_id):
        cur.execute('SELECT 1/0')
    monkeypatch.setattr(bill_of_lading, 'paper_state', broken)
    saved = add(client, order, 4)
    assert saved.status_code == 201 and (saved.json()['papers'], saved.json()['papers_prompt']) == (None, False)
    assert saved.json()['status'] == 'matches' and saved.json()['ready_source'] == 'pallets'
    one = detail(client, order)
    assert one['order_id'] == order['id'] and one['papers'] is None


# ───────────────────────── the prompt ─────────────────────────

def test_ready_asks_for_the_papers_until_both_are_printed(client, db_cursor, papers, order):
    assert look(client, order)['papers_prompt'] is False                      # not Ready
    assert add(client, order, 3).json()['papers_prompt'] is False             # short: not Ready
    saved = add(client, order, 1, pallet_number=2).json()                     # the save that makes the order Ready asks at once
    assert saved['ready_source'] == 'pallets' and saved['papers_prompt'] is True
    assert detail(client, order)['papers_prompt'] is True
    # Who may print is the rule of the bill's route: any named person, Luz and Miriam too, whoever may enter pallets.
    for who in ('Arturo', 'Michael', 'Luz', 'Miriam'):
        seen = look(client, order, who=who)
        assert seen['can_print_papers'] is True and seen['can_write'] is (who in ('Arturo', 'Michael'))
    assert printed(bill(client, order, who='Luz', carrier='Luz Freight'))
    assert printed(slip(client, order, headers=named('Arturo')))
    assert look(client, order)['papers_prompt'] is False                      # Luz printed the bill above: both are printed
    note(db_cursor, order, 'First note')
    assert look(client, order)['papers_prompt'] is True                       # the slip changed: asked again
    assert printed(slip(client, order, headers=named('Arturo')))
    assert look(client, order)['papers_prompt'] is False and detail(client, order)['papers_prompt'] is False
    note(db_cursor, order, 'Call before delivery')                            # a Ready order changed after printing: asked again
    assert look(client, order)['papers_prompt'] is True
    assert 'order_notices' not in inspect.getsource(bill_of_lading.papers)    # the prompt is on the pages only: no notice, no email


def test_ready_short_asks_only_after_the_office_chose(client, db_cursor, papers, order):
    db_cursor.execute(UP_131.read_text())
    add(client, order, 3)
    assert confirm(client, order).status_code == 201
    page = look(client, order)
    assert page['short_waiting'] is True and page['papers_prompt'] is False   # nothing prints while the office has not chosen
    assert states(page) == {SLIP: 'never', BILL: 'never'}
    chosen = approve(client, order, who='Luz')
    assert chosen.status_code == 201 and chosen.json()['papers_prompt'] is True      # "ship as it is" makes it shippable: asked at once
    assert detail(client, order, who='Arturo')['papers_prompt'] is True


# ───────────────────────── the refusal at Ship (migration 134) ─────────────────────────

def test_without_134_a_changed_paper_refuses_nothing(client, db_cursor, papers, order, shipping, key):
    add(client, order, 4)
    print_both(client, order)
    note(db_cursor, order, 'Changed after printing')
    assert states(look(client, order))[SLIP] == 'changed' and look(client, order)['papers_enforced'] is False
    draft = prepare(client, order, shipping, key, 100)
    assert 'PAPERS_CHANGED' not in blockers(draft) and draft['can_commit'] is True
    assert record(client, draft, key).status_code == 200


def test_never_printed_papers_do_not_block(client, db_cursor, enforce, order, shipping, key):
    add(client, order, 4)
    assert states(look(client, order)) == {SLIP: 'never', BILL: 'never'}
    assert bill_of_lading.ship_blocker(db_cursor, order['id']) is None
    ship(client, order, shipping, key, 100)


def test_the_ship_ticket_shows_the_blocker_and_record_refuses_until_the_papers_are_printed_again(client, db_cursor, enforce, order, shipping, key):
    add(client, order, 4)
    print_both(client, order)
    ready = prepare(client, order, shipping, key, 100)                        # papers current: a draft that can be recorded
    assert ready['can_commit'] is True and 'PAPERS_CHANGED' not in blockers(ready)
    note(db_cursor, order, 'Changed after printing')                          # the order changes after the prepare
    page = look(client, order)
    assert states(page) == {SLIP: 'changed', BILL: 'current'} and page['papers_enforced'] is True
    # Prepare: the blocker of the draft, in both languages, naming the paper.
    draft = prepare(client, order, shipping, key, 100)
    assert draft['can_commit'] is False
    blocker = next(b for b in draft['blockers'] if b['code'] == 'PAPERS_CHANGED')
    assert blocker == {'code': 'PAPERS_CHANGED', 'papers': [SLIP], 'message': TICKET_EN + ' Changed: packing slip.',
                       'message_es': TICKET_ES + ' Cambió: lista de empaque.'}
    # Record of the draft prepared before the change: refused, nothing shipped, and the draft stays usable.
    refused = record(client, ready, key)
    assert refused.status_code == 409, refused.text
    detail_ = refused.json()['detail']
    assert (detail_['error_code'], detail_['papers'], detail_['message'], detail_['message_es']) == (
        'PAPERS_CHANGED', [SLIP], TICKET_EN + ' Changed: packing slip.', TICKET_ES + ' Cambió: lista de empaque.')
    db_cursor.execute('SELECT count(*) AS n FROM shipments WHERE sales_order_id=%s', (order['id'],))
    assert db_cursor.fetchone()['n'] == 0
    db_cursor.execute('SELECT status FROM write_tickets WHERE id=%s', (ready['ticket_id'],))
    assert db_cursor.fetchone()['status'] not in ('rejected', 'committed')
    # Both papers changed: both are named.
    add(client, order, 1, pallet_number=3)
    both = bill_of_lading.ship_blocker(db_cursor, order['id'])
    assert both['papers'] == [SLIP, BILL] and both['message'] == EN + ' Changed: packing slip and bill of lading.'
    assert both['message_es'] == ES + ' Cambió: lista de empaque y conocimiento de embarque.'
    entry = look(client, order)['pallets'][-1]['lines'][0]['id']
    assert remove(client, order, entry).status_code == 201
    # The draft that was prepared while the papers were changed is refused in the same words.
    assert record(client, draft, key).json()['detail']['error_code'] == 'PAPERS_CHANGED'
    # The slip is printed again. "Check again" on the ticket prepares the same entry once more: no blocker now.
    assert printed(slip(client, order, headers=named('Arturo')))
    assert bill_of_lading.ship_blocker(db_cursor, order['id']) is None
    again = prepare(client, order, shipping, key, 100)
    assert again['can_commit'] is True and 'PAPERS_CHANGED' not in blockers(again)
    # And the blocked draft itself is recorded: Record asks FL again under the order lock, whatever the draft said.
    done = record(client, draft, key)
    assert done.status_code == 200, done.text
    assert done.json()['receipt_number'].startswith('SHP-')


def test_the_direct_ship_routes_are_refused_too(client, db_cursor, enforce, order, shipping, key):
    add(client, order, 4)
    print_both(client, order)
    note(db_cursor, order, 'Changed after printing')
    body = {'lines': [{'line_id': order['line']['id'], 'quantity_lb': 100}]}   # what is on the pallets
    for path in ('/ship/commit', '/ship'):
        refused = client.post(f"/sales/orders/{order['id']}{path}", headers={'X-API-Key': key}, json={**body, 'mode': 'commit'} if path == '/ship' else body)
        assert refused.status_code == 409, refused.text
        assert refused.json()['detail'] == {'error_code': 'PAPERS_CHANGED', 'papers': [SLIP],
                                            'message': f'{EN} Changed: packing slip. / {ES} Cambió: lista de empaque.'}
    db_cursor.execute('SELECT count(*) AS n FROM shipments WHERE sales_order_id=%s', (order['id'],))
    assert db_cursor.fetchone()['n'] == 0
    assert printed(slip(client, order, headers=named('Arturo')))
    done = client.post(f"/sales/orders/{order['id']}/ship/commit", headers={'X-API-Key': key}, json=body)
    assert done.status_code == 200 and done.json()['shipment_id']
    # Every shipment of a sales order goes through one of these two places.
    assert 'bill_of_lading.ship_blocker(cur, order_id)' in inspect.getsource(main._ship_order_commit_core)
    assert "bill_of_lading.ship_blocker(cur,order['id'],ticket=True)" in inspect.getsource(ship_tickets.validate)
    assert 'ship_blocker' not in inspect.getsource(main._ship_commit_core)    # a shipment without a sales order has no papers of an order


def test_a_shipment_without_an_order_is_never_asked(client, db_cursor, enforce, order, shipping, key):
    add(client, order, 4)
    print_both(client, order)
    note(db_cursor, order, 'Changed after printing')
    body = ship_body(shipping, customer_id=shipping['customer'], order_reference='A6-SO', product_id=shipping['products']['food'],
                     lot_id=shipping['lot_id'], quantity_lb=50)
    r = client.post('/ship/prepare', headers=headers(key), json=body)
    assert r.status_code == 200 and 'PAPERS_CHANGED' not in blockers(r.json())


@pytest.mark.parametrize('fault', ['python', 'database'])
def test_a_fault_in_the_check_lets_the_shipment_go_and_is_logged(client, db_cursor, enforce, order, shipping, key, monkeypatch, caplog, fault):
    add(client, order, 4)
    print_both(client, order)
    note(db_cursor, order, 'Changed after printing')
    assert bill_of_lading.ship_blocker(db_cursor, order['id'])                # it would refuse

    def broken(cur, order_id):
        if fault == 'database':
            cur.execute('SELECT 1/0')                                         # the transaction is put back by the savepoint
        raise RuntimeError('the check itself is broken')
    monkeypatch.setattr(bill_of_lading, 'changed_papers', broken)
    with caplog.at_level(logging.ERROR):
        shipped = ship(client, order, shipping, key, 100)
    assert shipped['receipt_number'].startswith('SHP-')
    assert any(f"PAPERS_CHECK_FAILED order {order['id']}" in r.getMessage() for r in caplog.records)


def test_the_check_only_reads_and_takes_no_lock(db_cursor, enforce):
    source = ''.join(inspect.getsource(f) for f in (bill_of_lading.ship_blocker, bill_of_lading.changed_papers, bill_of_lading.paper_state,
                                                    bill_of_lading.slip_now, bill_of_lading._slip_same, bill_of_lading._last, bill_of_lading._shipped_since,
                                                    packing_list.slip_order, packing_list.slip_lots))
    for word in ('FOR UPDATE', 'FOR SHARE', 'FOR NO KEY', 'LOCK TABLE', 'advisory', 'INSERT', 'UPDATE ', 'DELETE'):
        assert word not in source, word
    assert 'order_notices._safely(' in inspect.getsource(bill_of_lading.ship_blocker)
    # The ship ticket asks right after it took the order row; the direct routes after theirs.
    ticket = inspect.getsource(ship_tickets.validate)
    assert ticket.index('order_tickets.load_order(cur,payload[\'order_id\'],lock=lock)') < ticket.index('bill_of_lading.ship_blocker(')
    core = inspect.getsource(main._ship_order_commit_core)
    assert core.index('FOR NO KEY UPDATE OF so') < core.index('bill_of_lading.ship_blocker(') and 'if ticket_id is None:' in core


def test_a_void_is_never_refused(client, db_cursor, enforce, order, shipping, key):
    add(client, order, 2)                                                     # the load of this truck: two of the four cases
    assert confirm(client, order).status_code == 201                          # issue 496: a short load ships only once confirmed
    print_both(client, order)
    ship(client, order, shipping, key, 50)
    assert states(look(client, order)) == {SLIP: 'shipped', BILL: 'none'}     # every pallet left with it
    db_cursor.execute('SELECT transaction_id FROM sales_order_shipments WHERE sales_order_line_id=%s', (order['line']['id'],))
    void = client.post(f"/void/{db_cursor.fetchone()['transaction_id']}", json={'reason': 'TEST wrong truck'}, headers=headers(key))
    assert void.status_code == 200, void.text
    # The pallets are back on the floor as they were printed: the papers of before are current again.
    assert states(look(client, order)) == {SLIP: 'current', BILL: 'current'}


# ───────────────────────── a partial shipment ─────────────────────────

def test_a_partial_shipment_is_not_blocked_and_the_rest_waits_for_new_papers(client, db_cursor, papers, order, shipping, key):
    """Without the shipment check (134 off) a pallet can stay on the floor after a shipment; the check is switched
    on below. With it on from the start, Ship follows the pallets and such a shipment is refused until the
    pallets are the load (tests/test_ship_from_pallets.py)."""
    add(client, order, 2)
    add(client, order, 2, pallet_number=2)
    print_both(client, order)
    ship(client, order, shipping, key, 50)                                    # the first pallet leaves: recorded, not blocked
    db_cursor.execute(UP.read_text())                                         # 134 from here on
    page = look(client, order)
    assert [p['pallet_number'] for p in page['pallets']] == [2]
    assert states(page) == {SLIP: 'changed', BILL: 'changed'}                 # a pallet is still on the floor: print again for the rest
    assert page['ready_source'] == 'pallets' and page['papers_prompt'] is True
    draft = prepare(client, order, shipping, key, 50)
    assert next(b for b in draft['blockers'] if b['code'] == 'PAPERS_CHANGED')['papers'] == [SLIP, BILL]
    print_both(client, order)
    assert look(client, order)['papers_prompt'] is False
    ship(client, order, shipping, key, 50)


def test_after_a_shipment_that_took_every_pallet_nothing_asks_for_a_reprint(client, db_cursor, enforce, order, shipping, key):
    add(client, order, 3)
    assert confirm(client, order).status_code == 201                          # going out short, three of four cases
    print_both(client, order)
    ship(client, order, shipping, key, 75)
    page = look(client, order)
    assert page['pallets'] == [] and states(page) == {SLIP: 'shipped', BILL: 'none'}
    assert page['papers_prompt'] is False and page['papers'][SLIP]['version'] == 1
    assert bill_of_lading.ship_blocker(db_cursor, order['id']) is None
    # The last case leaves later without a pallet entry: not blocked.
    ship(client, order, shipping, key, 25)


def test_a_slip_printed_after_a_shipment_is_watched_like_any_other(client, db_cursor, enforce, order, shipping, key):
    add(client, order, 3)
    assert confirm(client, order).status_code == 201
    ship(client, order, shipping, key, 75)
    assert printed(slip(client, order, headers=named('Arturo')))              # printed for what is left, after the shipment
    assert states(look(client, order))[SLIP] == 'current'
    note(db_cursor, order, 'Changed after printing')
    assert states(look(client, order))[SLIP] == 'changed'                     # not "shipped": this paper is newer than the shipment
    assert 'PAPERS_CHANGED' in blockers(prepare(client, order, shipping, key, 25))


# ───────────────────────── a pallet corrected at the door ─────────────────────────

def test_a_pallet_corrected_at_the_door_shows_print_again_at_once_and_ships_after_the_reprint(client, db_cursor, enforce, order, shipping, key):
    add(client, order, 3)
    add(client, order, 1, pallet_number=2)
    print_both(client, order)
    page = look(client, order)
    assert page['ready_source'] == 'pallets' and states(page) == {SLIP: 'current', BILL: 'current'} and page['papers_prompt'] is False
    # At the door the second pallet is wrong: Arturo takes its line out. The order is Ready and its papers are printed;
    # the entry is still allowed, and the answer says "print again" for both papers.
    wrong = page['pallets'][1]['lines'][0]['id']
    removed = remove(client, order, wrong, reason='Damaged at the door')
    assert removed.status_code == 201
    after = removed.json()
    assert states(after) == {SLIP: 'changed', BILL: 'changed'} and after['papers_enforced'] is True
    assert (after['status'], after['ready_source']) == ('short', None)        # B11: no longer Ready, the pallets are short
    assert after['papers_prompt'] is False                                    # the prompt is for a Ready order; the lines say "print again"
    assert next(b for b in prepare(client, order, shipping, key, 75)['blockers'] if b['code'] == 'PAPERS_CHANGED')['papers'] == [SLIP, BILL]
    # A good pallet is put in its place: Ready again, and FL asks for the papers.
    replaced = add(client, order, 1, pallet_number=3).json()
    assert replaced['ready_source'] == 'pallets' and replaced['papers_prompt'] is True
    assert states(replaced) == {SLIP: 'changed', BILL: 'changed'}
    print_both(client, order, who='Michael')
    page = look(client, order)
    assert states(page) == {SLIP: 'current', BILL: 'current'} and page['papers'][BILL]['version'] == 2 and page['papers_prompt'] is False
    ship(client, order, shipping, key, 100)


def test_a_pallet_put_back_exactly_as_it_was_needs_no_new_papers(client, db_cursor, enforce, order, shipping, key):
    add(client, order, 4)
    print_both(client, order)
    entry = look(client, order)['pallets'][0]['lines'][0]['id']
    assert states(remove(client, order, entry).json()) == {SLIP: 'changed', BILL: 'none'}
    assert states(add(client, order, 4).json()) == {SLIP: 'current', BILL: 'current'}       # the papers say what is on the floor
    ship(client, order, shipping, key, 100)


@pytest.mark.parametrize('path', ['ticket', 'direct'])
def test_while_the_office_has_not_chosen_ship_is_not_refused_for_papers_that_cannot_be_reprinted(client, db_cursor, enforce, order, shipping, key, path):
    """Cards B11 and B65 as they are: the order is no longer Ready, Arturo confirms "going out short", and
    with 131 the papers cannot be printed until Luz or Michael choose "ship as it is". Ship is never blocked
    by the office's choice: while the prints are locked, changed papers refuse nothing, in every ship path.

    Since the owner's decisions of 2026-12-18 (issues 419 and 429) this is the case of a load that was already
    short when its paper was printed (here the slip was printed for three of the four cases, not confirmed,
    before another case came off). A paper printed for a load that was Ready, a bill of lading or a packing
    slip, makes it the door case, where nothing is locked and Ship waits for the reprint:
    tests/test_short_at_door.py."""
    db_cursor.execute(UP_131.read_text())
    add(client, order, 2)
    add(client, order, 1, pallet_number=2)                                    # three of four cases: short, not confirmed
    assert printed(slip(client, order, headers=named('Arturo')))
    wrong = look(client, order)['pallets'][1]['lines'][0]['id']
    assert remove(client, order, wrong, reason='Damaged before loading').status_code == 201
    assert confirm(client, order).status_code == 201
    page = look(client, order)
    assert page['short_waiting'] is True and page['short_at_door'] is False and page['papers_prompt'] is False
    assert states(page) == {SLIP: 'changed', BILL: 'never'}
    assert slip(client, order, headers=named('Arturo')).status_code == 409 and bill(client, order).status_code == 409
    # Nothing is refused and the pages do not say that Ship waits: Arturo cannot reprint here.
    assert page['papers_enforced'] is False and detail(client, order, who='Arturo')['papers_enforced'] is False
    assert bill_of_lading.ship_blocker(db_cursor, order['id']) is None
    draft = prepare(client, order, shipping, key, 50)                         # what is on the pallets
    assert 'PAPERS_CHANGED' not in blockers(draft) and draft['can_commit'] is True
    if path == 'ticket':
        assert record(client, draft, key).status_code == 200                  # the ship ticket records, without the office
    else:
        direct = client.post(f"/sales/orders/{order['id']}/ship/commit", headers={'X-API-Key': key},
                             json={'lines': [{'line_id': order['line']['id'], 'quantity_lb': 50}]})
        assert direct.status_code == 200 and direct.json()['shipment_id'], direct.text


def test_once_the_office_chose_the_papers_can_be_reprinted_and_ship_waits_for_them(client, db_cursor, enforce, order, shipping, key):
    db_cursor.execute(UP_131.read_text())
    add(client, order, 2)
    add(client, order, 1, pallet_number=2)                                    # three of four cases: short, not confirmed
    assert printed(slip(client, order, headers=named('Arturo')))              # printed for a short load: not the door case
    wrong = look(client, order)['pallets'][1]['lines'][0]['id']
    assert remove(client, order, wrong, reason='Damaged before loading').status_code == 201
    # Not confirmed yet: the order is not "Ready, short", the prints are open, so the reprint is in Arturo's hands.
    assert look(client, order)['papers_enforced'] is True and 'PAPERS_CHANGED' in blockers(prepare(client, order, shipping, key, 50))
    assert confirm(client, order).status_code == 201
    assert 'PAPERS_CHANGED' not in blockers(prepare(client, order, shipping, key, 50))       # locked: nothing refused
    chosen = approve(client, order, who='Michael').json()
    assert chosen['papers_prompt'] is True and chosen['papers_enforced'] is True
    assert 'PAPERS_CHANGED' in blockers(prepare(client, order, shipping, key, 50))           # the prints are open again
    print_both(client, order)
    ship(client, order, shipping, key, 50)


def test_the_latest_slip_record_is_always_the_slip_printed_last(client, db_cursor, enforce, order, shipping, key):
    """Notes A are printed, then B, then A again within two minutes: the third print is a new record, not
    version 1 again, so the slip reads as current and Ship is not left waiting."""
    note(db_cursor, order, 'A')
    assert printed(slip(client, order, headers=named('Arturo')))
    assert printed(slip(client, order, headers=named('Arturo')))              # the same paper opened again: still one record
    assert [r['version'] for r in prints(db_cursor, order, SLIP)] == [1]
    note(db_cursor, order, 'B')
    assert printed(slip(client, order, headers=named('Arturo')))
    note(db_cursor, order, 'A')
    assert printed(slip(client, order, headers=named('Arturo')))
    rows = prints(db_cursor, order, SLIP)
    assert [r['version'] for r in rows] == [1, 2, 3] and rows[2]['order_fingerprint'] == rows[0]['order_fingerprint']
    page = look(client, order)
    assert page['papers'][SLIP]['state'] == 'current' and page['papers'][SLIP]['version'] == 3
    assert printed(slip(client, order, headers=named('Arturo')))              # and again at once: the latest record is reused
    assert len(prints(db_cursor, order, SLIP)) == 3
    assert bill_of_lading.ship_blocker(db_cursor, order['id']) is None
    ship(client, order, shipping, key, 100)


# ───────────────────────── two prints at the same moment never leave Ship blocked ─────────────────────────

def shipped_once(cur, order):
    """The shipments of the order and the pounds they took from stock."""
    cur.execute("""SELECT count(DISTINCT s.id) AS shipments, COALESCE(sum(tl.quantity_lb), 0) AS lb
                   FROM shipments s
                   JOIN (SELECT DISTINCT shipment_id, transaction_id FROM shipment_lines) sl ON sl.shipment_id = s.id
                   JOIN transaction_lines tl ON tl.transaction_id = sl.transaction_id
                   WHERE s.sales_order_id = %s""", (order['id'],))
    row = cur.fetchone()
    return row['shipments'], float(row['lb'])


def held_lock(order, document):
    """Another connection in the middle of printing `document` of the order: it holds that paper's print lock."""
    other = psycopg2.connect(conftest._TEST_URL)
    with other.cursor() as cur:
        cur.execute('SELECT pg_advisory_xact_lock(hashtext(%s), %s)', (bill_of_lading.LOCK_KEYS[document], order['id']))
    return other


def print_first(client, order, monkeypatch):
    """The first prints of both papers, without the print lock: every test here runs in one transaction that
    never ends, so a lock taken for these would still be held when another connection asks for it below."""
    real = bill_of_lading._lock
    monkeypatch.setattr(bill_of_lading, '_lock', lambda cur, order_id, document: None)
    print_both(client, order)
    monkeypatch.setattr(bill_of_lading, '_lock', real)


def test_a_slip_reprinted_while_a_bill_is_being_printed_is_recorded_and_the_same_draft_ships_once(client, db_cursor, enforce, order, shipping, key, monkeypatch):
    add(client, order, 4)
    print_first(client, order, monkeypatch)
    draft = prepare(client, order, shipping, key, 100)
    note(db_cursor, order, 'Changed after printing')                          # the notes print on the slip: it must be printed again
    assert record(client, draft, key).json()['detail']['error_code'] == 'PAPERS_CHANGED'
    other = held_lock(order, BILL)                                            # the bill's reprint is in progress on another connection
    try:
        started = time.monotonic()
        again = slip(client, order, headers=named('Arturo'))                  # the slip's reprint at the same moment
        assert time.monotonic() - started < 2                                 # it does not wait for the bill
        assert printed(again) and again.headers['x-fl-paper-recorded'] == 'yes' and ' ET by Arturo · version 2' in text(again)
        assert [row['version'] for row in prints(db_cursor, order) if row['document'] == SLIP] == [1, 2]
        assert states(look(client, order))[SLIP] == 'current'
        # The same Ship draft is retried while the other print still holds its lock: it records.
        done = record(client, draft, key)
        assert done.status_code == 200, done.text
    finally:
        other.rollback(); other.close()
    receipt = done.json()['receipt_number']
    assert receipt.startswith('SHP-') and shipped_once(db_cursor, order) == (1, -100.0)
    # Tapped once more (a lost answer): the same receipt, and stock is posted exactly once.
    replay = record(client, draft, key)
    assert replay.status_code == 200 and replay.json()['receipt_number'] == receipt and replay.json()['replayed'] is True
    assert shipped_once(db_cursor, order) == (1, -100.0)


def test_a_slip_that_could_not_be_recorded_says_so_and_ship_goes_on_after_the_next_print(client, db_cursor, enforce, order, shipping, key, monkeypatch):
    monkeypatch.setattr(bill_of_lading, 'SLIP_LOCK_WAIT', '300ms')
    add(client, order, 4)
    print_first(client, order, monkeypatch)
    draft = prepare(client, order, shipping, key, 100)
    note(db_cursor, order, 'Changed after printing')
    other = held_lock(order, SLIP)                                            # another slip of this order is being recorded
    try:
        opened = slip(client, order, headers=named('Arturo'))
        # The paper opens, but it does not pass for a recorded reprint: old footer, and the answer says so.
        assert printed(opened) and opened.headers['x-fl-paper-recorded'] == 'no'
        assert 'Generated by Factory Ledger |' in text(opened) and 'version' not in text(opened)
        assert [row['version'] for row in prints(db_cursor, order) if row['document'] == SLIP] == [1]
        page = look(client, order)
        assert states(page)[SLIP] == 'changed' and page['can_print_papers'] is True   # the Pallets page says "print it again" from this
        # Ship still waits, and its words say what to do.
        refused = record(client, draft, key)
        assert refused.status_code == 409 and refused.json()['detail']['message'] == TICKET_EN + ' Changed: packing slip.'
        assert refused.json()['detail']['message_es'] == TICKET_ES + ' Cambió: lista de empaque.'
        assert shipped_once(db_cursor, order) == (0, 0.0)
    finally:
        other.rollback(); other.close()
    # A moment later the slip is printed again and recorded; the same draft records, once.
    again = slip(client, order, headers=named('Arturo'))
    assert again.headers['x-fl-paper-recorded'] == 'yes' and ' ET by Arturo · version 2' in text(again)
    done = record(client, draft, key)
    assert done.status_code == 200, done.text
    assert shipped_once(db_cursor, order) == (1, -100.0)
    assert record(client, draft, key).json()['receipt_number'] == done.json()['receipt_number']
    assert shipped_once(db_cursor, order) == (1, -100.0)


def test_any_fault_in_the_slips_record_is_said_and_never_passes_for_a_reprint(client, db_cursor, enforce, order, monkeypatch, caplog):
    add(client, order, 4)
    print_both(client, order)
    note(db_cursor, order, 'Changed after printing')

    def broken(*args, **kwargs):
        raise RuntimeError('no record today')
    monkeypatch.setattr(bill_of_lading, '_insert', broken)
    with caplog.at_level(logging.WARNING):
        opened = slip(client, order, headers=named('Arturo'))
    assert printed(opened) and opened.headers['x-fl-paper-recorded'] == 'no' and 'Generated by Factory Ledger |' in text(opened)
    assert 'PAPER_NOT_RECORDED' in caplog.text
    assert states(look(client, order))[SLIP] == 'changed'
    # The header can be read by the order page from another origin.
    cors = client.get(f"/sales/orders/{order['id']}/packing-slip", headers={**named('Arturo'), 'Origin': 'https://example.test'})
    assert 'x-fl-paper-recorded' in cors.headers['access-control-expose-headers'].lower()


def test_the_refusal_always_says_what_to_do(db_cursor, enforce):
    assert bill_of_lading.CHANGED_EN.endswith('Print them again, then ship.')
    assert bill_of_lading.CHANGED_TICKET_EN.endswith("Print them again, then tap 'I printed them again. Check again'.")
    assert bill_of_lading.CHANGED_TICKET_ES.endswith("Imprímalos de nuevo y luego toque 'Ya los imprimí. Verificar otra vez'.")
    # The button the words name is the one on the ticket.
    ticket = (ROOT / 'dashboard/ledger-ticket.js').read_text()
    assert "ui.t('I printed them again. Check again','Ya los imprimí. Verificar otra vez')" in ticket
