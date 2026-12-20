"""Pallet entry for an order (migration 125; card B28).

Workers build the pallets and write a label on each (product, date). Arturo then enters into FL,
for each pallet: the product, the date read from the label and how many cases. FL compares what
is on the pallets with what the order still has to ship and shows every difference. Arturo fixes
the entry, or confirms that the order is going out short.

* A pallet entry is only a record. It never ships or closes the order, never moves stock and
  prints nothing. Only the Ship entry records what left.
* Until migration 130 it never sets the Ready tick. With 130 (card B11, `ready_from_pallets.py`)
  the order is Ready when its pallets match, or when "going out short" is confirmed for them, and
  every save here runs inside `order_notices.watch` so Luz is told.
* "Ordered" is what the order still has to ship: its lines that are not cancelled and not a
  service charge, minus posted shipments. Cases where the product has a case size, pounds otherwise.
* Entries are only added. A wrong one is taken out with a reason and stays on record.
* An entry that puts a product over the order is still saved: the comparison shows it.
* A shipment that still stands takes its pounds of each product from the pallet lines entered
  before it, the oldest first. What left stays on record and no longer counts; if the shipment
  is voided, it counts again. Pallet lines entered after a shipment are not touched by it.
* "Going out short" is kept with the comparison of that moment. Any later change to the pallets
  or to the order makes it old, and the page asks again. A pallet line entered after it ends it for
  good, also when the pallets come back to the very same lines (owner, 2026-12-20, issue 490): see
  `_confirmation`.
* With migration 131 (card B65, `ready_short.py`) an order that is Ready and going out short waits for
  Luz or Michael to choose "ship as it is"; until then its packing slip is not printed.
* With migration 133 (card B29, `bill_of_lading.py`) the bill of lading is printed from the pallets on the
  floor, and each print of it and of the packing slip is kept on record.
* Arturo enters; Michael may too (the same two as the Ready check). The backup floor person is
  not a named person in FL yet. Every signed-in person may look.

Off until migration 125's marker exists.
"""
import hashlib
import json
from datetime import date
from decimal import Decimal
from typing import Optional

from fastapi import Depends, HTTPException, Request
from pydantic import BaseModel, Field

import order_notices
import order_status
import purchase_requests
import ready_check
import ready_from_pallets
import ready_short
import bill_of_lading

MARKER = '125_order_pallets'
CHECKERS = ready_check.CHECKERS
MAX_QUANTITY = Decimal('99999')
EPS = Decimal('0.0001')

ROUTES = frozenset({('GET', '/sales/orders/{order_id}/pallets'), ('POST', '/sales/orders/{order_id}/pallets'),
                    ('POST', '/sales/orders/{order_id}/pallets/{entry_id}/remove'),
                    ('POST', '/sales/orders/{order_id}/pallets/confirm-short'),
                    # Card B65 (migration 131, ready_short.py): Luz or Michael choose "ship as it is".
                    ('POST', '/sales/orders/{order_id}/pallets/ship-as-is'),
                    # Card B29 (migration 133, bill_of_lading.py): the bill of lading, printed from the pallets.
                    ('POST', '/sales/orders/{order_id}/bill-of-lading')})

# Pounds each product of the order still has to ship (lines that count; posted shipments only).
ORDERED_SQL = f'''SELECT p.id AS product_id, p.name, p.case_size_lb,
        SUM(GREATEST(l.quantity_lb - {ready_check.SHIPPED_SQL}, 0)) AS left_lb
    FROM sales_order_lines l JOIN products p ON p.id=l.product_id
    WHERE l.sales_order_id=%s AND l.line_status <> 'cancelled' AND NOT COALESCE(p.is_service,false)
    GROUP BY p.id, p.name, p.case_size_lb ORDER BY p.name, p.id'''
# The name on the name screen (person_choices), not the account's stored name.
def _name(alias):
    return (f"COALESCE((SELECT pc.display_name FROM person_choices pc WHERE pc.actor_id={alias}.id "
            f"ORDER BY pc.sort_order LIMIT 1), {alias}.name)")


ENTRIES_SQL = f'''SELECT e.id, e.pallet_number, e.product_id, p.name AS product, p.case_size_lb, e.case_size_lb AS entry_case_size_lb,
        e.label_date, e.no_label_date,
        e.quantity, e.unit, e.entered_at, {_name('a')} AS entered_by, r.id AS removal_id, r.reason, r.removed_at, {_name('ra')} AS removed_by
    FROM order_pallet_entries e JOIN products p ON p.id=e.product_id JOIN actors a ON a.id=e.entered_by_actor_id
    LEFT JOIN order_pallet_removals r ON r.entry_id=e.id LEFT JOIN actors ra ON ra.id=r.removed_by_actor_id
    WHERE e.sales_order_id=%s ORDER BY e.pallet_number, e.id'''


# Each shipment of the order that still stands (posted only): when it was recorded and the pounds of each product.
SHIPMENTS_SQL = '''SELECT s.product_id, t.created_at AS at, SUM(ABS(tl.quantity_lb)) AS lb
    FROM (SELECT DISTINCT x.transaction_id, l.product_id FROM sales_order_lines l
          JOIN sales_order_shipments x ON x.sales_order_line_id=l.id WHERE l.sales_order_id=%s) s
    JOIN ledger_current_transactions ct ON ct.id=s.transaction_id AND ct.effective_status='posted' AND ct.type='ship'
    JOIN transactions t ON t.id=ct.id
    JOIN ledger_current_transaction_lines tl ON tl.transaction_id=s.transaction_id AND tl.product_id=s.product_id
    GROUP BY s.product_id, t.id, t.created_at ORDER BY t.created_at, t.id'''


def active(cur):
    cur.execute('SELECT 1 FROM migration_markers WHERE name=%s', (MARKER,))
    return cur.fetchone() is not None


def entry_on(cur):
    """For the pages that link to the Pallets page (the Ready check list and the order answer): whether pallet
    entry is switched on (migration 125). The link shows only then. False on any fault, in a savepoint, so
    neither answer ever fails because of it."""
    return order_notices._safely(cur, 'whether pallet entry is on', lambda: active(cur)) is True


def fail(status, code, en, es):
    raise HTTPException(status, {'error_code': code, 'message': en, 'message_es': es})


def require_checker(cur, me):
    if purchase_requests.who(cur, me) not in CHECKERS:
        fail(403, 'PALLETS_ARTURO_MICHAEL_ONLY', 'Only Arturo or Michael enter pallets. Nothing was recorded.',
             'Solo Arturo o Michael registran tarimas. No se registró nada.')


def _unit(case_size_lb):
    return 'cases' if case_size_lb and case_size_lb > 0 else 'lb'


def _num(value):
    """A number as plain text, the same for 2, 2.0 and 2.0000 (the stored comparison is compared as text)."""
    d = Decimal(value).quantize(EPS)
    return format(d.normalize(), 'f') if d else '0'


def _who_when(name, at):
    return {'by': name, 'at': at.isoformat()}


def compare(cur, order_id):
    """What the order still has to ship against what is on its pallets, product by product."""
    cur.execute(ORDERED_SQL, (order_id,))
    products = {}
    for r in cur.fetchall():
        products[r['product_id']] = {'product_id': r['product_id'], 'name': r['name'], 'unit': _unit(r['case_size_lb']),
                                     'case': r['case_size_lb'], 'left_lb': Decimal(r['left_lb'] or 0), 'pallet_lb': Decimal(0)}
    cur.execute(ENTRIES_SQL, (order_id,))
    entries = cur.fetchall()
    current, removed, left = [], [], []
    for e in entries:
        # Everything is compared in pounds: an entered case weighs what it weighed when it was entered,
        # whatever the product's case size is today.
        e['each_lb'] = Decimal(e['entry_case_size_lb']) if e['unit'] == 'cases' else Decimal(1)
        e['lb'] = e['on_floor_lb'] = Decimal(e['quantity']) * e['each_lb']
        if e['removal_id']:
            removed.append(e)
    # What left: each shipment that still stands takes its pounds of a product from the pallet lines
    # entered before it, the oldest first. Lines entered after a shipment are not touched by it.
    cur.execute(SHIPMENTS_SQL, (order_id,))
    for shipment in cur.fetchall():
        lb = Decimal(shipment['lb'] or 0)
        # A line removed after the shipment was still on the floor when the truck left, so it takes its share.
        for e in sorted((e for e in entries if e['product_id'] == shipment['product_id'] and e['entered_at'] <= shipment['at']
                         and (not e['removal_id'] or e['removed_at'] > shipment['at'])), key=lambda e: (e['entered_at'], e['id'])):
            took = min(lb, e['on_floor_lb'])
            e['on_floor_lb'] -= took
            lb -= took
            if lb <= EPS:
                break
    for e in entries:
        if not e['removal_id']:
            (current if e['on_floor_lb'] > EPS else left).append(e)   # nothing of it on the floor: it left
    for e in current:
        # A product taken off the order after it was put on a pallet still shows, as over.
        p = products.setdefault(e['product_id'], {'product_id': e['product_id'], 'name': e['product'], 'unit': _unit(e['case_size_lb']),
                                                  'case': e['case_size_lb'], 'left_lb': Decimal(0), 'pallet_lb': Decimal(0)})
        p['pallet_lb'] += e['on_floor_lb']
    for p in products.values():
        per = Decimal(p['case']) if p['unit'] == 'cases' else Decimal(1)
        p['ordered'], p['on_pallets'] = p['left_lb'] / per, p['pallet_lb'] / per
    # Shipped in full and not on a pallet: nothing left to compare.
    rows = [p for p in products.values() if p['ordered'] > EPS or p['on_pallets'] > EPS]
    for p in rows:
        p['difference'] = p['on_pallets'] - p['ordered']
    if not current:
        status = 'none'
    elif any(p['difference'] > EPS for p in rows):
        status = 'over'
    elif any(p['difference'] < -EPS for p in rows):
        status = 'short'
    else:
        status = 'matches'
    # What a confirmation is tied to: the numbers and the very pallet lines behind them.
    snapshot = {'products': [{'product_id': p['product_id'], 'unit': p['unit'], 'ordered': _num(p['ordered']),
                              'on_pallets': _num(p['on_pallets']), 'difference': _num(p['difference'])}
                             for p in sorted(rows, key=lambda p: p['product_id'])],
                'entries': sorted(e['id'] for e in current)}
    return rows, current, removed, status, snapshot, left


# ---------------------------------------------------------------------------
# Ship follows the pallets (rehearsal finding of 2026-12-18, issue 419)
# ---------------------------------------------------------------------------
SHIP_CODE = 'SHIP_NOT_AS_PALLETS'
SHIP_AGAIN_EN, SHIP_AGAIN_ES = 'I corrected the pallets. Check again', 'Ya corregí las tarimas. Verificar otra vez'
SHIP_LEAD_EN, SHIP_LEAD_ES = 'This ticket does not ship what is on the pallets.', 'Este envío no lleva lo que está en las tarimas.'
SHIP_BLOCK_EN = ('Nothing is recorded until they agree. Either change the quantity on the Ship form to what is on the pallets and '
                 f"prepare again, or correct the pallets on the Pallets page, print the papers again and tap '{SHIP_AGAIN_EN}'. "
                 'The office is not needed.')
SHIP_BLOCK_ES = ('No se registra nada hasta que coincidan. Cambie la cantidad en el formulario de Enviar a lo que está en las tarimas y '
                 f"prepare de nuevo, o corrija las tarimas en la página de Tarimas, imprima los papeles de nuevo y toque '{SHIP_AGAIN_ES}'. "
                 'No se necesita a la oficina.')
SHIP_WARN_EN = ('Check before you record: change the quantity on the Ship form to what is on the pallets and prepare again, or correct '
                'the pallets on the Pallets page and print the papers again. The office is not needed.')
SHIP_WARN_ES = ('Revise antes de registrar: cambie la cantidad en el formulario de Enviar a lo que está en las tarimas y prepare de '
                'nuevo, o corrija las tarimas en la página de Tarimas e imprima los papeles de nuevo. No se necesita a la oficina.')


def _load(cur, order_id):
    """The load of the order's next shipment as the papers print it: {product id: {'name', 'case', 'lb'}}, the
    pounds of each product on the pallets on the floor (`compare`: what left with a shipment that stands no
    longer counts). None when migration 125 is not applied or the order has no pallet line on the floor:
    such an order ships as it always did."""
    if not active(cur):
        return None
    rows, current, _removed, _status, _snapshot, _left = compare(cur, order_id)
    if not current:
        return None
    return {p['product_id']: {'name': p['name'], 'case': p['case'], 'lb': Decimal(p['pallet_lb'])} for p in rows}


def ship_fill(cur, order_id, lines):
    """For the order answer the Ship form reads: sets `on_pallets_lb` on each line that can still ship (a
    product by weight, not cancelled, not shipped in full): the pounds of its product on the pallets, never
    more than the line has left. Several lines of one product share the pallets in the order of the answer,
    each up to what it has left. Returns whether the pallets decide ("Fill all remaining quantities" then
    fills these amounts). False, and no line is touched, without migration 125, with no pallet line on the
    floor, or on a fault (in a savepoint: the order page never fails because of this)."""
    def work():
        load = _load(cur, order_id)
        if load is None:
            return None
        left = {product: row['lb'] for product, row in load.items()}
        amounts = {}
        for line in lines:
            if line.get('line_status') in ('cancelled', 'fulfilled') or line.get('is_service') or line.get('product_id') not in left:
                continue
            take = max(min(left[line['product_id']], Decimal(str(line.get('remaining_lb') or 0))), Decimal(0))
            left[line['product_id']] -= take
            amounts[line['line_id']] = float(take)
        return amounts
    amounts = order_notices._safely(cur, f'pallet amounts for Ship, order {order_id}', work)
    if amounts is None:
        return False
    for line in lines:
        if line['line_id'] in amounts:
            line['on_pallets_lb'] = amounts[line['line_id']]
    return True


def _ship_amount(pounds, case_lb):
    return ('nothing', 'nada') if pounds <= EPS else order_notices._amount(pounds, case_lb)


def ship_check(cur, order_id, ticket_lines):
    """Before a shipment of the order is prepared or recorded: None, or what differs between the ticket and
    the pallets. `ticket_lines`: [{'line_id', 'quantity_lb'}] as on the ticket. Per product by weight, in
    pounds (a case weighs what it weighed when it was entered), with the tolerance of the pallet comparison:
    a product differs when the ticket's pounds are not the pounds on the pallets, also when one of the two is
    nothing. An order with no pallet line on the floor is never checked.

    Returns {'code': SHIP_NOT_AS_PALLETS, 'enforced', 'products', 'message', 'message_es'}. `enforced`
    (migration 134, the shipment check): the caller refuses; otherwise the same finding is a warning. Reads
    only, in a savepoint: a fault is logged and answers None, so the check itself never stops a shipment."""
    def work():
        load = _load(cur, order_id)
        if load is None:
            return None
        cur.execute("""SELECT l.id, l.product_id, p.name, p.case_size_lb FROM sales_order_lines l JOIN products p ON p.id = l.product_id
                       WHERE l.sales_order_id = %s AND NOT COALESCE(p.is_service, false)""", (order_id,))
        of_line = {r['id']: r for r in cur.fetchall()}
        ticket = {}
        for line in ticket_lines or []:
            row = of_line.get(line.get('line_id'))
            if row:
                load.setdefault(row['product_id'], {'name': row['name'], 'case': row['case_size_lb'], 'lb': Decimal(0)})
                ticket[row['product_id']] = ticket.get(row['product_id'], Decimal(0)) + Decimal(str(line.get('quantity_lb') or 0))
        differs = [{'product_id': product, 'product': row['name'], 'case_size_lb': row['case'],
                    'on_pallets_lb': row['lb'], 'on_ticket_lb': ticket.get(product, Decimal(0))}
                   for product, row in load.items() if abs(row['lb'] - ticket.get(product, Decimal(0))) > EPS]
        if not differs:
            return None
        differs.sort(key=lambda d: (d['product'], d['product_id']))
        enforced = bill_of_lading.enforced(cur)
        en, es = [], []
        for d in differs:
            (pallets_en, pallets_es), (ticket_en, ticket_es) = (_ship_amount(d[k], d['case_size_lb']) for k in ('on_pallets_lb', 'on_ticket_lb'))
            en.append(f"{d['product']}: on the pallets {pallets_en}, on this ticket {ticket_en}.")
            es.append(f"{d['product']}: en las tarimas {pallets_es}, en este envío {ticket_es}.")
        return {'code': SHIP_CODE, 'enforced': enforced,
                'products': [{'product_id': d['product_id'], 'product': d['product'],
                              'on_pallets_lb': float(d['on_pallets_lb']), 'on_ticket_lb': float(d['on_ticket_lb'])} for d in differs],
                'message': ' '.join([SHIP_LEAD_EN, *en, SHIP_BLOCK_EN if enforced else SHIP_WARN_EN]),
                'message_es': ' '.join([SHIP_LEAD_ES, *es, SHIP_BLOCK_ES if enforced else SHIP_WARN_ES])}
    return order_notices._safely(cur, f'SHIP_PALLETS_CHECK_FAILED order {order_id}: the shipment goes on unchecked', work)


def ship_enforced(cur, order_id):
    """Whether a shipment of this order must be what is on the pallets: the shipment check is on (134) and the
    order has a pallet line on the floor. False on a fault (in a savepoint), like the check itself."""
    return bool(order_notices._safely(cur, f'SHIP_PALLETS_CHECK_FAILED order {order_id}: the shipment goes on unchecked',
                                      lambda: bill_of_lading.enforced(cur) and _load(cur, order_id) is not None))


def refuse_short_stock(cur, product_id, checked_lb, can_post_lb):
    """The shipment was checked against the pallets, and FL's stock plan supplies less than that: refused, so
    FL never posts less than the pallets and the papers say. Nothing is recorded."""
    cur.execute('SELECT name, case_size_lb FROM products WHERE id=%s', (product_id,))
    product = cur.fetchone()
    checked, can_post = Decimal(str(checked_lb)), max(Decimal(str(can_post_lb)), Decimal(0))
    (pallets_en, pallets_es), (post_en, post_es) = (_ship_amount(lb, product['case_size_lb']) for lb in (checked, can_post))
    en = (f"FL has less stock on file than the pallets hold. {product['name']}: on the pallets {pallets_en}, FL can post {post_en}. "
          'Nothing was recorded. Record the stock that is missing in FL first (a receipt, a make or a count), '
          'or correct the pallets to what FL has, then ship again.')
    es = (f"FL tiene menos inventario registrado que lo que hay en las tarimas. {product['name']}: en las tarimas {pallets_es}, "
          f'FL puede registrar {post_es}. No se registró nada. Registre primero en FL el inventario que falta (un recibo, una producción o un conteo), '
          'o corrija las tarimas a lo que FL tiene, y envíe de nuevo.')
    raise HTTPException(409, {'error_code': 'INSUFFICIENT_STOCK', 'message': f'{en} / {es}', 'product': product['name'],
                              'product_id': product_id, 'available_lb': float(can_post), 'needed_lb': float(checked)})


def _version(snapshot):
    """A short mark of the comparison a page shows; a confirmation must carry the one it saw."""
    return hashlib.sha256(json.dumps(snapshot, sort_keys=True).encode()).hexdigest()[:20]


def _entry(e):
    return {'id': e['id'], 'pallet_number': e['pallet_number'], 'product_id': e['product_id'], 'product': e['product'],
            'label_date': e['label_date'].isoformat() if e['label_date'] else None, 'no_label_date': e['no_label_date'],
            'quantity': float(e['quantity']), 'unit': e['unit'],
            # Part of this line already left with a shipment: how much of it is still on the floor.
            'on_floor': float(_num(e['on_floor_lb'] / e['each_lb'])) if 'on_floor_lb' in e else float(e['quantity']),
            'entered_by': e['entered_by'], 'entered_at': e['entered_at'].isoformat()}


def _pallets_changed_since(cur, order_id, moment):
    """A pallet line of the order was entered after `moment`. Lines are only added and taken out, and a line
    taken out never comes back (a pallet put back is a new line), so the pallets on the floor were different
    at some point after `moment` exactly when a line was entered after it, or when a line that counted then is
    gone (the stored comparison lists its lines, so that case no longer compares equal). Every pallet save and
    every confirmation holds the order row and takes its time from the clock, so the order of the times is the
    order of the saves."""
    cur.execute('SELECT 1 FROM order_pallet_entries WHERE sales_order_id=%s AND entered_at > %s LIMIT 1', (order_id, moment))
    return cur.fetchone() is not None


def _confirmation(cur, order_id, status, snapshot):
    """The last "going out short" (its row id too), only while it still stands. The one place that decides:
    Ready, the pages, the papers, the office step, the door rule and every notice ask here.

    It stands while the comparison is still the one that was confirmed AND the pallets did not change after
    it (owner, 2026-12-20, issue 490: "ask Arturo to confirm 'goes out short' again whenever the pallets
    changed since the confirmation"). A pallet put back and taken off again shows the same numbers and the
    same pallet lines as before, but it is not the load Arturo was looking at when he confirmed: the page
    asks again, and the new confirmation is a new record with its own notices. An order edited away and back,
    or a shipment voided and restored, changes no pallet line: the confirmation stands again as before."""
    if status != 'short':
        return None
    cur.execute(f'''SELECT k.id, k.differences, k.note, k.confirmed_at, {_name('a')} AS name FROM order_pallet_confirmations k
                   JOIN actors a ON a.id=k.confirmed_by_actor_id WHERE k.sales_order_id=%s ORDER BY k.id DESC LIMIT 1''', (order_id,))
    last = cur.fetchone()
    if not last:
        return None
    was = last['differences'] if not isinstance(last['differences'], str) else json.loads(last['differences'])
    if was != snapshot or _pallets_changed_since(cur, order_id, last['confirmed_at']):
        return None
    return {'id': last['id'], **_who_when(last['name'], last['confirmed_at']), 'note': last['note']}


def _confirmed(cur, order_id, status, snapshot):
    """Who confirmed "going out short" for this very comparison, when and the note; or None."""
    return _public(_confirmation(cur, order_id, status, snapshot))


def _public(confirmation):
    """A confirmation as the pages and notices get it: who, when and the note (no row id)."""
    return {k: v for k, v in confirmation.items() if k != 'id'} if confirmation else None


def view(cur, order_id, me):
    cur.execute('''SELECT so.id, so.order_number, c.name AS customer, so.customer_po, so.requested_ship_date, so.state
                   FROM sales_orders so JOIN customers c ON c.id=so.customer_id WHERE so.id=%s''', (order_id,))
    o = cur.fetchone()
    if not o:
        fail(404, 'ORDER_NOT_FOUND', 'FL cannot find this order. Go back to the orders list and open it again.',
             'FL no encuentra este pedido. Vuelve a la lista de pedidos y ábrelo otra vez.')
    rows, current, removed, status, snapshot, left = compare(cur, order_id)
    # In a savepoint: this page is also the answer of a pallet save, and a fault reading the Ready mark
    # must not undo that save. The pallets are shown and the page says that Ready could not be read.
    ready = ready_from_pallets.quietly(cur, f'reading Ready of order {order_id}',
                                       lambda: ready_from_pallets.source_of(cur, o['order_number']))
    ready_on, ready_source = ready or (None, None)
    # Read once: what the page shows of "going out short" (who, when, note), the id a "ship as it is"
    # must name, and the approval looked up for it all come from this one record (card B65).
    confirmation = _confirmation(cur, order_id, status, snapshot)
    # Issue 490: a "Ready, short" mark from a confirmation that no longer stands is shown as not Ready
    # (`ready_from_pallets.unconfirmed_short`, decided here from the one confirmation read above).
    unconfirmed = ready_source == ready_short.SHORT and o['state'] == 'open' and not confirmation and status != 'matches'
    if unconfirmed:
        ready_source = None
    pallets = {}
    for e in current:
        pallets.setdefault(e['pallet_number'], []).append(_entry(e))
    # Card B65: "Ready, short" waits for the office's "ship as it is" (migration 131). Read once, here.
    office = ready_short.for_page(cur, o, me, confirmation, ready_source)
    return {'available': True,
            'order': {'id': o['id'], 'order_number': o['order_number'], 'customer': o['customer'], 'customer_po': o['customer_po'],
                      'ship_date': o['requested_ship_date'].isoformat() if o['requested_ship_date'] else None, 'state': o['state']},
            'can_write': o['state'] == 'open' and purchase_requests.who(cur, me) in CHECKERS,
            'products': [{'product_id': p['product_id'], 'name': p['name'], 'unit': p['unit'],
                          'case_size_lb': float(p['case']) if p['unit'] == 'cases' else None, 'ordered': float(_num(p['ordered'])),
                          'on_pallets': float(_num(p['on_pallets'])), 'difference': float(_num(p['difference']))} for p in rows],
            'pallets': [{'pallet_number': n, 'lines': lines} for n, lines in sorted(pallets.items())],
            'removed': [{**_entry(e), 'reason': e['reason'], 'removed_by': e['removed_by'], 'removed_at': e['removed_at'].isoformat()}
                        for e in removed],
            'shipped': [_entry(e) for e in left],
            'status': status, 'version': _version(snapshot), 'short_confirmed': _public(confirmation),
            # Card B27: the order's one status and its words, from the same reads as the rest of this answer;
            # None if it could not be read just now.
            'order_status': ready_from_pallets.quietly(cur, f'reading the status of order {order_id}',
                                                       lambda: order_status.read(_API, cur, order_id, short={**office, 'unconfirmed': unconfirmed})),
            # Card B11: whether Ready comes from the pallets (migration 130) and, if this order is Ready that way, how.
            'ready_from_pallets': ready_on, 'ready_source': ready_source, 'ready_unavailable': ready is None,
            **office,
            # Card B29: whether the bill of lading can be printed from these pallets (migration 133).
            # Card B69: the state of each paper (never printed, current, changed since printed) and the prompt to print.
            **bill_of_lading.for_page(cur, order_id, o['state'], me),
            'next_pallet_number': min(max([e['pallet_number'] for e in current], default=0) + 1, 99)}


class Entry(BaseModel):
    pallet_number: int
    product_id: int
    label_date: Optional[date] = None
    no_label_date: bool = False
    quantity: Decimal
    unit: str = Field(..., max_length=10)                       # what the form showed: cases or lb
    case_size_lb: Optional[Decimal] = None                      # and the pounds in a case it showed
    client_request_id: str = Field(..., min_length=8, max_length=100)


class Removal(BaseModel):
    reason: str = Field(..., max_length=2000)
    client_request_id: str = Field(..., min_length=8, max_length=100)


class ShortConfirmation(BaseModel):
    note: Optional[str] = Field(default=None, max_length=2000)
    version: str = Field(..., min_length=1, max_length=64)      # the comparison the person saw
    client_request_id: str = Field(..., min_length=8, max_length=100)


def _used():
    fail(409, 'REQUEST_ID_USED', 'This entry was already sent for something else. Nothing was recorded. Refresh the page and enter it again.',
         'Este registro ya se envió para otra cosa. No se registró nada. Actualiza la página y regístralo otra vez.')


def _start(api, request, cur, order_id):
    """Who is writing, the switch, and the order row held so one change at a time reaches an order."""
    me = purchase_requests._me(api, request)
    require_checker(cur, me)
    if not active(cur):
        fail(409, 'PALLETS_UNAVAILABLE', 'Pallet entry is not switched on yet. Nothing was recorded. Keep your pallet notes and contact the office.',
             'El registro de tarimas aún no está activado. No se registró nada. Guarda tus notas de las tarimas y avisa a la oficina.')
    cur.execute('SELECT id, state FROM sales_orders WHERE id=%s FOR UPDATE', (order_id,))
    order = cur.fetchone()
    if not order:
        fail(404, 'ORDER_NOT_FOUND', 'FL cannot find this order. Nothing was recorded. Go back to the orders list and open it again.',
             'FL no encuentra este pedido. No se registró nada. Vuelve a la lista de pedidos y ábrelo otra vez.')
    return me, order


def _saved(api, cur, order_id, me):
    """After a pallet save: Ready follows the pallets (card B11; nothing until migration 130), then the page."""
    # In a savepoint: a fault in the rule is logged and the pallet entry stands. The page is read after it,
    # so what it says about Ready is what is on record.
    who = purchase_requests.who(cur, me)
    ready_from_pallets.quietly(cur, f'order {order_id}', lambda: ready_from_pallets.sync(cur, order_id, who, api=api, cause='pallets'))
    return {'replayed': False, **view(cur, order_id, me)}


def _open(order):
    if order['state'] != 'open':
        fail(409, 'ORDER_NOT_OPEN', 'This order is closed or cancelled. Nothing was recorded. Tell the office if it should still ship.',
             'Este pedido está cerrado o cancelado. No se registró nada. Avisa a la oficina si todavía debe salir.')


_API = None        # the main module, kept when the routes are registered: `view` hands it to order_status.read


def register_routes(app, api):
    global _API
    _API = api
    # Left out of the published API description on purpose: no GPT or connector may offer them.
    @app.get('/sales/orders/{order_id}/pallets', include_in_schema=False)
    def order_pallets(order_id: int, request: Request, _: bool = Depends(api.verify_api_key)):
        me = purchase_requests._me(api, request)
        with api.get_transaction() as cur:
            if not active(cur):
                return {'available': False, 'message': 'Pallet entry is not switched on yet.',
                        'message_es': 'El registro de tarimas aún no está activado.'}
            return view(cur, order_id, me)

    @app.post('/sales/orders/{order_id}/pallets', status_code=201, include_in_schema=False)
    def order_pallet_add(order_id: int, req: Entry, request: Request, _: bool = Depends(api.verify_api_key)):
        with api.get_transaction() as cur, order_notices.watch(api, cur, request, order_id=order_id):
            me, order = _start(api, request, cur, order_id)
            # The same Save sent twice is one entry.
            cur.execute('''SELECT sales_order_id, pallet_number, product_id, label_date, no_label_date, quantity, entered_by_actor_id,
                                  unit, case_size_lb
                           FROM order_pallet_entries WHERE client_request_id=%s''', (req.client_request_id,))
            before = cur.fetchone()
            if before:
                # The same Save means the same count in the same unit: "3 lb" is not a repeat of "3 cases of 25 lb".
                if tuple(before.values()) != (order_id, req.pallet_number, req.product_id, req.label_date, req.no_label_date,
                                              req.quantity, me['id'], req.unit, req.case_size_lb if req.unit == 'cases' else None):
                    _used()
                return {'replayed': True, **view(cur, order_id, me)}
            _open(order)
            if not 1 <= req.pallet_number <= 99:
                fail(422, 'PALLET_NUMBER_INVALID', 'The pallet number must be from 1 to 99. Nothing was recorded. Correct the number and save again.',
                     'El número de tarima debe ser de 1 a 99. No se registró nada. Corrige el número y guarda otra vez.')
            if (req.label_date is not None) == req.no_label_date:
                fail(422, 'LABEL_DATE_REQUIRED', 'Enter the date written on the pallet label, or choose "No date on label". Nothing was recorded.',
                     'Escribe la fecha de la etiqueta de la tarima, o elige "Sin fecha en la etiqueta". No se registró nada.')
            today = api.get_plant_now().date()
            if req.label_date:
                try:
                    oldest = today.replace(year=today.year - 2)
                except ValueError:                      # February 29
                    oldest = today.replace(year=today.year - 2, day=28)
                if req.label_date > today:
                    fail(422, 'LABEL_DATE_IN_FUTURE', 'The label date is after today. Nothing was recorded. Read the label again and correct the date.',
                         'La fecha de la etiqueta es posterior a hoy. No se registró nada. Lee la etiqueta otra vez y corrige la fecha.')
                if req.label_date < oldest:
                    fail(422, 'LABEL_DATE_TOO_OLD', 'The label date is more than 2 years ago. Nothing was recorded. Read the label again and correct the date.',
                         'La fecha de la etiqueta es de hace más de 2 años. No se registró nada. Lee la etiqueta otra vez y corrige la fecha.')
            rows = {p['product_id']: p for p in compare(cur, order_id)[0]}
            product = rows.get(req.product_id)
            if not product or product['ordered'] <= EPS:
                fail(409, 'PRODUCT_NOT_ON_ORDER', 'This product is not waiting to ship on this order. Nothing was recorded. Check the label and the order; tell the office if the order is wrong.',
                     'Este producto no está por salir en este pedido. No se registró nada. Revisa la etiqueta y el pedido; avisa a la oficina si el pedido está mal.')
            # The count means what the form said it means: 50 typed as pounds is never saved as 50 cases.
            shown = (req.unit, req.case_size_lb if req.unit == 'cases' else None)
            today_is = (product['unit'], Decimal(product['case']) if product['unit'] == 'cases' else None)
            if shown != today_is:
                fail(409, 'PRODUCT_PACKING_CHANGED', 'How this product is counted changed since this page was opened (cases or pounds, or the pounds in a case). Nothing was recorded. Refresh the page and enter the count again.',
                     'La forma de contar este producto cambió desde que se abrió esta página (cajas o libras, o las libras por caja). No se registró nada. Actualiza la página y escribe la cantidad otra vez.')
            if not req.quantity.is_finite() or req.quantity <= 0 or req.quantity > MAX_QUANTITY or req.quantity != req.quantity.quantize(EPS):
                fail(422, 'QUANTITY_INVALID', 'Enter how many are on the pallet, more than zero. Nothing was recorded.',
                     'Escribe cuántos hay en la tarima, más de cero. No se registró nada.')
            if product['unit'] == 'cases' and req.quantity != req.quantity.to_integral_value():
                fail(422, 'WHOLE_CASES_ONLY', 'Enter whole cases, with no decimals. Nothing was recorded. Count the cases and save again.',
                     'Escribe cajas completas, sin decimales. No se registró nada. Cuenta las cajas y guarda otra vez.')
            cur.execute('''INSERT INTO order_pallet_entries(sales_order_id, pallet_number, product_id, label_date, no_label_date, quantity, unit,
                                                            case_size_lb, entered_by_actor_id, client_request_id)
                           VALUES (%s,%s,%s,%s,%s,%s,%s,%s,%s,%s) ON CONFLICT (client_request_id) DO NOTHING RETURNING id''',
                        (order_id, req.pallet_number, req.product_id, req.label_date, req.no_label_date, req.quantity, product['unit'],
                         product['case'] if product['unit'] == 'cases' else None, me['id'], req.client_request_id))
            saved = cur.fetchone()
            if not saved:
                _used()
            api._record_actor_write(cur, request, 'order_pallet_entries', saved['id'])
            return _saved(api, cur, order_id, me)

    @app.post('/sales/orders/{order_id}/pallets/confirm-short', status_code=201, include_in_schema=False)
    def order_pallet_confirm_short(order_id: int, req: ShortConfirmation, request: Request, _: bool = Depends(api.verify_api_key)):
        note = (req.note or '').strip() or None
        with api.get_transaction() as cur, order_notices.watch(api, cur, request, order_id=order_id):
            me, order = _start(api, request, cur, order_id)
            cur.execute('SELECT sales_order_id, note, confirmed_by_actor_id, differences FROM order_pallet_confirmations WHERE client_request_id=%s',
                        (req.client_request_id,))
            before = cur.fetchone()
            if before:
                # The same Confirm means the same comparison: a later comparison sent under this number was never confirmed.
                was = before.pop('differences')
                was = json.loads(was) if isinstance(was, str) else was
                if tuple(before.values()) != (order_id, note, me['id']) or req.version != _version(was):
                    _used()
                return {'replayed': True, **view(cur, order_id, me)}
            _open(order)
            if note and len(note) > 500:
                fail(422, 'NOTE_TOO_LONG', 'The note is too long (500 characters at most). Nothing was recorded. Shorten it and confirm again.',
                     'La nota es demasiado larga (500 caracteres como máximo). No se registró nada. Acórtala y confirma otra vez.')
            _, _, _, status, snapshot, _ = compare(cur, order_id)
            if req.version != _version(snapshot):
                fail(409, 'PALLETS_CHANGED', 'The pallets or the order changed since this page was opened. Nothing was recorded. Refresh the page, look at the comparison again, and confirm only if it is still right.',
                     'Las tarimas o el pedido cambiaron desde que se abrió esta página. No se registró nada. Actualiza la página, revisa otra vez la comparación y confirma solo si sigue siendo correcta.')
            if status == 'none':
                fail(409, 'NO_PALLETS_ENTERED', 'No pallet is entered for this order yet. Nothing was recorded. Enter the pallets first.',
                     'Aún no hay tarimas registradas para este pedido. No se registró nada. Registra primero las tarimas.')
            if status == 'matches':
                fail(409, 'PALLETS_MATCH_ORDER', 'The pallets match the order: it is not going out short. Nothing was recorded.',
                     'Las tarimas coinciden con el pedido: no sale incompleto. No se registró nada.')
            if status == 'over':
                fail(409, 'PALLETS_OVER_ORDER', 'The pallets hold more than the order asks for. Nothing was recorded. Fix the entry first: remove the wrong line and enter it again.',
                     'Las tarimas tienen más de lo que pide el pedido. No se registró nada. Corrige primero el registro: quita la línea equivocada y regístrala otra vez.')
            if _confirmed(cur, order_id, status, snapshot):
                fail(409, 'SHORT_ALREADY_CONFIRMED', 'Going out short is already confirmed for these pallets. Nothing new was recorded. Refresh the page.',
                     'La salida incompleta ya está confirmada para estas tarimas. No se registró nada nuevo. Actualiza la página.')
            # A Ready mark left from a confirmation that no longer stands ends here first (Luz is told "no longer
            # Ready" for it), so the Ready of this confirmation is a new one with its own moment and notices.
            # Nothing happens in the usual case: a short load nobody confirmed is not Ready.
            ready_from_pallets.quietly(cur, f'order {order_id}', lambda: ready_from_pallets.sync(
                cur, order_id, purchase_requests.who(cur, me), api=api, cause='pallets'))
            cur.execute('''INSERT INTO order_pallet_confirmations(sales_order_id, confirmed_by_actor_id, note, differences, client_request_id)
                           VALUES (%s,%s,%s,%s::jsonb,%s) ON CONFLICT (client_request_id) DO NOTHING RETURNING id''',
                        (order_id, me['id'], note, json.dumps(snapshot), req.client_request_id))
            saved = cur.fetchone()
            if not saved:
                _used()
            api._record_actor_write(cur, request, 'order_pallet_confirmations', saved['id'])
            return _saved(api, cur, order_id, me)

    @app.post('/sales/orders/{order_id}/pallets/{entry_id}/remove', status_code=201, include_in_schema=False)
    def order_pallet_remove(order_id: int, entry_id: int, req: Removal, request: Request, _: bool = Depends(api.verify_api_key)):
        reason = req.reason.strip()
        with api.get_transaction() as cur, order_notices.watch(api, cur, request, order_id=order_id):
            me, order = _start(api, request, cur, order_id)
            cur.execute('SELECT entry_id, reason, removed_by_actor_id FROM order_pallet_removals WHERE client_request_id=%s',
                        (req.client_request_id,))
            before = cur.fetchone()
            if before:
                if tuple(before.values()) != (entry_id, reason, me['id']):
                    _used()
                return {'replayed': True, **view(cur, order_id, me)}
            _open(order)
            if not 3 <= len(reason) <= 500:
                fail(422, 'REMOVE_REASON_REQUIRED', 'Say in a few words why this line is removed (3 to 500 characters). Nothing was changed.',
                     'Di en pocas palabras por qué se quita esta línea (de 3 a 500 caracteres). No se cambió nada.')
            cur.execute('''SELECT e.sales_order_id, r.id AS removal_id FROM order_pallet_entries e
                           LEFT JOIN order_pallet_removals r ON r.entry_id=e.id WHERE e.id=%s''', (entry_id,))
            entry = cur.fetchone()
            if not entry:
                fail(404, 'PALLET_ENTRY_NOT_FOUND', 'FL cannot find this pallet line. Nothing was changed. Refresh the page.',
                     'FL no encuentra esta línea de tarima. No se cambió nada. Actualiza la página.')
            if entry['sales_order_id'] != order_id:
                fail(409, 'PALLET_ENTRY_OTHER_ORDER', 'This pallet line belongs to another order. Nothing was changed. Open that order to remove it.',
                     'Esta línea de tarima es de otro pedido. No se cambió nada. Abre ese pedido para quitarla.')
            if entry['removal_id']:
                fail(409, 'PALLET_ENTRY_ALREADY_REMOVED', 'This pallet line was already removed. Nothing was changed. Refresh the page.',
                     'Esta línea de tarima ya se quitó. No se cambió nada. Actualiza la página.')
            cur.execute('''INSERT INTO order_pallet_removals(entry_id, reason, removed_by_actor_id, client_request_id)
                           VALUES (%s,%s,%s,%s) ON CONFLICT (client_request_id) DO NOTHING RETURNING id''',
                        (entry_id, reason, me['id'], req.client_request_id))
            saved = cur.fetchone()
            if not saved:
                _used()
            api._record_actor_write(cur, request, 'order_pallet_removals', saved['id'])
            return _saved(api, cur, order_id, me)

    ready_short.register_routes(app, api)             # card B65: POST .../pallets/ship-as-is
    bill_of_lading.register_routes(app, api)          # card B29: POST /sales/orders/{order_id}/bill-of-lading
