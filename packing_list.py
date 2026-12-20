"""Packing list made from the pallet entry (card B13; needs migration 125, `pallet_entry.py`).

The packing slip (`main.py::def generate_packing_slip`) asks `build` what to print. `build` answers
None, and the slip stays exactly as it was, when pallet entry is off or the order has no pallet line
(neither on the floor nor left with a shipment). Otherwise it answers, as plain text ready to draw:

* `rows`, one per product, with ORDERED and SHIPPED.
  - ORDERED is the whole quantity on the order's lines of that product (cancelled lines left out).
  - A case count is printed only with the case weight that was saved at the time, never with the
    product's case size of today: ORDERED and what left use the weight saved on the order line,
    the pallets use the weight saved on each pallet line. Where the lines of a product do not agree
    on one case weight, saved none, or were entered in pounds, the slip prints pounds only.
  - SHIPPED, while no shipment of the order stands, is what is on the pallets now.
  - SHIPPED, once a shipment stands, is only what really left with the shipments that stand, all of
    them together. Pallets still on the floor for a later load are NOT added to it: they have not
    left. They are listed in `pallets`, and the slip heads that list "not shipped yet".
  - A service line (a pallet charge, freight) shows its count in both columns, as the slip always did.
* `pallets`: the pallet lines on the floor (pallet number, product, the date on the label, count).
* `pallets_left`: the pallet lines, or the part of one, that left with a shipment that stands.
  - A line removed after a shipment took part of it keeps that part here: it left. What was removed
    with it is not on the floor and is printed nowhere. Its label date is not printed as read from a
    label, because the line was removed as wrong: the block says the entry was removed instead.
* `notes`: "going out short" when it was confirmed for this very comparison, and a warning when the
  pallets hold more than the order.
* With `only_shipment` (card B65, `ready_short.print_rule`): the slip of one recorded shipment while the
  order waits for the office. SHIPPED is only what left on that shipment; `pallets`, `pallets_left` and
  the notes about the load on the floor are left out, and one note says so.

A label date is a date read from a pallet label. It is never a lot code and is never printed as one;
the LOT # column stays with the slip's own rule (before shipping the lots Ship would suggest: oldest first, or with
every pallet dated the lots made on the label dates first, `pallet_lots.py`; real lots after).
That rule and the slip's order header live here too (`slip_order`, `slip_lots`), so the slip and the paper
state of card B69 (`bill_of_lading.slip_now`) read the same data. This module only reads.
"""
import math
from datetime import datetime
from decimal import Decimal
from zoneinfo import ZoneInfo

import pallet_entry
import pallet_lots

PLANT_TIMEZONE = ZoneInfo('America/New_York')
# CNS as printed at the top of the packing slip; the bill of lading (bill_of_lading.py) names the same shipper.
COMPANY = ('CNS Confectionery Products LLC', '33 Hook Road', 'Bayonne, NJ 07002 US', '(201) 823-1400', 'miriam@cnscoinc.com')
NO_DATE = 'No date on label'
NOT_ORDERED = 'Not on the order'
REMOVED_LABEL = 'Entry removed, label not verified'
OVER_NOTE = 'The pallets hold more than the order. Correct the pallet entry before shipping.'
# The same words the slip uses to spot a charge line on an order from before the unit was stored.
NON_WEIGHT_KEYWORDS = ('pallet', 'freight', 'delivery', 'surcharge', 'charge', 'fee')

# The case weight the order line itself saved, never the product's case size of today. A line ordered by the
# pound has none. An older line with no saved weight (migration 057 allows it) but with its own count of cases
# gives pounds per case from its own two numbers; without that count the slip prints pounds only.
LINES_SQL = '''SELECT sol.product_id, p.name, sol.quantity_lb, sol.ordered_quantity,
        CASE WHEN sol.ordered_unit = 'lb' THEN NULL
             WHEN sol.ordered_case_weight_lb > 0 THEN sol.ordered_case_weight_lb
             WHEN sol.ordered_unit IN ('case', 'cases') AND sol.ordered_quantity > 0 THEN sol.quantity_lb / sol.ordered_quantity
        END AS case_size_lb,
        COALESCE(p.is_service, false) AS is_service
    FROM sales_order_lines sol JOIN products p ON p.id = sol.product_id
    WHERE sol.sales_order_id = %s AND sol.line_status != 'cancelled' ORDER BY sol.id'''
# Pounds of each product that left with the order's shipments that stand (the slip's own shipment records).
SHIPPED_SQL = '''SELECT tl.product_id, p.name, SUM(ABS(tl.quantity_lb)) AS lb
    FROM ledger_current_transaction_lines tl
    JOIN ledger_current_transactions t ON t.id = tl.transaction_id AND t.effective_status = 'posted'
    JOIN products p ON p.id = tl.product_id
    WHERE tl.transaction_id IN (SELECT sl.transaction_id FROM shipment_lines sl JOIN shipments s ON s.id = sl.shipment_id
                                WHERE s.sales_order_id = %s)
      AND (%s::bigint IS NULL OR tl.transaction_id IN (SELECT sl.transaction_id FROM shipment_lines sl WHERE sl.shipment_id = %s))
      AND tl.quantity_lb != 0
    GROUP BY tl.product_id, p.name ORDER BY p.name, tl.product_id'''
ONE_SHIPMENT_NOTE = 'This slip shows only what left with this shipment.'


def _count(number, unit):
    text = pallet_entry._num(number)
    return f"{text} {'case' if unit == 'cases' and text == '1' else unit}"


def quantity_text(lb, case_size_lb):
    """Pounds as the slip prints them: cases with the pounds beside them, or pounds alone without a case size."""
    lb = Decimal(lb)
    if case_size_lb and case_size_lb > 0:
        return f"{_count(lb / Decimal(case_size_lb), 'cases')} ({pallet_entry._num(lb)} lb)"
    return _count(lb, 'lb')


def _one(values):
    """The one case weight every line agrees on, or None: then only pounds are printed."""
    values = {Decimal(v) if v and v > 0 else None for v in values}
    return values.pop() if len(values) == 1 else None


def _pallet_row(e, lb):
    # A removed line was taken out as wrong: its label date is never printed as a date read from a label.
    label = REMOVED_LABEL if e['removal_id'] else e['label_date'].isoformat() if e['label_date'] else NO_DATE
    return {'pallet_number': e['pallet_number'], 'product': e['product'], 'label_date': label,
            'count': _count(lb / e['each_lb'], e['unit'])}


def lots_by_product(line_allocations):
    """The slip's lot lines grouped as the slip with pallets prints them: under their product, in the order
    they were found. The renderer (`main.py::def generate_packing_slip`) and the slip's fingerprint
    (`bill_of_lading.slip_shown`) both read this, so they cannot drift apart."""
    grouped = {}
    for alloc in line_allocations:
        grouped.setdefault(alloc['product_name'], []).append(alloc)
    return grouped


def build(cur, order_id, only_shipment=None):
    """What the slip prints from the pallet entry, or None when the slip stays as it was.

    `only_shipment` (card B65): the slip of one recorded shipment, opened through its signed link while
    the order waits for the office's "ship as it is". SHIPPED is then only what left on that shipment,
    and nothing of the load still on the floor is printed: no pallet block, no "going out short"."""
    if not pallet_entry.active(cur):
        return None
    _compared, current, removed, status, snapshot, left = pallet_entry.compare(cur, order_id)
    # A line removed after a shipment that stands took part of it: that part left, whatever was removed later.
    removed_left = [e for e in removed if e['lb'] - e['on_floor_lb'] > pallet_entry.EPS]
    if not current and not left and not removed_left:
        return None
    cur.execute(LINES_SQL, (order_id,))
    products = {}
    for line in cur.fetchall():
        legacy_charge = line['ordered_quantity'] is None and any(k in line['name'].lower() for k in NON_WEIGHT_KEYWORDS)
        p = products.setdefault(line['product_id'], {'product_id': line['product_id'], 'product': line['name'], 'cases': [],
                                                     'service': False, 'ordered_lb': Decimal(0), 'count': Decimal(0)})
        p['service'] = p['service'] or line['is_service'] or legacy_charge
        p['cases'].append(line['case_size_lb'])
        p['ordered_lb'] += Decimal(line['quantity_lb'])
        p['count'] += Decimal(line['ordered_quantity'] if line['ordered_quantity'] is not None else line['quantity_lb'])
    cur.execute(SHIPPED_SQL, (order_id, only_shipment, only_shipment))
    shipped = {r['product_id']: r for r in cur.fetchall()}
    # On the pallets now, per product: the pounds on the floor and the case weight saved on each pallet line.
    on_pallets = {}
    if only_shipment is not None:
        current = []                          # what is on the floor now is not on this shipment's slip
    for e in current:
        p = on_pallets.setdefault(e['product_id'], {'product_id': e['product_id'], 'name': e['product'], 'lb': Decimal(0), 'cases': []})
        p['lb'] += e['on_floor_lb']
        p['cases'].append(e['each_lb'] if e['unit'] == 'cases' else None)
    # A product that shipped, or sits on a pallet, without a line on the order still shows: nothing is hidden.
    for extra in sorted(list(shipped.values()) + list(on_pallets.values()), key=lambda r: (r['name'], r['product_id'])):
        products.setdefault(extra['product_id'], {'product_id': extra['product_id'], 'product': extra['name'], 'cases': [None],
                                                  'service': False, 'ordered_lb': None, 'count': None})
    after_shipment = bool(shipped) or only_shipment is not None
    rows = []
    for p in products.values():
        order_case = _one(p['cases'])
        if p['service']:
            ordered = shipped_text = pallet_entry._num(p['count'])
        else:
            ordered = NOT_ORDERED if p['ordered_lb'] is None else quantity_text(p['ordered_lb'], order_case)
            if after_shipment:
                shipped_text = quantity_text(shipped[p['product_id']]['lb'] if p['product_id'] in shipped else 0, order_case)
            elif p['product_id'] in on_pallets:
                shipped_text = quantity_text(on_pallets[p['product_id']]['lb'], _one(on_pallets[p['product_id']]['cases']))
            else:
                shipped_text = quantity_text(0, order_case)
        rows.append({'product_id': p['product_id'], 'product': p['product'], 'ordered': ordered, 'shipped': shipped_text})
    notes = []
    confirmed = pallet_entry._confirmed(cur, order_id, status, snapshot)
    if confirmed:
        day = datetime.fromisoformat(confirmed['at']).astimezone(PLANT_TIMEZONE).date().isoformat()
        notes.append(f"Going out short, confirmed by {confirmed['by']} on {day}")
    if status == 'over':
        notes.append(OVER_NOTE)
    place = lambda e: (e['pallet_number'], e['id'])
    if only_shipment is not None:
        # Which pallet lines left on which shipment is not kept apart, so no pallet block is printed either.
        return {'after_shipment': True, 'status': status, 'rows': rows, 'notes': [ONE_SHIPMENT_NOTE], 'pallets': [], 'pallets_left': [],
                'pallet_version': None}             # no pallet is on this slip, and it is never recorded
    return {'after_shipment': after_shipment, 'status': status, 'rows': rows, 'notes': notes,
            # The comparison these numbers come from, for the print record (bill_of_lading.py); None with no pallet on the floor.
            'pallet_version': pallet_entry._version(snapshot) if status != 'none' else None,
            'pallets': [_pallet_row(e, e['on_floor_lb']) for e in sorted(current, key=place)],
            'pallets_left': [_pallet_row(e, e['lb'] - e['on_floor_lb']) for e in sorted(current + left + removed_left, key=place)
                             if e['lb'] - e['on_floor_lb'] > pallet_entry.EPS]}


def slip_order(cur, order_id):
    """The packing slip's order header and customer, or None. `main.py::def generate_packing_slip` and the
    paper state of card B69 (`bill_of_lading.py::def slip_now`) both read the slip's data here."""
    cur.execute("""
        SELECT so.id, so.order_number, so.order_date, so.requested_ship_date,
               so.status, so.notes, so.state, so.customer_po,
               c.name AS customer_name, c.address AS customer_address
        FROM sales_orders so
        JOIN customers c ON c.id = so.customer_id
        WHERE so.id = %s
    """, (order_id,))
    return cur.fetchone()


def slip_po(order):
    """The customer's purchase order number as the packing slip prints it under PURCHASE ORDER: '' when the
    order has none (then the slip prints the order's note there, as it always did)."""
    return (order.get('customer_po') or '').strip()


def slip_address(order, missing):
    """The customer's address as the packing slip prints it, or `missing` (the bill of lading's words) when
    there is none; blank space is no address, as on the bill (`bill_of_lading.ship_to_missing`)."""
    address = order['customer_address'] or ''
    return address if address.strip() else missing


def slip_lots(api, cur, order_id, forecast=True, only_shipment=None, by_label_date=True):
    """(the order's lines, the slip's lot lines, whether a shipment of the order stands).

    The slip's own rule, moved here unchanged from `main.py::def generate_packing_slip` so the paper state of
    card B69 reads the same data: once a shipment stands, the lots that really left; before that, a forecast
    of the oldest lots in stock. `forecast=False` leaves the forecast out (no lot lines before a shipment):
    the paper state does not depend on which lots are in stock today. `only_shipment` (card B65,
    `ready_short.print_rule`): only the lots that left on that one shipment; only the slip route passes it, for a
    signed link while the order waits. The paper state never does: it compares the slip of the whole order.
    `by_label_date=False`: the forecast as it was before issue 490, the oldest lots only; only the paper state asks
    for it, to read a print record from before card B69 (`bill_of_lading._slip_same`)."""
    # ── Fetch order lines ──
    cur.execute("""
        SELECT sol.id, sol.product_id, p.name AS product_name,
               sol.quantity_lb, sol.quantity_shipped_lb,
               p.case_size_lb, sol.line_status, sol.ordered_quantity,
               COALESCE(p.is_service, false) AS is_service
        FROM sales_order_lines sol
        JOIN products p ON p.id = sol.product_id
        WHERE sol.sales_order_id = %s AND sol.line_status != 'cancelled'
        ORDER BY sol.id
    """, (order_id,))
    lines = cur.fetchall()

    # ── Lot allocation: actual shipment data or FIFO preview ──
    line_allocations = []

    # Check if this order has committed shipment records
    cur.execute("""
        SELECT s.id
        FROM shipments s
        JOIN shipment_lines sl ON sl.shipment_id = s.id
        JOIN ledger_current_transactions t ON t.id = sl.transaction_id
        WHERE s.sales_order_id = %s
          AND t.effective_status = 'posted'
        LIMIT 1
    """, (order_id,))
    has_shipments = cur.fetchone() is not None

    if has_shipments:
        # ── Post-shipment: pull actual lot allocations from shipment records ──
        cur.execute("""
            SELECT p.name AS product_name, p.case_size_lb,
                   l.lot_code, l.supplier_lot_code,
                   ABS(tl.quantity_lb) AS quantity_lb
            FROM shipment_lines sl
            JOIN ledger_current_transactions t ON t.id = sl.transaction_id
                AND t.effective_status = 'posted'
            JOIN ledger_current_transaction_lines tl ON tl.transaction_id = sl.transaction_id
            JOIN lots l ON l.id = tl.lot_id
            JOIN products p ON p.id = tl.product_id
            WHERE sl.shipment_id IN (
                SELECT s.id FROM shipments s WHERE s.sales_order_id = %s
            )
            AND (%s::bigint IS NULL OR sl.shipment_id = %s)
            AND tl.quantity_lb != 0
            ORDER BY p.name, l.created_at ASC
        """, (order_id, only_shipment, only_shipment))
        shipped_lots = cur.fetchall()

        for row in shipped_lots:
            product_name = row['product_name']
            case_size = float(row['case_size_lb']) if row['case_size_lb'] else None
            qty = float(row['quantity_lb'])

            product_lower = product_name.lower()
            non_weight_keywords = ('pallet', 'freight', 'delivery', 'surcharge', 'charge', 'fee')
            is_non_weight = any(kw in product_lower for kw in non_weight_keywords)

            if is_non_weight:
                qty_display = str(int(qty)) if qty == int(qty) else str(qty)
            elif case_size and case_size > 0:
                cases = round(qty / case_size)
                qty_display = f"{qty:g} lb \u00b7 {cases} units"
            else:
                qty_display = f"{qty:g} lb"

            line_allocations.append({
                "product_name": product_name,
                "lot_code": row['lot_code'],
                "supplier_lot_code": row['supplier_lot_code'],
                "qty_display": qty_display
            })

        # Include non-weight order lines that may not have shipment lot records
        shipped_product_names = {r['product_name'] for r in shipped_lots}
        for line in lines:
            product_name = line['product_name']
            product_lower = product_name.lower()
            non_weight_keywords = ('pallet', 'freight', 'delivery', 'surcharge', 'charge', 'fee')
            is_non_weight = (line['is_service'] if line['ordered_quantity'] is not None else
                             line['is_service'] or any(kw in product_lower for kw in non_weight_keywords))
            if is_non_weight and product_name not in shipped_product_names:
                count = float(line['ordered_quantity'] if line['ordered_quantity'] is not None else line['quantity_lb'])
                qty_display = f"{count:g}"
                line_allocations.append({
                    "product_name": product_name,
                    "lot_code": "N/A",
                    "qty_display": qty_display
                })

    elif forecast:
        # ── Pre-shipment: FIFO lot allocation preview ──
        # Issue 490 (owner, 2026-12-20): when every pallet of the order carries a label date, the forecast shows the
        # lots and pounds Ship's draft shows for what is on the pallets (pallet_lots.py::def plans, the function the
        # draft asks too): for those lines the pounds of this shipment, not the whole line. {} for every other order.
        by_label = pallet_lots.for_slip(api, cur, order_id) if by_label_date else {}
        for line in lines:
            product_name = line['product_name']
            qty_lb = float(line['quantity_lb'])
            remaining_lb = qty_lb - float(line['quantity_shipped_lb'])
            case_size = float(line['case_size_lb']) if line['case_size_lb'] else None

            # Detect non-weight items
            product_lower = product_name.lower()
            non_weight_keywords = ('pallet', 'freight', 'delivery', 'surcharge', 'charge', 'fee')
            is_non_weight = (line['is_service'] if line['ordered_quantity'] is not None else
                             line['is_service'] or any(kw in product_lower for kw in non_weight_keywords))

            if is_non_weight:
                count = float(line['ordered_quantity'] if line['ordered_quantity'] is not None else line['quantity_lb'])
                qty_display = f"{count:g}"
                line_allocations.append({
                    "product_name": product_name,
                    "lot_code": "N/A",
                    "qty_display": qty_display
                })
                continue

            # Query FIFO lots
            cur.execute(f"""
                SELECT l.id, l.lot_code, l.supplier_lot_code,
                       COALESCE(SUM(tl.quantity_lb), 0) AS available
                FROM lots l
                LEFT JOIN {api.POSTED_LINES} tl ON tl.lot_id = l.id
                WHERE l.product_id = %s
                GROUP BY l.id
                HAVING COALESCE(SUM(tl.quantity_lb), 0) > 0
                ORDER BY COALESCE(l.received_at, l.created_at) ASC
            """, (line['product_id'],))
            lots = cur.fetchall()

            remaining_need = remaining_lb if remaining_lb > 0 else qty_lb
            if line['id'] in by_label:
                lots, remaining_need = by_label[line['id']]['lots'], by_label[line['id']]['need_lb']
                if remaining_need <= 0:
                    continue                                    # nothing of this line is on the pallets: no lot rows
            allocated = False
            for lot in lots:
                if remaining_need <= 0:
                    break
                avail = float(lot['available'])
                take = min(avail, remaining_need)
                qty_display_val = take
                if case_size and case_size > 0:
                    cases = round(take / case_size)
                    qty_display = f"{take:g} lb \u00b7 {cases} units"
                else:
                    qty_display = f"{take:g} lb"
                line_allocations.append({
                    "product_name": product_name,
                    "lot_code": lot['lot_code'],
                    "supplier_lot_code": lot['supplier_lot_code'],
                    "qty_display": qty_display
                })
                remaining_need -= take
                allocated = True

            if remaining_need > 0:
                # Shortfall — show INSUFFICIENT row
                if case_size and case_size > 0:
                    short_cases = math.ceil(remaining_need / case_size)
                    qty_display = f"{remaining_need:g} lb \u00b7 {short_cases} units"
                else:
                    qty_display = f"{remaining_need:g} lb"
                insufficient_entry = {
                    "product_name": product_name,
                    "lot_code": "INSUFFICIENT",
                    "qty_display": qty_display
                }
                # Check if unpacked batch inventory exists for this FG product.
                # If /make was run but /pack was not, batch inventory sits idle
                # while the FG SKU shows zero on-hand.
                cur.execute(f"""
                    SELECT p2.name AS batch_name,
                           COALESCE(SUM(tl.quantity_lb), 0) AS batch_available
                    FROM products p
                    JOIN products p2 ON p2.id = p.parent_batch_product_id
                    JOIN lots l ON l.product_id = p2.id
                    JOIN {api.POSTED_LINES} tl ON tl.lot_id = l.id
                    WHERE p.id = %s AND p.parent_batch_product_id IS NOT NULL
                    GROUP BY p2.name
                    HAVING COALESCE(SUM(tl.quantity_lb), 0) > 0
                """, (line['product_id'],))
                batch_row = cur.fetchone()
                if batch_row:
                    batch_avail = float(batch_row['batch_available'])
                    insufficient_entry["batch_hint"] = (
                        f"Note: {batch_avail:g} lb of {batch_row['batch_name']} is available "
                        f"— run /pack to convert to finished goods."
                    )
                line_allocations.append(insufficient_entry)
            elif not allocated:
                # No lots at all
                if case_size and case_size > 0:
                    cases = round(qty_lb / case_size)
                    qty_display = f"{qty_lb:g} lb \u00b7 {cases} units"
                else:
                    qty_display = f"{qty_lb:g} lb"
                insufficient_entry = {
                    "product_name": product_name,
                    "lot_code": "INSUFFICIENT",
                    "qty_display": qty_display
                }
                # Same batch-inventory cross-reference for zero-lot case
                cur.execute(f"""
                    SELECT p2.name AS batch_name,
                           COALESCE(SUM(tl.quantity_lb), 0) AS batch_available
                    FROM products p
                    JOIN products p2 ON p2.id = p.parent_batch_product_id
                    JOIN lots l ON l.product_id = p2.id
                    JOIN {api.POSTED_LINES} tl ON tl.lot_id = l.id
                    WHERE p.id = %s AND p.parent_batch_product_id IS NOT NULL
                    GROUP BY p2.name
                    HAVING COALESCE(SUM(tl.quantity_lb), 0) > 0
                """, (line['product_id'],))
                batch_row = cur.fetchone()
                if batch_row:
                    batch_avail = float(batch_row['batch_available'])
                    insufficient_entry["batch_hint"] = (
                        f"Note: {batch_avail:g} lb of {batch_row['batch_name']} is available "
                        f"— run /pack to convert to finished goods."
                    )
                line_allocations.append(insufficient_entry)

    return lines, line_allocations, has_shipments
