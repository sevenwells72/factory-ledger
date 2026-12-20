"""The CNS bill of lading and the record of printed papers (migration 133; card B29).

Owner's decision of 2026-12-17: the bill of lading shows the customer and ship-to address, CNS as
shipper, the order number and the customer's purchase order number, the date, one line per pallet
(product, case count, date on the label), totals of pallets and cases, total weight per product and
in all, the carrier's name typed at printing, signature lines for the driver and CNS, the print time
and the version. No lot numbers: lots stay on the packing list. No prices.

* `POST /sales/orders/{order_id}/bill-of-lading` (body: `carrier`, `client_request_id`) records one
  row in `order_paper_prints` and answers with the PDF. The PDF holds the bill twice: copy 1 for CNS,
  copy 2 for the driver.
  - It lists the pallet lines that are on the floor now (`pallet_entry.compare`, the same set the
    packing list prints as PALLETS): not lines that left with a shipment that stands, not removed lines.
    An order with no pallet on the floor has no bill.
  - Any named person who may open the packing slip may print it; a shared key is refused, because the
    record says who printed.
  - The same click sent twice (same `client_request_id`) is one row and the same version, also when both
    arrive at the same moment: the print lock of the order is taken before the click's record is looked
    for. If what the bill shows changed in between, the second answer is refused: that paper would not
    be the one on record.
  - The print lock of card B65 (`ready_short.print_locked`) refuses it exactly as it refuses the slip,
    and a cancelled order is refused as the slip refuses it. The order row is held, shared, from the
    check to the record (`ready_short.hold_for_print`), so the check, the record and the printed
    numbers are one state of the order. The PDF is drawn before the record is saved for good: a
    drawing that fails undoes the record, so no version is on record without a paper.
  - A case count is always a whole number. A pallet line that holds part of a case prints its pounds
    ("part case"); the totals are the sums of the printed lines (`contents`).
* The packing slip (`main.py::def generate_packing_slip`) asks `hold_for_slip` before its first read and
  `record_slip` after its last, when a named person opens the slip of an open order. A signed link and a
  key without a person leave no record and print as before. A recorded slip keeps the load it lists
  (`slip_load`, issue 429), as the bill of lading does. The order row is held, shared, before the
  first read, and the record is made from the very values the slip fetched: nothing is read again. The
  record is written in a savepoint with a short limit on waiting, and the print lock is asked for without
  waiting: if the record cannot be written at once, the slip still prints, with the footer of before.
  The same person opening the same slip again within two minutes gets the record of before (browsers
  fetch a PDF more than once), whoever printed in between.
* `order_fingerprint` is a short mark of exactly what that paper showed (`fingerprint`), per document:
  for the bill, everything `contents` prints and the carrier; for the slip, `slip_shown`: its header (with the
  customer's purchase order number, printed under PURCHASE ORDER), its lot lines,
  its rows and its pallet blocks as drawn. A slip recorded before the slip printed the purchase order number
  is compared with the header of that time (`_slip_same`), so it did not become "changed" when the layout did.
  Something the paper does not print (an id, the pallet comparison,
  a quantity the layout leaves out) never changes it. `pallet_version` is the
  pallet comparison of that moment (`pallet_entry._version`), empty when no pallet is on the floor.
  A later reader (card B69) asks "did what THIS paper shows change since it was printed" by making the
  fingerprint of the same document again and comparing. Nothing here blocks Ship or asks for a reprint:
  that is card B69.

Off until the markers of 125 (pallet entry) and 133 both exist. While off: no bill, no record, and the
packing slip is exactly as it was.

Card B69 (prompt, log and enforce reprints) reads the record:

* `paper_state` answers, for an open order and for each paper, `never` (not printed), `current` (what the
  paper would show now is what the last print showed), `changed` (it is not), `shipped` (the slip went with
  a shipment recorded after it and no pallet is on the floor: nothing is left to reprint for) or `none` (the
  bill of an order with no pallet on the floor: nothing to print), with the last print's time, person and
  version. The bill is made again with the carrier of its last print and compared. The slip's mark has two
  parts, `<order part>:<whole paper>`: the whole paper is `slip_shown` as before; the order part
  (`slip_order_shown`) leaves out the lots the slip forecasts before a shipment (the oldest lots in stock
  today), because they change when any stock moves, without the order changing. `changed` compares the
  order part. A row from before this card has only the whole-paper mark and is compared as a whole.
* `papers` gives the pages the state and `papers_prompt`: the order is Ready, its prints are not locked
  (card B65) and a paper is `never` or `changed`. No notice and no email is sent.
* `ship_blocker` (migration 134, marker `134_reprint_papers`, on only together with 125 and 133): a
  shipment of the order is refused (`PAPERS_CHANGED`) while a paper that was printed at least once is
  `changed`. A paper never printed does not block, and nothing is refused while the prints of the order
  are locked (card B65, `ready_short.print_locked`): Ship never waits for the office. It reads under the order row lock the shipment already
  holds (prints hold that row shared, pallet saves and order saves hold it too), takes no lock of its own,
  and a fault in it is logged and lets the shipment go. Voids and corrections never ask it.
"""
import hashlib
import io
import json
import logging
import textwrap
from datetime import timedelta
from decimal import Decimal
from typing import Optional
from uuid import uuid4
from xml.sax.saxutils import escape
from zoneinfo import ZoneInfo

from fastapi import Depends, Request
from fastapi.responses import Response
from pydantic import BaseModel, Field

import order_notices
import packing_list
import pallet_entry
import purchase_requests
import ready_short

logger = logging.getLogger(__name__)

MARKER = '133_shipping_papers'
ENFORCE_MARKER = '134_reprint_papers'            # card B69: Ship is refused while a printed paper has changed
PLANT_TIMEZONE = ZoneInfo('America/New_York')
BILL, SLIP = 'bill_of_lading', 'packing_slip'
COPIES = ('CNS', 'Driver')                      # copy 1 of 2 stays with CNS, copy 2 of 2 goes with the driver
SLIP_REPEAT = timedelta(minutes=2)              # the same person opening the same unchanged slip again: one record
CARRIER_MAX = 80
NO_PO = 'Not given'
# The ship-to block (owner's decision 383: the bill carries the ship-to address). The customer's name and
# the whole address are wrapped inside the block, word by word; nothing is cut. Only an absurd length (more
# than BLOCK_LINES wrapped lines) ends with a visible line that says where the rest is.
BLOCK_WIDTH, BLOCK_LINES = 34, 12
NAME_MORE = '... (name continues in Factory Ledger)'
ADDRESS_MORE = '... (address continues in Factory Ledger)'
# A customer without an address: the bill says so in the ship-to block, with lines to write on. Never "Address on file".
NO_ADDRESS = 'NO ADDRESS ON FILE: write the delivery address here'
WRITE_LINES = 2
# The pages warn before and after the click (`ship_to_missing` in their answers). No screen changes an existing
# customer's address today (the Office page only creates a customer with one; PATCH /customers/{id} is the
# only way), so the warning sends the person to the pen and to the office. Printing is never refused for it.
PO_WIDTH = 40                                   # the most the header prints of a purchase order number; the rest is cut with "..."

ROUTE = ('POST', '/sales/orders/{order_id}/bill-of-lading')

HEADER_SQL = """SELECT so.id, so.order_number, so.status, so.state, so.customer_po,
        c.name AS customer_name, c.address AS customer_address
    FROM sales_orders so JOIN customers c ON c.id = so.customer_id WHERE so.id = %s"""
# The limits of the slip's record: it never waits longer than this for a lock or a statement.
SLIP_LOCK_WAIT, SLIP_STATEMENT_LIMIT = '2s', '5s'
# Card B69. The words of the refusal at Ship, and each paper's name in both languages.
PAPER_NAMES = {SLIP: ('packing slip', 'lista de empaque'), BILL: ('bill of lading', 'conocimiento de embarque')}
CHANGED_CODE = 'PAPERS_CHANGED'
CHANGED_EN = 'The order changed after its papers were printed. Print them again, then ship.'
CHANGED_ES = 'El pedido cambió después de imprimir los papeles. Imprímalos de nuevo y luego envíe.'
# On a ship ticket the way on is the button beside the blocker (dashboard/ledger-ticket.js): the words name it.
CHANGED_TICKET_EN = "The order changed after its papers were printed. Print them again, then tap 'I printed them again. Check again'."
CHANGED_TICKET_ES = "El pedido cambió después de imprimir los papeles. Imprímalos de nuevo y luego toque 'Ya los imprimí. Verificar otra vez'."
NEVER, CURRENT, CHANGED, SHIPPED, NOTHING = 'never', 'current', 'changed', 'shipped', 'none'
_API = None                                     # main.py, kept by register_routes: the slip's forecast needs it for a row from before B69


def active(cur):
    cur.execute('SELECT count(*) AS n FROM migration_markers WHERE name IN (%s,%s)', (pallet_entry.MARKER, MARKER))
    return cur.fetchone()['n'] == 2


def fingerprint(shown):
    """A short mark of exactly what one paper shows. `shown` is that paper's printable data (for the bill:
    `contents` and the carrier; for the slip: its header, its lot lines and its pallet blocks), never
    anything the paper does not print, and never the print time, the person or the version."""
    return hashlib.sha256(json.dumps(shown, sort_keys=True, default=str).encode()).hexdigest()[:20]


def bill_fingerprint(bill, carrier):
    return fingerprint({'bill': bill, 'carrier': carrier})


def _printed(row):
    """The footer words of a print record: when (plant time), who and which version."""
    at = row['printed_at'].astimezone(PLANT_TIMEZONE)
    return f"Printed {at.strftime('%Y-%m-%d %I:%M %p ET')} by {row['printed_by']} · version {row['version']}"


def _row(cur, where, params):
    cur.execute(f"""SELECT r.id, r.sales_order_id, r.document, r.version, r.pallet_version, r.order_fingerprint, r.carrier, r.copies,
                           r.printed_at, r.printed_by_actor_id, {pallet_entry._name('a')} AS printed_by
                    FROM order_paper_prints r JOIN actors a ON a.id = r.printed_by_actor_id WHERE {where}""", params)
    return cur.fetchone()


# The print lock, one for each paper of an order: versions are counted for each order and each paper
# (UNIQUE (sales_order_id, document, version)), so a bill of lading being printed never stands in the way of
# the packing slip's record, nor the other way round. The bill keeps the key it always had.
LOCK_KEYS = {BILL: 'order_paper_prints', SLIP: 'order_paper_prints:packing_slip'}


def _lock(cur, order_id, document):
    """The print lock of one paper of one order: prints of that paper take their turn here, so each gets its
    own version and a repeated click finds the record of the first. Only prints take it; it is released when
    the transaction ends. It waits: the packing slip asks inside `_limited`, so its wait is short and a wait
    that is too long leaves the slip without a record, which the slip's answer then says (`slip_recorded`)."""
    cur.execute('SELECT pg_advisory_xact_lock(hashtext(%s), %s)', (LOCK_KEYS[document], order_id))


def _keeps_load(cur):
    """The `load` column is there (migration 133 as it is now; a database with the first form of 133 lacks it
    until the file is run again, and prints there keep working without the fact)."""
    cur.execute("""SELECT 1 FROM information_schema.columns WHERE table_schema = current_schema()
                   AND table_name = 'order_paper_prints' AND column_name = 'load'""")
    return cur.fetchone() is not None


def _insert(api, cur, request, order_id, document, actor_id, mark, pallet_version, carrier, copies, request_id, audit=True, load=None):
    """One new row, with the next version of this document for this order. The print lock is held.
    `load` (a bill of lading, and the packing slip of the order's load now): what `ready_short.load_fact` says of the load it lists."""
    keep = load is not None and _keeps_load(cur)
    cur.execute(f"""INSERT INTO order_paper_prints(sales_order_id, document, version, pallet_version, order_fingerprint, carrier, copies,
                                                   printed_by_actor_id, client_request_id{', load' if keep else ''})
                    SELECT %s, %s, COALESCE(MAX(version), 0) + 1, %s, %s, %s, %s, %s, %s{', %s::jsonb' if keep else ''} FROM order_paper_prints
                    WHERE sales_order_id = %s AND document = %s
                    ON CONFLICT (client_request_id) DO NOTHING RETURNING id""",
                (order_id, document, pallet_version, mark, carrier, copies, actor_id, request_id,
                 *([json.dumps(load, default=str)] if keep else []), order_id, document))
    saved = cur.fetchone()
    if not saved:
        return None
    if audit:
        api._record_actor_write(cur, request, 'order_paper_prints', saved['id'])
    return _row(cur, 'r.id = %s', (saved['id'],))


def _limited(cur, what, work):
    """Run `work` for the packing slip's record: in a savepoint, with a short limit on waiting for a lock
    and on each statement. Whatever goes wrong (a fault, a wait that is too long) is undone and answers
    None: the slip prints as before. The limits are put back, so the print itself is not limited."""
    def run():
        cur.execute("SELECT current_setting('lock_timeout') AS lock_wait, current_setting('statement_timeout') AS statement")
        before = cur.fetchone()
        cur.execute("SELECT set_config('lock_timeout', %s, true), set_config('statement_timeout', %s, true)", (SLIP_LOCK_WAIT, SLIP_STATEMENT_LIMIT))
        result = work()
        cur.execute("SELECT set_config('lock_timeout', %s, true), set_config('statement_timeout', %s, true)", (before['lock_wait'], before['statement']))
        return result
    return order_notices._safely(cur, what, run)


def hold_for_slip(api, cur, request, order_id, held):
    """Before the packing slip's first read: True when this print is to be recorded (a named person, not a
    signed link, 133 on) and the order row is held, shared, so everything the slip then reads, prints and
    records is one state of the order. `held`: card B65 already holds the row (`ready_short.hold_for_print`).
    False, and nothing is recorded, when the row cannot be held within the limit."""
    if 'sig' in request.query_params or 'receipt' in request.query_params or api.request_actor(request) is None:
        return False

    def work():
        if not active(cur):
            return False
        if held:
            return True
        cur.execute('SELECT id FROM sales_orders WHERE id=%s FOR SHARE', (order_id,))
        return cur.fetchone() is not None
    return bool(_limited(cur, f'holding order {order_id} for the packing slip record', work))


def slip_shown(order, lots, pallets, before_po=False):
    """Exactly what the packing slip renders, for its fingerprint: the header, the lot lines and, with pallets,
    the ORDERED and SHIPPED rows, the notes and the pallet blocks, as `main.py::def generate_packing_slip`
    draws them. Nothing that is not on the paper: no ids, no pallet comparison, no quantity the layout of
    this slip leaves out.

    The header holds the customer's purchase order number (printed under PURCHASE ORDER) and, for a customer
    without an address, the bill's words (`NO_ADDRESS`). `before_po`: the header as slips were marked before
    the slip printed the purchase order number (no purchase order number, "Address on file"). It is never
    recorded any more; `paper_state` makes it only to compare a print record from that time, so such a slip
    is not "changed" merely because the layout changed. The two headers differ in length, so a mark of one
    kind never equals a mark of the other."""
    head = [order['order_number'], str(order['order_date'] or ''), str(order['requested_ship_date'] or 'TBD'), order['notes'] or '',
            order['customer_name'] or '']
    head += [order['customer_address'] or 'Address on file'] if before_po else [packing_list.slip_address(order, NO_ADDRESS), packing_list.slip_po(order)]
    real = lambda a: a['lot_code'] not in ('N/A', 'INSUFFICIENT')
    if not pallets:                              # the slip of before: one row for each lot, with its quantity
        return {'order': head, 'lots': [[a['product_name'], a['lot_code'], a.get('supplier_lot_code') if real(a) else None,
                                         a['qty_display'], a.get('batch_hint')] for a in lots]}
    after, grouped = pallets['after_shipment'], packing_list.lots_by_product(lots)
    block = lambda rows: [[r['pallet_number'], r['product'], r['label_date'], r['count']] for r in rows]
    # The rows as they are drawn: each product once, with its two quantities and, under it, its lots in the
    # renderer's own grouping (not in the order of the order's lines). A lot's own pounds are printed only once
    # a shipment stands; a product without a lot prints "N/A"; lots of a product with no row are not printed.
    lot = lambda a: [a['lot_code'], a.get('supplier_lot_code') if real(a) else None,
                     a['qty_display'].split(' \u00b7 ')[0] if real(a) and after else None, a.get('batch_hint')]
    return {'order': head, 'after_shipment': after,
            'rows': [[row['product'], row['ordered'], row['shipped'], [lot(a) for a in grouped.get(row['product'], [])] or [['N/A', None, None, None]]]
                     for row in pallets['rows']],
            'notes': list(pallets['notes']), 'pallets': block(pallets['pallets']), 'pallets_left': block(pallets['pallets_left'])}


def _asked(line):
    """One order line as the slip without pallets asks for it: the product and the quantity its lot lines add
    up to (what is left to ship, or the whole line once nothing is left), with the case size its "units" are
    counted in. The same rule `packing_list.slip_lots` applies; here without the stock."""
    counted = line['ordered_quantity'] is not None
    charge = line['is_service'] if counted else line['is_service'] or any(k in line['product_name'].lower() for k in packing_list.NON_WEIGHT_KEYWORDS)
    if charge:
        return [line['product_name'], f"{float(line['ordered_quantity'] if counted else line['quantity_lb']):g}", None]
    whole = float(line['quantity_lb'])
    left = whole - float(line['quantity_shipped_lb'])
    return [line['product_name'], f"{(left if left > 0 else whole):g}", f"{float(line['case_size_lb']):g}" if line['case_size_lb'] else None]


def slip_order_shown(order, lines, lots, pallets, shipped, before_po=False):
    """The part of the packing slip that belongs to the order (card B69): everything `slip_shown` holds except
    the lots the slip forecasts before a shipment. Those are the oldest lots in stock at that minute; they
    change when any stock moves, and the order did not change. Once a shipment stands the slip prints the
    lots that really left: then this is `slip_shown` itself. Without pallets the lot lines are the only rows,
    so the lines they are made for stand in their place (`_asked`)."""
    if shipped:
        return slip_shown(order, lots, pallets, before_po)
    shown = slip_shown(order, [], pallets, before_po)
    if not pallets:
        shown['asked'] = [_asked(line) for line in lines]
    return shown


def slip_order_mark(order, lines, lots, pallets, shipped, before_po=False):
    return fingerprint({'slip_order': slip_order_shown(order, lines, lots, pallets, shipped, before_po)})


def slip_load(cur, order_id, pallet_version):
    """What a recorded packing slip keeps of the load it lists (`ready_short.load_fact`, as the bill of lading
    keeps it): owner, 2026-12-18, issue 429, a packing slip printed after the order became Ready counts as
    "the papers were printed". Only `record_slip` asks, so only for the slip of the order's load now, opened by
    a named person (never a signed link or the slip of one earlier shipment). The order row is held since
    before the slip's first read, so this is the comparison the slip was printed from; it is checked against
    the slip's own `pallet_version`, and anything else (no pallet on the slip, a fault) keeps nothing."""
    if not pallet_version:
        return None

    def work():
        _rows, current, _removed, status, snapshot, _left = pallet_entry.compare(cur, order_id)
        if not current or pallet_entry._version(snapshot) != pallet_version:
            return None
        return ready_short.load_fact(cur, order_id, status, snapshot)
    return order_notices._safely(cur, f'load of the packing slip, order {order_id}', work)


def record_slip(api, cur, request, order_id, recording, order_state, shown, pallet_version, order_mark=None):
    """For the packing slip: the footer words of its print record, or None when the slip prints as before.

    `recording`: what `hold_for_slip` answered before the slip's first read. `shown`: `slip_shown` of the very
    values the slip fetched and prints; the record's fingerprint is made from them and nothing is read again.
    `pallet_version` is kept beside it, in its own column, and is not part of the fingerprint. `order_mark`
    (`slip_order_mark`, card B69) is stored in front of it, `<order part>:<whole paper>`. Only for an open order. The same person opening the same slip again within
    two minutes gets the record of before, whoever printed in between. The slip has its own print lock (a bill
    of lading being printed does not hold it); it waits for another slip of this order for at most SLIP_LOCK_WAIT.
    A slip that could not be recorded says so: `slip_recorded`."""
    if not recording or order_state != 'open':
        return None
    actor = api.request_actor(request)

    def work():
        _lock(cur, order_id, SLIP)
        mark = (f'{order_mark}:' if order_mark else '') + fingerprint({'slip': shown})
        # A record is reused only while no other paper was printed after it: an older print that shows the same
        # again (A, then B, then A) gets a new record, so the latest record always carries the mark of the slip
        # printed last (card B69 compares with it). A later print of the very same paper by someone else is no
        # other paper: the person's own record of a moment ago still stands.
        recent = _row(cur, """r.sales_order_id = %s AND r.document = %s AND r.printed_by_actor_id = %s AND r.order_fingerprint = %s
                              AND r.printed_at > clock_timestamp() - %s
                              AND NOT EXISTS (SELECT 1 FROM order_paper_prints v WHERE v.sales_order_id = r.sales_order_id AND v.document = r.document
                                              AND v.version > r.version AND v.order_fingerprint <> r.order_fingerprint)
                              ORDER BY r.version DESC LIMIT 1""",
                      (order_id, SLIP, actor['id'], mark, SLIP_REPEAT))
        if recent:
            return _printed(recent)              # the same paper opened again: the record of a moment ago
        # The slip is opened with a GET, and actor_write_audit takes no GET (its method check, migration 056):
        # the print row itself names the person, so no audit row is written for a slip.
        row = _insert(api, cur, request, order_id, SLIP, actor['id'], mark, pallet_version, None, 1, f'slip-{uuid4().hex}', audit=False,
                      load=slip_load(cur, order_id, pallet_version))
        return _printed(row) if row else None
    return _limited(cur, f'print record of the packing slip, order {order_id}', work)


def slip_recorded(api, cur, request, order_state, print_record):
    """What the packing slip's answer says in `X-FL-Paper-Recorded`: `yes` (this print is on record), `no` (a
    named person printed the slip of an open order and FL could not record it: the slip carries the old footer,
    the pages say "print it again", and the paper state still asks for it) or `not-applicable` (nothing is
    recorded for this slip: a signed link, a key without a person, an order that is not open, 133 off)."""
    if print_record:
        return 'yes'
    if 'sig' in request.query_params or 'receipt' in request.query_params or api.request_actor(request) is None or order_state != 'open':
        return 'not-applicable'
    if order_notices._safely(cur, 'print record switch of the packing slip', lambda: active(cur)) is False:
        return 'not-applicable'
    logger.warning('PAPER_NOT_RECORDED packing slip: the slip opened without a print record; the person is told to print it again')
    return 'no'


def printed_papers(cur, order_id):
    """The papers printed for an order, the newest first."""
    cur.execute(f'''SELECT r.document, r.version, r.carrier, r.copies, r.printed_at, {pallet_entry._name('a')} AS printed_by
                    FROM order_paper_prints r JOIN actors a ON a.id = r.printed_by_actor_id
                    WHERE r.sales_order_id = %s ORDER BY r.printed_at DESC, r.id DESC LIMIT 50''', (order_id,))
    return [{'document': r['document'], 'version': r['version'], 'carrier': r['carrier'], 'copies': r['copies'],
             'printed_at': r['printed_at'].isoformat(), 'printed_by': r['printed_by']} for r in cur.fetchall()]


# ───────────────────────── card B69: the state of each paper ─────────────────────────

def enforced(cur):
    """Migration 134 is applied, with 125 and 133: Ship is refused while a printed paper has changed."""
    cur.execute('SELECT count(*) AS n FROM migration_markers WHERE name IN (%s,%s,%s)', (pallet_entry.MARKER, MARKER, ENFORCE_MARKER))
    return cur.fetchone()['n'] == 3


def _last(cur, order_id, document):
    return _row(cur, 'r.sales_order_id = %s AND r.document = %s ORDER BY r.version DESC LIMIT 1', (order_id, document))


def _shipped_since(cur, order_id, at):
    """A shipment of the order that stands was recorded after `at`."""
    cur.execute("""SELECT 1 FROM shipments s JOIN shipment_lines sl ON sl.shipment_id = s.id
                   JOIN ledger_current_transactions t ON t.id = sl.transaction_id AND t.effective_status = 'posted'
                   WHERE s.sales_order_id = %s AND s.created_at > %s LIMIT 1""", (order_id, at))
    return cur.fetchone() is not None


def _paper(state, last=None):
    return {'state': state, 'version': last['version'] if last else None, 'printed_by': last['printed_by'] if last else None,
            'printed_at': last['printed_at'].isoformat() if last else None}


def slip_now(cur, order_id, forecast=False, before_po=False, by_label_date=True):
    """What the packing slip would show now, read by the slip's own functions: (the order part's mark, the
    whole paper's mark or None without the forecast). None when the order is gone. `before_po`: the marks as
    they were made before the slip printed the purchase order number (`slip_shown`). `by_label_date=False`:
    with the forecast as it was before issue 490 (the oldest lots only)."""
    order = packing_list.slip_order(cur, order_id)
    if not order:
        return None
    lines, lots, shipped = packing_list.slip_lots(_API, cur, order_id, forecast=forecast, by_label_date=by_label_date)
    pallets = packing_list.build(cur, order_id)
    whole = fingerprint({'slip': slip_shown(order, lots, pallets, before_po)}) if forecast or shipped else None
    return slip_order_mark(order, lines, lots, pallets, shipped, before_po), whole


def _slip_same(cur, order_id, order_part, whole):
    """What the packing slip would show now is what its last print record marks. A record made before the slip
    printed the purchase order number carries a mark of the header of that time: when the mark of today does
    not match, the mark of that time is made from the order as it is now and compared too. Such a slip stays
    `current` while nothing it showed has changed; a purchase order number changed after it is not seen until
    the slip is printed again (its mark never held one)."""
    for before_po in (False, True):
        # A row from before card B69 holds only the whole paper's mark: it is compared as a whole, forecast and all.
        # Its forecast was made before issue 490 (the oldest lots only), so the forecast of that time is compared
        # too: such a slip does not read "changed" merely because the forecast now follows the pallet label dates.
        for by_label_date in ((True,) if order_part else (True, False)):
            now = slip_now(cur, order_id, forecast=not order_part, before_po=before_po, by_label_date=by_label_date)
            if now is not None and (now[0] == order_part if order_part else now[1] == whole):
                return True
    return False


def paper_state(cur, order_id):
    """{'packing_slip': ..., 'bill_of_lading': ...}: for each paper its state now (`never`, `current`,
    `changed`, `shipped`, `none`) and the last print's version, person and time. Only reads. The caller
    decides what an order that is not open gets (the pages get nothing, Ship is refused elsewhere)."""
    cur.execute(HEADER_SQL, (order_id,))
    header = cur.fetchone()
    current = pallet_entry.compare(cur, order_id)[1]
    last = _last(cur, order_id, BILL)
    if not current:
        bill = _paper(NOTHING, last)             # no pallet on the floor: there is no bill to print
    elif not last:
        bill = _paper(NEVER)
    else:
        same = bill_fingerprint(contents(header, current), last['carrier']) == last['order_fingerprint']
        bill = _paper(CURRENT if same else CHANGED, last)
    last = _last(cur, order_id, SLIP)
    if not last:
        slip = _paper(NEVER)
    else:
        order_part, _, whole = last['order_fingerprint'].rpartition(':')
        same = _slip_same(cur, order_id, order_part, whole)
        # What a shipment took changed the slip, but with no pallet on the floor nothing waits for new papers.
        gone = not same and not current and _shipped_since(cur, order_id, last['printed_at'])
        slip = _paper(CURRENT if same else SHIPPED if gone else CHANGED, last)
    return {SLIP: slip, BILL: bill}


def papers(cur, order_id, order_state):
    """For the pages: {'papers', 'papers_prompt', 'papers_enforced'}. `papers` is `paper_state` of an open
    order, else None. `papers_prompt`: the order is Ready, its prints are not locked (card B65: a "Ready,
    short" order waits for the office) and a paper was never printed or has changed: the page says "Ready.
    Print the packing slip and the bill of lading." `papers_enforced`: Ship is refused for a changed paper
    of this order now (migration 134 is applied and the prints are not locked)."""
    if order_state != 'open':
        return {'papers': None, 'papers_prompt': False, 'papers_enforced': False}
    state = paper_state(cur, order_id)
    cur.execute("""SELECT 1 FROM sales_orders so JOIN sales_order_flags f ON f.so_number = so.order_number AND f.ready
                   WHERE so.id = %s""", (order_id,))
    ready = cur.fetchone() is not None and not ready_short.ready_from_pallets.unconfirmed_short(cur, order_id)   # issue 490
    waiting = any(p['state'] in (NEVER, CHANGED) for p in state.values())
    # While the prints are locked (card B65) nothing is asked for and Ship is not refused (`ship_blocker`).
    locked = ready_short.print_locked(cur, order_id)
    return {'papers': state, 'papers_enforced': enforced(cur) and not locked, 'papers_prompt': ready and waiting and not locked}


def changed_papers(cur, order_id):
    """The papers of the order that were printed at least once and have changed since."""
    return [name for name, paper in paper_state(cur, order_id).items() if paper['state'] == CHANGED]


def ship_blocker(cur, order_id, ticket=False):
    """Before a shipment of the order is recorded: None, or the blocker `PAPERS_CHANGED` naming the papers
    to print again and what to do next (`ticket`: the words name the ticket's "Check again" button). Only with migration 134. The caller holds the order row (the shipment's own lock), so
    no print, pallet save or order save can change the answer before the shipment is saved. Reads only, in
    a savepoint: a fault here is logged and answers None, so the check itself never stops a shipment."""
    def work():
        # Card B65: while a "Ready, short" order waits for the office its papers cannot be printed, so a reprint
        # is not in the hands of the person shipping. Ship is never blocked by the office's choice: no refusal then.
        # A shortage corrected at the door (owner, 2026-12-18; `ready_short.at_door`) locks nothing: the papers can
        # be printed again, so Ship waits for that reprint like for any other changed paper.
        if not enforced(cur) or ready_short.print_locked(cur, order_id):
            return []
        return changed_papers(cur, order_id)
    changed = order_notices._safely(cur, f'PAPERS_CHECK_FAILED order {order_id}: the shipment goes on unchecked', work)
    if not changed:
        return None
    en = ' and '.join(PAPER_NAMES[name][0] for name in changed)
    es = ' y '.join(PAPER_NAMES[name][1] for name in changed)
    return {'code': CHANGED_CODE, 'papers': changed,
            'message': f'{CHANGED_TICKET_EN if ticket else CHANGED_EN} Changed: {en}.',
            'message_es': f'{CHANGED_TICKET_ES if ticket else CHANGED_ES} Cambió: {es}.'}


def for_order(cur, order_id, order_state=None):
    """What the order page needs: whether the bill of lading is on, whether the order has a pallet on the
    floor to list, the papers printed so far and (card B69) the state of each paper. In a savepoint: a fault
    here never stops the order page."""
    off = {'bill_of_lading_available': False, 'bill_of_lading_pallets': False, 'papers_printed': [],
           'papers': None, 'papers_prompt': False, 'papers_enforced': False, 'ship_to_missing': False}

    def work():
        if not active(cur):
            return off
        current = pallet_entry.compare(cur, order_id)[1]
        return {'bill_of_lading_available': True, 'bill_of_lading_pallets': bool(current), 'papers_printed': printed_papers(cur, order_id),
                'ship_to_missing': ship_to_missing(cur, order_id), **papers(cur, order_id, order_state)}
    return order_notices._safely(cur, f'printed papers of order {order_id}', work) or off


def for_page(cur, order_id=None, order_state=None, me=None):
    """What the Pallets page needs: whether the bill of lading is on, whether the customer has no address on
    file (the page warns before the click) and (card B69) the state of each paper.
    In a savepoint: this page is also the answer of a pallet save, and a fault here must not undo it."""
    off = {'bill_of_lading_available': False, 'ship_to_missing': False, 'can_print_papers': False, 'papers': None, 'papers_prompt': False, 'papers_enforced': False}

    def work():
        if not active(cur):
            return off
        # `can_print_papers`: the rule of the bill's own route (`purchase_requests._me`): any named person.
        return {'bill_of_lading_available': True, 'ship_to_missing': ship_to_missing(cur, order_id), 'can_print_papers': bool(me and me.get('id') is not None),
                **papers(cur, order_id, order_state)}
    return order_notices._safely(cur, f'paper state of order {order_id}', work) or off


# ───────────────────────── what the bill shows ─────────────────────────

def _count(cases, loose_lb):
    parts = ([packing_list._count(cases, 'cases')] if cases else []) + ([packing_list._count(loose_lb, 'lb')] if loose_lb else [])
    return ' + '.join(parts) or '0'


def _cut(text, width):
    text = ' '.join(str(text).split())
    return text if len(text) <= width else text[:width - 3].rstrip() + '...'


def _wrapped(text, more):
    """`text` as the lines of the ship-to block: every line of it wrapped by words to the block's width (a
    word longer than the block is broken by characters), nothing cut. More than BLOCK_LINES lines: the first
    BLOCK_LINES and `more`, which says that the rest is in Factory Ledger."""
    lines = []
    for part in str(text or '').splitlines():
        part = ' '.join(part.split())
        if part:
            lines += textwrap.wrap(part, BLOCK_WIDTH, break_long_words=True, break_on_hyphens=False)
    return lines if len(lines) <= BLOCK_LINES else lines[:BLOCK_LINES] + [more]


def ship_to_missing(cur, order_id):
    """The customer of the order has no address on file: the bill prints a line to write it on."""
    cur.execute("""SELECT COALESCE(c.address, '') !~ '[^[:space:]]' AS missing
                   FROM sales_orders so JOIN customers c ON c.id = so.customer_id WHERE so.id = %s""", (order_id,))
    row = cur.fetchone()
    return bool(row and row['missing'])


def load(current):
    """The pallet lines on the floor as the bill counts them: (the printed lines, {product id: {'product',
    'cases', 'loose_lb', 'lb', 'case_weights'}}). The one place the papers turn pallet entries into cases and
    pounds, from the case weight saved with each entry (never the catalog's weight of today); the pickup email
    (order_confirmation.pickup_pallets) counts from the same figures. `case_weights`: the saved weights of
    the product's whole-case lines."""
    lines, products = [], {}
    for e in sorted(current, key=lambda e: (e['pallet_number'], e['id'])):
        lb = Decimal(e['on_floor_lb']).quantize(pallet_entry.EPS)
        cases = (lb / e['each_lb']).quantize(pallet_entry.EPS) if e['unit'] == 'cases' else None
        whole = cases is not None and cases == cases.to_integral_value() and cases * e['each_lb'] == lb
        count = packing_list._count(cases, 'cases') if whole else packing_list._count(lb, 'lb') + (' (part case)' if cases is not None else '')
        lines.append({'pallet_number': e['pallet_number'], 'product': e['product'], 'count': count,
                      'label_date': e['label_date'].isoformat() if e['label_date'] else packing_list.NO_DATE})
        p = products.setdefault(e['product_id'], {'product': e['product'], 'cases': Decimal(0), 'loose_lb': Decimal(0), 'lb': Decimal(0),
                                                  'case_weights': set()})
        if whole:
            p['cases'] += cases
            p['case_weights'].add(Decimal(e['each_lb']))
        else:
            p['loose_lb'] += lb
        p['lb'] += lb                                            # cases times the case weight saved with the entry; pounds as entered
    return lines, products


def contents(header, current):
    """The bill as plain text ready to draw: the pallet lines, the totals and the weights. No lot, no price.

    One rounding rule, so the totals are the sum of what is printed: every pallet line is first rounded
    (pounds to four decimals), and the product counts, the case total and the weights are sums of those
    rounded lines. A line counts cases only when it holds whole cases. A line that holds part of a case
    (a shipment took the rest) prints its pounds, marked "part case", and adds to the pounds, not to the
    cases: a case count on the bill is always a whole number."""
    lines, products = load(current)
    weights = sorted(products.values(), key=lambda p: p['product'])
    # The name and the whole address, wrapped to the ship-to block. `address_missing`: nothing is on file, and
    # the block says so with lines to write the address on.
    address = _wrapped(header['customer_address'], ADDRESS_MORE)
    return {'order_number': header['order_number'], 'customer_po': _cut((header['customer_po'] or '').strip(), PO_WIDTH) or NO_PO,
            'customer': _wrapped(header['customer_name'], NAME_MORE), 'address': address, 'address_missing': not address, 'lines': lines,
            'pallets': len({e['pallet_number'] for e in current}),
            'cases': pallet_entry._num(sum((p['cases'] for p in weights), Decimal(0))),
            'weights': [{'product': p['product'], 'count': _count(p['cases'], p['loose_lb']), 'lb': pallet_entry._num(p['lb'])} for p in weights],
            'total_lb': pallet_entry._num(sum((p['lb'] for p in weights), Decimal(0)))}


def pdf(bill, row):
    """The PDF: the bill twice (copy 1 of 2 for CNS, copy 2 of 2 for the driver), in the packing slip's style.
    Every page carries the print time, who printed, the version, the copy and "Page x of y" of its copy."""
    from reportlab.lib.colors import HexColor
    from reportlab.lib.pagesizes import letter
    from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
    from reportlab.lib.units import inch
    from reportlab.pdfgen import canvas
    from reportlab.platypus import KeepTogether, PageBreak, Paragraph, SimpleDocTemplate, Spacer, Table, TableStyle

    dark_gray, med_gray, light_gray = HexColor('#333333'), HexColor('#666666'), HexColor('#999999')
    header_bg, white, row_alt = HexColor('#4a4a4a'), HexColor('#FFFFFF'), HexColor('#F5F5F5')
    normal = getSampleStyleSheet()['Normal']
    style = lambda name, **kw: ParagraphStyle(name, parent=normal, **kw)
    s_company = style('Company', fontSize=12, leading=14, textColor=dark_gray, fontName='Helvetica-Bold')
    s_detail = style('CompanyDetail', fontSize=8, leading=10, textColor=med_gray)
    s_title = style('BillTitle', fontSize=18, leading=22, textColor=dark_gray, fontName='Helvetica-Bold')
    s_copy = style('Copy', fontSize=10, leading=12, textColor=dark_gray, fontName='Helvetica-Bold', spaceAfter=6)
    s_label = style('Label', fontSize=7, leading=9, textColor=light_gray, fontName='Helvetica-Bold')
    s_info = style('InfoCell', fontSize=8, leading=10, textColor=dark_gray)
    s_head = style('TableHeader', fontSize=8, leading=10, textColor=white, fontName='Helvetica-Bold')
    s_cell = style('TableCell', fontSize=8, leading=10, textColor=dark_gray)
    s_bold = style('TableCellBold', fontSize=8, leading=10, textColor=dark_gray, fontName='Helvetica-Bold')
    s_section = style('SectionLabel', fontSize=10, leading=12, textColor=dark_gray, fontName='Helvetica-Bold', spaceBefore=12, spaceAfter=4)
    s_small = style('SmallGray', fontSize=7, leading=9, textColor=light_gray)
    s_sign = style('SigLine', fontSize=9, leading=12, textColor=dark_gray)
    para = lambda text, st=s_cell: Paragraph(escape(str(text)), st)
    printed_day = row['printed_at'].astimezone(PLANT_TIMEZONE).date().isoformat()
    footer = _printed(row)

    def table(data, widths, right_from, bold_last=False):
        t = Table(data, colWidths=widths, repeatRows=1)
        t.setStyle(TableStyle([
            ('BACKGROUND', (0, 0), (-1, 0), header_bg),
            ('BOTTOMPADDING', (0, 0), (-1, 0), 6), ('TOPPADDING', (0, 0), (-1, 0), 6),
            ('LEFTPADDING', (0, 0), (-1, -1), 6), ('RIGHTPADDING', (0, 0), (-1, -1), 6),
            ('ALIGN', (right_from, 0), (-1, -1), 'RIGHT'), ('VALIGN', (0, 0), (-1, -1), 'MIDDLE'),
            ('LINEBELOW', (0, -1), (-1, -1), 0.5, light_gray),
        ] + [('BACKGROUND', (0, i), (-1, i), row_alt) for i in range(2, len(data), 2)]
          + ([('LINEABOVE', (0, -1), (-1, -1), 0.5, dark_gray)] if bold_last else [])))
        return t

    def one_copy(number):
        out = [para(line, s_company if i == 0 else s_detail) for i, line in enumerate(packing_list.COMPANY[:4])]
        out += [Spacer(1, 0.2 * inch), para('BILL OF LADING', s_title), para(f'Copy {number} of {len(COPIES)}: {COPIES[number - 1]}', s_copy)]
        consignee = '<b>' + '<br/>'.join(escape(line) for line in bill['customer']) + '</b><br/>'
        if bill['address_missing']:               # flagged, with lines to write the delivery address on
            consignee += '<b>' + escape(NO_ADDRESS) + '</b>' + ('<br/><br/>' + '_' * 30) * WRITE_LINES
        else:
            consignee += '<br/>'.join(escape(line) for line in bill['address'])
        shipper = '<b>' + escape(packing_list.COMPANY[0]) + '</b><br/>' + '<br/>'.join(escape(line) for line in packing_list.COMPANY[1:3])
        info = Table([[
            [para('SHIPPER', s_label), Paragraph(shipper, s_info)],
            [para('SHIP TO', s_label), Paragraph(consignee, s_info)],
            [para('SO #', s_label), Paragraph('<b>' + escape(bill['order_number']) + '</b>', s_info), Spacer(1, 4),
             para('CUSTOMER PO', s_label), para(bill['customer_po'], s_info)],
            [para('DATE', s_label), para(printed_day, s_info), Spacer(1, 4),
             para('CARRIER', s_label), para(row['carrier'], s_info)],
        ]], colWidths=[1.9 * inch, 2.1 * inch, 1.5 * inch, 1.5 * inch])
        info.setStyle(TableStyle([('VALIGN', (0, 0), (-1, -1), 'TOP'), ('LEFTPADDING', (0, 0), (-1, -1), 0),
                                  ('RIGHTPADDING', (0, 0), (-1, -1), 6), ('TOPPADDING', (0, 0), (-1, -1), 0),
                                  ('BOTTOMPADDING', (0, 0), (-1, -1), 0)]))
        out += [info, Spacer(1, 0.15 * inch), para('PALLETS', s_section)]
        out.append(table([[para(h, s_head) for h in ('PALLET', 'PRODUCT', 'DATE ON LABEL', 'COUNT')]]
                         + [[para(line['pallet_number']), para(line['product']), para(line['label_date']), para(line['count'])]
                            for line in bill['lines']], [0.85 * inch, 3.35 * inch, 1.5 * inch, 1.3 * inch], 3))
        totals = [para('TOTALS', s_section),
                  para(f"Pallets: {bill['pallets']} · Cases: {bill['cases']} · Total weight: {bill['total_lb']} lb", s_bold),
                  Spacer(1, 0.08 * inch),
                  table([[para(h, s_head) for h in ('PRODUCT', 'COUNT', 'WEIGHT (LB)')]]
                        + [[para(w['product']), para(w['count']), para(w['lb'])] for w in bill['weights']]
                        + [[para('TOTAL WEIGHT', s_bold), para(''), para(bill['total_lb'], s_bold)]],
                        [4.2 * inch, 1.5 * inch, 1.3 * inch], 1, bold_last=True),
                  para('Weight is the weight of the product: cases times the pounds in a case, and pounds as entered. '
                       'Pallets and packaging are not included.', s_small)]
        out += [KeepTogether(totals)] if len(bill['weights']) <= 20 else totals      # a long table may run over pages
        signatures = [Spacer(1, 0.3 * inch)]
        for who in ('Driver', 'CNS'):
            signatures += [para(f'{who} (print name, signature, date)', s_bold), Spacer(1, 0.22 * inch),
                           para('_' * 34 + '   ' + '_' * 34 + '   ' + '_' * 16, s_sign), Spacer(1, 0.18 * inch)]
        out.append(KeepTogether(signatures))
        return out

    class Numbered(canvas.Canvas):
        """Draws the footer once the number of pages is known."""
        def __init__(self, *args, **kwargs):
            super().__init__(*args, **kwargs)
            self._pages = []

        def showPage(self):
            self._pages.append(dict(self.__dict__))
            self._startPage()

        def save(self):
            each = max(len(self._pages) // len(COPIES), 1)       # both copies are the same pages
            for index, page in enumerate(self._pages):
                self.__dict__.update(page)
                copy = min(index // each, len(COPIES) - 1)
                self.setFont('Helvetica', 7)
                self.setFillColor(light_gray)
                self.drawString(0.6 * inch, 0.45 * inch, footer)
                self.drawRightString(letter[0] - 0.6 * inch, 0.45 * inch,
                                     f'Copy {copy + 1} of {len(COPIES)}: {COPIES[copy]} · Page {index % each + 1} of {each}')
                super().showPage()
            super().save()

    buffer = io.BytesIO()
    doc = SimpleDocTemplate(buffer, pagesize=letter, topMargin=0.5 * inch, bottomMargin=0.8 * inch,
                            leftMargin=0.6 * inch, rightMargin=0.6 * inch, title=f"Bill of lading {bill['order_number']}")
    elements = []
    for number in range(1, len(COPIES) + 1):
        if elements:
            elements.append(PageBreak())
        elements += one_copy(number)
    doc.build(elements, canvasmaker=Numbered)
    return buffer.getvalue()


class Print(BaseModel):
    carrier: Optional[str] = Field(default=None, max_length=500)       # the carrier's name, typed at printing
    client_request_id: str = Field(..., min_length=8, max_length=100)


def register_routes(app, api):
    global _API
    _API = api
    fail = pallet_entry.fail

    # Left out of the published API description on purpose: no GPT or connector may offer it.
    @app.post('/sales/orders/{order_id}/bill-of-lading', include_in_schema=False)
    def order_bill_of_lading(order_id: int, req: Print, request: Request, _: bool = Depends(api.verify_api_key)):
        me = purchase_requests._me(api, request)                       # the record says who printed: a named person
        carrier = ' '.join((req.carrier or '').split())
        with api.get_transaction() as cur:
            if not active(cur):
                fail(409, 'BILL_OF_LADING_UNAVAILABLE', 'The bill of lading is not switched on yet. Nothing was printed or recorded.',
                     'El conocimiento de embarque aún no está activado. No se imprimió ni se registró nada.')
            if not 1 <= len(carrier) <= CARRIER_MAX:
                fail(422, 'CARRIER_REQUIRED', f"Type the carrier's name ({CARRIER_MAX} characters at most). Nothing was printed or recorded.",
                     f'Escribe el nombre del transportista ({CARRIER_MAX} caracteres como máximo). No se imprimió ni se registró nada.')
            # The order row is held, shared, from here to the last read: the lock check, the record and
            # the printed numbers are one state of the order (the packing slip holds it the same way).
            if not ready_short.hold_for_print(cur, order_id):
                cur.execute('SELECT id FROM sales_orders WHERE id=%s FOR SHARE', (order_id,))
            cur.execute(HEADER_SQL, (order_id,))
            header = cur.fetchone()
            if not header:
                fail(404, 'ORDER_NOT_FOUND', 'FL cannot find this order. Nothing was printed or recorded. Go back to the orders list and open it again.',
                     'FL no encuentra este pedido. No se imprimió ni se registró nada. Vuelve a la lista de pedidos y ábrelo otra vez.')
            if header['status'] == 'cancelled' or header['state'] == 'cancelled':
                fail(400, 'ORDER_CANCELLED', f"Order {header['order_number']} is cancelled. Check the order number and open the active order to print its bill of lading.",
                     f"El pedido {header['order_number']} está cancelado. Verifica el número y abre el pedido activo para imprimir su conocimiento de embarque.")
            if ready_short.print_locked(cur, order_id):
                fail(409, 'PRINT_LOCKED', ready_short.LOCKED_EN, ready_short.LOCKED_ES)
            _rows, current, _removed, status, snapshot, left = pallet_entry.compare(cur, order_id)
            if not current:
                if left:                                               # every pallet line left with a shipment that stands
                    fail(409, 'NO_PALLETS_ON_FLOOR', 'Every pallet of this order already left with a shipment: there is nothing on the floor to list. Nothing was printed or recorded.',
                         'Todas las tarimas de este pedido ya salieron con un envío: no hay nada en el piso para listar. No se imprimió ni se registró nada.')
                fail(409, 'NO_PALLETS_ENTERED', 'Enter the pallets first: the bill of lading lists them. Nothing was printed or recorded.',
                     'Registra primero las tarimas: el conocimiento de embarque las lista. No se imprimió ni se registró nada.')
            # Everything the bill prints is fetched by now. The fingerprint is made from exactly that and the carrier.
            bill = contents(header, current)
            mark, pallet_version = bill_fingerprint(bill, carrier), pallet_entry._version(snapshot)
            # The print lock first, the look for this click's record after it: the same click delivered twice at
            # the same moment waits here, then finds the record of the first and is one row and one version.
            _lock(cur, order_id, BILL)
            row = _row(cur, 'r.client_request_id = %s', (req.client_request_id,))
            if row:
                if (row['sales_order_id'], row['document'], row['printed_by_actor_id'], row['carrier']) != (order_id, BILL, me['id'], carrier):
                    pallet_entry._used()
                if row['order_fingerprint'] != mark:
                    fail(409, 'ORDER_CHANGED_SINCE_PRINT', 'What the bill of lading shows changed since this one was printed. Nothing new was recorded. Press "Bill of lading" again to print the new one.',
                         'Lo que muestra el conocimiento de embarque cambió desde que se imprimió este. No se registró nada nuevo. Pulsa "Conocimiento de embarque" otra vez para imprimir el nuevo.')
            else:
                # Kept with the record (owner, 2026-12-18): whether this bill covers a load that is ready to go, and
                # how much of each product, so a later "going out short" can be told from a correction at the door.
                row = _insert(api, cur, request, order_id, BILL, me['id'], mark, pallet_version, carrier, len(COPIES), req.client_request_id,
                              load=ready_short.load_fact(cur, order_id, status, snapshot))
                if not row:
                    pallet_entry._used()
            # The PDF is drawn before the record is saved for good: if the drawing fails, the record is undone
            # with it, so no version is ever on record without a paper. The print lock is held for that
            # fraction of a second; the packing slip never waits for it (it only asks whether it is free).
            body = pdf(bill, row)
        return Response(content=body, media_type='application/pdf', headers={
            'Content-Disposition': f'inline; filename="bill_of_lading_{header["order_number"]}_v{row["version"]}.pdf"',
            'Cache-Control': 'no-store', 'X-FL-Paper-Version': str(row['version']),
            # The pages warn from `ship_to_missing` in their own answers; this says the same for this very print.
            'X-FL-Ship-To-Missing': 'yes' if bill['address_missing'] else 'no'})
