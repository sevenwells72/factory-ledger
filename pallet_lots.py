"""Ship suggests the lots that are on the pallets (issue 490, item 1; owner, 2026-12-20). No migration.

The rehearsal: pallets labelled December 19, and Ship offered 160 lb of an old opening lot plus 40 lb of
the new one, because a suggestion was always the oldest lots first. Arturo had to choose the lots by hand
every time, and the packing slip's LOT # column showed the same guess.

The owner's rule: when EVERY pallet of the order on the floor carries a label date, Ship offers lots made
on that date first. This changes the SUGGESTION only. The person still confirms each lot, may still
choose other lots on the Ship form, and nothing about how a shipment or a void is posted changes.

* The rule is on for an order only with pallet entry (migration 125), at least one pallet line on the
  floor, and a label date on every one of them (`label_dates`). One line with "No date on label", no
  pallet, or no marker: nothing here runs and Ship suggests exactly as before.
* For each product, the lots "made on" a label date are offered first, up to the pounds the pallets with
  that date carry; several such lots, the oldest first. Whatever is still open is suggested as before:
  the line's own reserved lots, then the oldest lots.
* "Made on that date" (`made_days`, `code_day`): the date the lot code names, because the case carries the
  lot code and "the code on the case is what counts" (`baking_date.py`: a bulk case keeps the batch's lot,
  which names the baking day, such as `DEC 19 2026` or `B26-1219-001`; the daily Pack names a pouch lot by
  its packing day, `2026-12-19`). Only forms that are surely a production day are read: the month-name
  date with its year (also `LOT FEB 24 2026`, `APR 10 2026 LOT`, `FEB-03-2026`, `FEB-02-26`), the batch
  code FL makes up, and the daily Pack's date. A code that carries a date or a run of digits in any other
  form (a best-by `BB021627`, a receiving or found code `26-02-05-FOUND-006`, bare digits `020526`, a date
  without a year `DEC 15`) is of an UNKNOWN day: that lot is never matched, FL does not guess. Only a code
  that names no date at all (`LOT 7`) is made on the plant day of the posted Make or Pack that put stock
  into it. A lot with neither is never matched.
* Only when the product is on ONE line of the ticket (review of 2026-12-20). With two lines of one product
  the recording of one line can change what the other may take (a reservation set free, stock a chosen
  line uses), so FL could not promise that Record posts the draft: such a product is suggested as before,
  and the note says the oldest lots are suggested.
* Only stock Ship could take anyway: the same list the oldest-first suggestion reads
  (`api.available_lots_for_product`, posted stock, other orders' reservations left alone) through the
  same filter (`kosher_tiers.sale_lots`: no lot on hold, Yoshon and extra-kosher rules). A matching lot
  with too little takes what it has.
* When a product has a label date and no lot, or not enough, made on it, the draft says so
  (`SHIP_LOTS_OLDEST_FIRST`, a note that needs no tick) and those pounds are suggested oldest first.

How the suggestion reaches the shipment. `ship_tickets.py::def validate` asks `for_ticket` at prepare only
(never at Record). The lots it answers are written into the ticket as the line's `lot_allocations`, the
very field a person's own choice on the Ship form fills, and `lot_suggestion` on the ticket says FL chose
them by the label dates. From there on the ticket is an ordinary ticket with chosen lots: Record checks
and posts those lots and pounds through the code that has always posted chosen lots, or refuses if the
stock is no longer there. After posting, Record compares what was posted for each suggested line with the
lots on the ticket (`posted_as_suggested`) and undoes the whole shipment if they differ; the draft is then
stale and the person prepares again. A ticket prepared before this existed carries no such lots and is
recorded as before. A line where no lot matched is left untouched and takes the old path end to end.

The packing slip's forecast (`packing_list.py::def slip_lots`) asks `for_slip`, which plans with the same
function (`line_plan`), so the LOT # column shows what Ship would suggest. The forecast lots are not part
of the slip's order mark (`bill_of_lading.py::def slip_order_shown`), so a slip already printed does not
read "changed" because of this. A print record from before card B69 holds only the whole paper's mark,
forecast included: `bill_of_lading.py::def _slip_same` compares it with the oldest-first forecast of that
time too (`slip_lots(..., by_label_date=False)`).

Read only. Every entry point runs in a savepoint: a fault is logged and the old suggestion stands.
"""
import logging
import re
from datetime import date

import baking_date
import kosher_tiers
import order_notices
import pallet_entry

logger = logging.getLogger(__name__)

CODE = 'SHIP_LOTS_OLDEST_FIRST'
RULE = 'pallet_label_dates'
REST_EN = ('For those pounds FL suggests the oldest lots, as before. Check the lot on the cases; if it is another one, '
           'choose the actual lots on the Ship form.')
REST_ES = ('Para esas libras FL sugiere los lotes más antiguos, como antes. Revise el lote en las cajas; si es otro, '
           'elija los lotes reales en el formulario de Enviar.')

UNKNOWN = 'unknown'                 # the code carries a date or digits FL cannot read as the production day
_MONTH = 'JAN(?:UARY)?|FEB(?:RUARY)?|MAR(?:CH)?|APR(?:IL)?|MAY|JUNE?|JULY?|AUG(?:UST)?|SEP(?:T|TEMBER)?|OCT(?:OBER)?|NOV(?:EMBER)?|DEC(?:EMBER)?'
# DEC 19 2026, LOT FEB 24 2026, APR 10 2026 LOT, APR 12 2026 LOTE, FEB-03-2026, FEB-02-26: always with a year.
_WORDS = re.compile(rf'^(?:LOT[\s.\-]+)?({_MONTH})[\s.\-]*(\d{{1,2}})(?:[\s,.\-]+(\d{{4}})|[\s,.\-]+(\d{{2}}))(?:\s+LOTE?)?$')
_BATCH = re.compile(r'^B(\d{2})-(\d{2})(\d{2})-\d{3}$')          # B26-1219-001: the batch code FL makes up (baking day)
_ISO = re.compile(r'^(\d{4})-(\d{2})-(\d{2})$')                  # 2026-12-19: the daily Pack's lot (packing day)
_ANY_MONTH = re.compile(rf'(?<![A-Z])(?:{_MONTH})(?![A-Z])')


def label_dates(cur, order_id):
    """{product id: {label date: pounds on the floor}} when the rule is on for this order, else None: pallet
    entry is off, no pallet line is on the floor, or one of them has no label date."""
    if not pallet_entry.active(cur):
        return None
    current = pallet_entry.compare(cur, order_id)[1]
    if not current or any(e['no_label_date'] or e['label_date'] is None for e in current):
        return None
    wanted = {}
    for e in current:
        days = wanted.setdefault(e['product_id'], {})
        days[e['label_date']] = days.get(e['label_date'], 0.0) + float(e['on_floor_lb'])
    return wanted


def code_day(code):
    """What a lot code says about the day the lot was made: the day, when the code is one of the forms that
    surely name a production day; UNKNOWN, when it carries a date or digits in any other form (best-by,
    receiving or found code, bare digits, a date without a year: never guessed); None, when it names no date
    at all."""
    text = re.sub(r'\s+', ' ', (code or '').strip().upper())
    try:
        found = _WORDS.match(text)
        if found:
            year = int(found[3]) if found[3] else 2000 + int(found[4])
            return date(year, baking_date.MONTHS[found[1][:3]], int(found[2]))
        found = _BATCH.match(text)
        if found:
            return date(2000 + int(found[1]), int(found[2]), int(found[3]))
        found = _ISO.match(text)
        if found:
            return date(int(found[1]), int(found[2]), int(found[3]))
    except ValueError:
        return UNKNOWN                                          # FEB 30 2026: a date, and not one FL can read
    if _ANY_MONTH.search(text) or sum(ch.isdigit() for ch in text) >= 4:
        return UNKNOWN
    return None


def made_days(cur, lot_ids):
    """{lot id: the days the lot was made on}. The day its code names (`code_day`). A code of an unknown day:
    no day, the lot is never matched. Only a code that names no date at all takes the plant days of the posted
    Makes and Packs that put stock into the lot (a voided one made nothing)."""
    if not lot_ids:
        return {}
    cur.execute("""SELECT l.id, l.lot_code,
               ARRAY(SELECT DISTINCT t.business_date FROM ledger_current_transaction_lines tl
                     JOIN ledger_current_transactions t ON t.id = tl.transaction_id
                     WHERE tl.lot_id = l.id AND tl.quantity_lb > 0 AND t.type IN ('make', 'pack')
                       AND t.effective_status = 'posted' AND t.business_date IS NOT NULL) AS made
        FROM lots l WHERE l.id = ANY(%s)""", (list(lot_ids),))
    days = {}
    for row in cur.fetchall():
        named = code_day(row['lot_code'])
        days[row['id']] = set() if named == UNKNOWN else {named} if named else set(row['made'] or [])
    return days


def line_plan(api, cur, product_id, line_id, need_lb, wanted):
    """The lots FL suggests for one order line: lots made on the label dates first, the rest as before.

    `wanted`: {label date: pounds on the pallets} for the product; it is not changed, the answer carries what
    is left of it (`wanted_left`). The line must be the only line of its product in the shipment: nothing here
    knows what another line takes.
    Answers {'lots': [{'lot_id', 'lot_code', 'quantity_lb'}], 'matched_lb', 'short_lb', 'wanted_left'}."""
    eps = api.BALANCE_EPSILON
    lots = api.available_lots_for_product(cur, product_id, line_id, lock=False, persist_expired=False)
    lots = kosher_tiers.sale_lots(cur, product_id, lots, line_id=line_id)
    # What this line may take from a lot, as a chosen lot is checked (`main.py::def _sales_order_ship_plan`):
    # its own reservation on the lot, and the pounds nobody reserved.
    own = {lot['lot_id']: min(float(lot['reserved_this_line_lot'] or 0),
                              max(0.0, float(lot['on_hand']) - float(lot['reserved_others_lot'] or 0))) for lot in lots}
    free = {lot['lot_id']: max(0.0, float(lot['takeable'] or 0)) for lot in lots}
    code = {lot['lot_id']: lot['lot_code'] for lot in lots}
    made = made_days(cur, list(code))
    left = float(need_lb)
    wanted_left, takes = dict(wanted), {}

    def take_from(lot_id, limit):
        took = 0.0
        for pool in (own, free):
            part = min(limit - took, pool[lot_id])
            if part <= eps:
                continue
            pool[lot_id] -= part
            took += part
        if took > eps:
            takes[lot_id] = takes.get(lot_id, 0.0) + took
        return took

    matched = 0.0
    for day in sorted(wanted_left):
        for lot in lots:                                        # the oldest first among the lots of that day
            room = min(left, wanted_left[day])
            if room <= eps:
                break
            if day not in made.get(lot['lot_id'], ()):
                continue
            took = take_from(lot['lot_id'], room)
            left -= took
            wanted_left[day] -= took
            matched += took
    # The rest as before: the line's own reserved lots, then the oldest lots.
    for row in api._active_allocation_rows(cur, product_id):
        if left <= eps:
            break
        if row['lot_id'] is None or int(row['sales_order_line_id']) != int(line_id) or int(row['lot_id']) not in own:
            continue
        part = min(left, own[int(row['lot_id'])])
        if part > eps:
            own[int(row['lot_id'])] -= part
            takes[int(row['lot_id'])] = takes.get(int(row['lot_id']), 0.0) + part
            left -= part
    for lot in lots:
        if left <= eps:
            break
        part = min(left, free[lot['lot_id']])
        if part > eps:
            free[lot['lot_id']] -= part
            takes[lot['lot_id']] = takes.get(lot['lot_id'], 0.0) + part
            left -= part
    picked = [{'lot_id': lot_id, 'lot_code': code[lot_id], 'quantity_lb': pounds} for lot_id, pounds in takes.items()]
    if picked and abs(left) <= eps:
        picked[-1]['quantity_lb'] += left                      # the lots add up to the line to the last fraction
        left = 0.0
    return {'lots': picked, 'matched_lb': matched, 'short_lb': max(0.0, left), 'wanted_left': wanted_left}


def _days(days, lang):
    words = [baking_date._day(day, lang) for day in days]
    joiner = ' or ' if lang == 'en' else ' o '
    return words[0] if len(words) == 1 else ', '.join(words[:-1]) + joiner + words[-1]


def note(products):
    """The draft's note: for these products the suggestion fell back to the oldest lots.
    `products`: [{'product_id', 'product', 'label_dates': [date, ...]}]."""
    en = [f"{p['product']}: FL has no lot, or not enough, made on {_days(p['label_dates'], 'en')} (the date on the pallet labels)."
          for p in products]
    es = [f"{p['product']}: FL no tiene un lote, o no tiene suficiente, hecho el {_days(p['label_dates'], 'es')} "
          '(la fecha de las etiquetas de las tarimas).' for p in products]
    return {'code': CODE, 'requires_ack': False, 'message': ' '.join([*en, REST_EN]), 'message_es': ' '.join([*es, REST_ES]),
            'products': [{'product_id': p['product_id'], 'product': p['product'],
                          'label_dates': [day.isoformat() for day in p['label_dates']]} for p in products]}


def for_ticket(api, cur, order_id, lines):
    """For a Ship draft of an order (prepare only): ({line id: [{'lot_id', 'quantity_lb'}]}, note or None).

    `lines`: the ticket's lines as `ship_tickets.validate` holds them. A line gets lots here only when it is
    stock, it is the ONLY line of its product on the ticket, the person chose no lots for it, its product is on
    the dated pallets, at least one pound was placed on a lot of a label date, the plan covers the whole line,
    and the plan passes the very check a person's chosen lots pass. Every other line is left alone and is
    suggested as before; nothing here can turn a request that was accepted before into a refusal.
    ({}, None) when the rule is off for the order, and on any fault."""
    def work():
        wanted = label_dates(cur, order_id)
        if wanted is None:
            return {}, None
        stock_lines = [row for row in lines if not row['product']['is_service']]
        on_ticket = {}
        for row in stock_lines:
            on_ticket[row['product_id']] = on_ticket.get(row['product_id'], 0) + 1
        chosen, asked, matched, names = {}, {}, {}, {}
        for row in stock_lines:
            pid = row['product_id']
            if row.get('lot_allocations') is not None or pid not in wanted:
                continue
            need = float(row['quantity_lb'])
            names[pid] = row['product']['name']
            asked[pid] = asked.get(pid, 0.0) + need
            if on_ticket[pid] != 1:
                continue                                        # two lines of one product: suggested as before
            plan = line_plan(api, cur, pid, row['line_id'], need, wanted[pid])
            if plan['matched_lb'] <= api.BALANCE_EPSILON or plan['short_lb'] > api.BALANCE_EPSILON:
                continue
            picked = [{'lot_id': lot['lot_id'], 'quantity_lb': lot['quantity_lb']} for lot in plan['lots']]
            try:
                checked = api._sales_order_ship_plan(cur, pid, row['line_id'], need, lock=False, persist_expired=False,
                                                     lot_allocations=picked, require_full=True)
            except Exception as exc:                            # a refusal in plain Python; no statement failed
                if not hasattr(exc, 'status_code'):
                    raise
                logger.warning('SHIP_LABEL_LOTS_SKIPPED order %s line %s: %s', order_id, row['line_id'], getattr(exc, 'detail', exc))
                continue
            if float(checked['actual_ship_lb']) + api.BALANCE_EPSILON < need:
                continue
            chosen[row['line_id']] = picked
            wanted[pid] = plan['wanted_left']
            matched[pid] = plan['matched_lb']
        fell = []
        for pid in sorted(asked, key=lambda p: (names[p], p)):
            open_days = sorted(day for day, pounds in wanted[pid].items() if pounds > api.BALANCE_EPSILON)
            if asked[pid] - matched.get(pid, 0.0) > api.BALANCE_EPSILON and open_days:
                fell.append({'product_id': pid, 'product': names[pid], 'label_dates': open_days})
        return chosen, (note(fell) if fell else None)
    found = order_notices._safely(cur, f'SHIP_LABEL_LOTS_FAILED order {order_id}: the oldest lots are suggested', work)
    return found if found is not None else ({}, None)


def posted_as_suggested(api, cur, payload, shipment_id):
    """At Record, after the posting: whether every line FL suggested lots for (`lot_suggestion` on the ticket)
    was posted from exactly those lots with exactly those pounds. A ticket without a suggestion: True."""
    suggested = set((payload.get('lot_suggestion') or {}).get('line_ids') or [])
    if not suggested:
        return True
    cur.execute("""SELECT sl.sales_order_line_id AS line_id, tl.lot_id, -SUM(tl.quantity_lb) AS lb
                   FROM shipment_lines sl JOIN transaction_lines tl ON tl.transaction_id = sl.transaction_id AND tl.quantity_lb < 0
                   WHERE sl.shipment_id = %s AND sl.sales_order_line_id = ANY(%s) GROUP BY 1, 2""", (shipment_id, list(suggested)))
    posted = {}
    for row in cur.fetchall():
        posted.setdefault(row['line_id'], {})[row['lot_id']] = float(row['lb'])
    for line in payload['lines']:
        if line['line_id'] not in suggested:
            continue
        want = {}
        for lot in line.get('lot_allocations') or []:
            want[lot['lot_id']] = want.get(lot['lot_id'], 0.0) + float(lot['quantity_lb'])
        got = posted.get(line['line_id'], {})
        if set(want) != set(got) or any(abs(want[lot] - got[lot]) > api.BALANCE_EPSILON for lot in want):
            return False
    return True


def for_slip(api, cur, order_id, lines):
    """For the packing slip's forecast before a shipment: {order line id: [{'lot_code', 'supplier_lot_code',
    'available'}]}, the lots Ship would suggest for that line (`line_plan`), `available` being the pounds
    suggested from the lot. Only lines whose product is on the dated pallets, on one line of the order, and
    for which a lot of a label date was found; the slip keeps its own oldest-first forecast for every other
    line. `lines`: the slip's order lines (`packing_list.slip_lots`). {} when the rule is off for the order, and on any fault."""
    def work():
        wanted = label_dates(cur, order_id)
        if wanted is None:
            return {}
        shown, open_lines = {}, {}
        for line in lines:                                      # as Ship: only a product on one line of the order
            if not line['is_service']:
                open_lines[line['product_id']] = open_lines.get(line['product_id'], 0) + 1
        for line in lines:
            pid = line['product_id']
            whole = float(line['quantity_lb'])
            rest = whole - float(line['quantity_shipped_lb'])
            if line['is_service'] or pid not in wanted or open_lines.get(pid) != 1:
                continue
            plan = line_plan(api, cur, pid, line['id'], rest if rest > 0 else whole, wanted[pid])
            if plan['matched_lb'] <= api.BALANCE_EPSILON:
                continue
            cur.execute('SELECT id, supplier_lot_code FROM lots WHERE id = ANY(%s)', ([lot['lot_id'] for lot in plan['lots']],))
            supplier = {row['id']: row['supplier_lot_code'] for row in cur.fetchall()}
            shown[line['id']] = [{'id': lot['lot_id'], 'lot_code': lot['lot_code'], 'supplier_lot_code': supplier.get(lot['lot_id']),
                                  'available': lot['quantity_lb']} for lot in plan['lots']]
        return shown
    found = order_notices._safely(cur, f'SLIP_LABEL_LOTS_FAILED order {order_id}: the oldest lots are forecast', work)
    return found or {}
