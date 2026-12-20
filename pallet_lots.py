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
* "Made on that date" (`made_days`): the date the lot code names, because the case carries the lot code and
  "the code on the case is what counts" (`baking_date.py`: a bulk case keeps the batch's lot, which names
  the baking day, such as `DEC 19 2026` or `B26-1219-001`; the daily Pack names a pouch lot by its packing
  day, `2026-12-19`). A lot whose code names no production day (a typed code without a date, or a
  receiving or found code such as `26-12-19-ABCD-001`, whose date is the day the stock came in) is made on
  the plant day of the posted Make or Pack that put stock into it. A lot with neither is never matched.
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
stock is no longer there. A ticket prepared before this existed carries no such lots and is recorded as
before. A line where no lot matched is left untouched and takes the old path end to end.

The packing slip's forecast (`packing_list.py::def slip_lots`) asks `for_slip`, which plans with the same
function (`line_plan`), so the LOT # column shows what Ship would suggest. The forecast lots are not part
of the slip's order mark (`bill_of_lading.py::def slip_order_shown`), so a slip already printed does not
read "changed" because of this.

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

_ISO = re.compile(r'^\d{4}-\d{2}-\d{2}$')
# 26-12-19-ABCD-001: the code FL makes up for a delivery or for found stock. Its date is the day the stock
# came in, never the day it was made.
_ARRIVAL = re.compile(r'^\d{2}-\d{2}-\d{2}-')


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


def code_day(code, near):
    """The production day a lot code names, or None. `near`: the day the lot was created, for a code
    without a year."""
    text = (code or '').strip().upper()
    if _ISO.match(text):
        try:
            return date.fromisoformat(text)
        except ValueError:
            return None
    if _ARRIVAL.match(text):
        return None
    return baking_date.date_in_code(text, near)


def made_days(cur, lot_ids):
    """{lot id: the days the lot was made on}. The day its code names; without one, the plant days of the
    posted Makes and Packs that put stock into it."""
    if not lot_ids:
        return {}
    cur.execute("""SELECT l.id, l.lot_code, (l.created_at AT TIME ZONE 'America/New_York')::date AS created,
               ARRAY(SELECT DISTINCT t.business_date FROM ledger_current_transaction_lines tl
                     JOIN ledger_current_transactions t ON t.id = tl.transaction_id
                     WHERE tl.lot_id = l.id AND tl.quantity_lb > 0 AND t.type IN ('make', 'pack')
                       AND t.effective_status = 'posted' AND t.business_date IS NOT NULL) AS made
        FROM lots l WHERE l.id = ANY(%s)""", (list(lot_ids),))
    days = {}
    for row in cur.fetchall():
        named = code_day(row['lot_code'], row['created'] or date.today())
        days[row['id']] = {named} if named else set(row['made'] or [])
    return days


def line_plan(api, cur, product_id, line_id, need_lb, wanted, used):
    """The lots FL suggests for one order line: lots made on the label dates first, the rest as before.

    `wanted`: {label date: pounds still to place} for the product; `used`: {lot id: unreserved pounds an
    earlier line of this shipment already took}. Neither is changed; the answer carries what this line would
    take from each (`wanted_left`, `used_now`), for the caller to keep when it uses the plan.
    Answers {'lots': [{'lot_id', 'lot_code', 'quantity_lb'}], 'matched_lb', 'short_lb', ...}."""
    eps = api.BALANCE_EPSILON
    lots = api.available_lots_for_product(cur, product_id, line_id, lock=False, persist_expired=False)
    lots = kosher_tiers.sale_lots(cur, product_id, lots, line_id=line_id)
    # What this line may take from a lot, as a chosen lot is checked (`main.py::def _sales_order_ship_plan`):
    # its own reservation on the lot, and the pounds nobody reserved.
    own = {lot['lot_id']: min(float(lot['reserved_this_line_lot'] or 0),
                              max(0.0, float(lot['on_hand']) - float(lot['reserved_others_lot'] or 0))) for lot in lots}
    free = {lot['lot_id']: max(0.0, float(lot['takeable'] or 0) - float(used.get(lot['lot_id'], 0.0))) for lot in lots}
    code = {lot['lot_id']: lot['lot_code'] for lot in lots}
    made = made_days(cur, list(code))
    left = float(need_lb)
    wanted_left, used_now, takes = dict(wanted), dict(used), {}

    def take_from(lot_id, limit):
        took = 0.0
        for pool in (own, free):
            part = min(limit - took, pool[lot_id])
            if part <= eps:
                continue
            pool[lot_id] -= part
            took += part
            if pool is free:
                used_now[lot_id] = used_now.get(lot_id, 0.0) + part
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
            used_now[lot['lot_id']] = used_now.get(lot['lot_id'], 0.0) + part
            takes[lot['lot_id']] = takes.get(lot['lot_id'], 0.0) + part
            left -= part
    picked = [{'lot_id': lot_id, 'lot_code': code[lot_id], 'quantity_lb': pounds} for lot_id, pounds in takes.items()]
    if picked and abs(left) <= eps:
        picked[-1]['quantity_lb'] += left                      # the lots add up to the line to the last fraction
        left = 0.0
    return {'lots': picked, 'matched_lb': matched, 'short_lb': max(0.0, left), 'wanted_left': wanted_left, 'used_now': used_now}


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
    stock, the person chose no lots for it, its product is on the dated pallets, at least one pound was
    placed on a lot of a label date, the plan covers the whole line, and the plan passes the very check a
    person's chosen lots pass. Every other line is left alone and is suggested as before.
    ({}, None) when the rule is off for the order, and on any fault."""
    def work():
        wanted = label_dates(cur, order_id)
        if wanted is None:
            return {}, None
        chosen, used, asked, matched, names = {}, {}, {}, {}, {}
        for row in lines:
            product = row['product']
            if product['is_service'] or row.get('lot_allocations') is not None or row['product_id'] not in wanted:
                continue
            pid, need = row['product_id'], float(row['quantity_lb'])
            names[pid] = product['name']
            asked[pid] = asked.get(pid, 0.0) + need
            plan = line_plan(api, cur, pid, row['line_id'], need, wanted[pid], used.get(pid, {}))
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
            wanted[pid], used[pid] = plan['wanted_left'], plan['used_now']
            matched[pid] = matched.get(pid, 0.0) + plan['matched_lb']
        fell = []
        for pid in sorted(asked, key=lambda p: (names[p], p)):
            open_days = sorted(day for day, pounds in wanted[pid].items() if pounds > api.BALANCE_EPSILON)
            if asked[pid] - matched.get(pid, 0.0) > api.BALANCE_EPSILON and open_days:
                fell.append({'product_id': pid, 'product': names[pid], 'label_dates': open_days})
        return chosen, (note(fell) if fell else None)
    found = order_notices._safely(cur, f'SHIP_LABEL_LOTS_FAILED order {order_id}: the oldest lots are suggested', work)
    return found if found is not None else ({}, None)


def for_slip(api, cur, order_id, lines):
    """For the packing slip's forecast before a shipment: {order line id: [{'lot_code', 'supplier_lot_code',
    'available'}]}, the lots Ship would suggest for that line (`line_plan`), `available` being the pounds
    suggested from the lot. Only lines whose product is on the dated pallets and for which a lot of a label
    date was found; the slip keeps its own oldest-first forecast for every other line. `lines`: the slip's
    order lines (`packing_list.slip_lots`). {} when the rule is off for the order, and on any fault."""
    def work():
        wanted = label_dates(cur, order_id)
        if wanted is None:
            return {}
        shown, used = {}, {}
        for line in lines:
            pid = line['product_id']
            if line['is_service'] or pid not in wanted:
                continue
            whole = float(line['quantity_lb'])
            rest = whole - float(line['quantity_shipped_lb'])
            plan = line_plan(api, cur, pid, line['id'], rest if rest > 0 else whole, wanted[pid], used.get(pid, {}))
            if plan['matched_lb'] <= api.BALANCE_EPSILON:
                continue
            wanted[pid], used[pid] = plan['wanted_left'], plan['used_now']
            cur.execute('SELECT id, supplier_lot_code FROM lots WHERE id = ANY(%s)', ([lot['lot_id'] for lot in plan['lots']],))
            supplier = {row['id']: row['supplier_lot_code'] for row in cur.fetchall()}
            shown[line['id']] = [{'id': lot['lot_id'], 'lot_code': lot['lot_code'], 'supplier_lot_code': supplier.get(lot['lot_id']),
                                  'available': lot['quantity_lb']} for lot in plan['lots']]
        return shown
    found = order_notices._safely(cur, f'SLIP_LABEL_LOTS_FAILED order {order_id}: the oldest lots are forecast', work)
    return found or {}
