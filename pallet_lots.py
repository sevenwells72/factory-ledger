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
* Only when the product is on ONE stock line of the ORDER (review of 2026-12-20). With two lines of one
  product the recording of one line can change what the other may take (a reservation set free, stock a
  chosen line uses), so FL could not promise that Record posts the draft: such a product is suggested as
  before, on the draft and on the slip alike, and the note says the oldest lots are suggested.
* Only stock Ship could take anyway: the same list the oldest-first suggestion reads
  (`api.available_lots_for_product`, posted stock, other orders' reservations left alone) through the
  same filter (`kosher_tiers.sale_lots`: no lot on hold, Yoshon and extra-kosher rules). A matching lot
  with too little takes what it has.
* When a product has a label date and no lot, or not enough, made on it, the draft says so
  (`SHIP_LOTS_OLDEST_FIRST`, a note that needs no tick) and those pounds are suggested oldest first.
  The note gives each product the sentence that is true for it (`note`): no lot, or not enough, of the
  label date; the product is on more than one line of the order; or, for any other reason nothing was
  suggested, only that the oldest lots are suggested. An inner fault says nothing.

How the suggestion reaches the shipment. `ship_tickets.py::def validate` asks `for_ticket` at prepare only
(never at Record). The lots it answers are written into the ticket as the line's `lot_allocations`, the
very field a person's own choice on the Ship form fills, and `lot_suggestion` on the ticket says FL chose
them by the label dates. From there on the ticket is an ordinary ticket with chosen lots: Record checks
and posts those lots and pounds through the code that has always posted chosen lots, or refuses if the
stock is no longer there. After posting, Record compares what was posted for each suggested line with the
lots on the ticket (`posted_as_suggested`) and undoes the whole shipment if they differ; the draft is then
stale and the person prepares again. A ticket prepared before this existed carries no such lots and is
recorded as before. A line where no lot matched is left untouched and takes the old path end to end.

Issue 497 (owner, 2026-12-20): the same check now covers EVERY Ship ticket, suggested or not. Record compares
what it posted, per order line and lot, with the lines the confirmed draft showed (the draft saved with the
ticket) and undoes the whole shipment when they differ in a line, a lot or the pounds (`posted_as_suggested`
with `draft`, `drafted_lots`, `posted_lots`). Found with two lines of one product, a lot chosen by hand on
one of them and stock so tight that the two lines compete: the draft showed 40 lb for the second line, Record
posted 20 lb and answered that it worked.

One function, `plans`, answers both the Ship draft (`for_ticket`, with the pounds on the ticket) and the
packing slip's forecast (`for_slip` in `packing_list.py::def slip_lots`, with the pounds on the pallets,
`pallet_entry.ship_fill`). A ticket that ships what is on the pallets asks with the same inputs, so the
slip's LOT # column shows the lots and pounds of that draft: for a line `plans` answers, the pounds of this
shipment only (the balance that stays adds no lot), the suggested lots, or, where nothing is suggested,
the lots of Ship's own function. They may differ only where they must: the person chose other lots on the
Ship form after the slip was printed; the ticket ships other pounds than the pallets carry; and an order
the rule is off for (an undated pallet, no pallet), where the slip keeps its old forecast to the letter.
The forecast lots are not part of the slip's order mark (`bill_of_lading.py::def slip_order_shown`), so a
slip already printed does not read "changed" because of this. A print record from before card B69 holds
only the whole paper's mark, forecast included: `bill_of_lading.py::def _slip_same` compares it with the
forecast of that time too (`slip_lots(..., by_label_date=False)`: the old loop, untouched).

Read only. Every entry point runs in a savepoint: a fault is logged and the old suggestion stands.
"""
import logging
import re
from datetime import date
from decimal import Decimal

import baking_date
import kosher_tiers
import order_notices
import pallet_entry

logger = logging.getLogger(__name__)

CODE = 'SHIP_LOTS_OLDEST_FIRST'
RULE = 'pallet_label_dates'
THOSE_EN, CHECK_EN = 'For those pounds FL suggests the oldest lots, as before.', 'Check the lot on the cases; if it is another one, choose the actual lots on the Ship form.'
THOSE_ES, CHECK_ES = 'Para esas libras FL sugiere los lotes más antiguos, como antes.', 'Revise el lote en las cajas; si es otro, elija los lotes reales en el formulario de Enviar.'
REST_EN, REST_ES = f'{THOSE_EN} {CHECK_EN}', f'{THOSE_ES} {CHECK_ES}'
# Why a product with dated pallets got the oldest lots, and the sentence that is true for it.
NO_LOT, TWO_LINES, OTHER = 'label_date', 'two_lines', 'other'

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
    """The draft's note: for these products the suggestion fell back to the oldest lots, each with the sentence
    that is true for its reason. `products`: [{'product_id', 'product', 'reason', 'label_dates': [date, ...]}].
    * NO_LOT: no lot, or not enough, made on the label dates (also when the label-date lots covered only part).
    * TWO_LINES: the product is on more than one line of the order, so nothing was suggested for it.
    * OTHER: nothing was suggested for another reason (the lots found do not cover the line, or the plan did not
      pass the check a person's chosen lots pass): only that the oldest lots are suggested."""
    dated = [p for p in products if p['reason'] == NO_LOT]
    en = [f"{p['product']}: FL has no lot, or not enough, made on {_days(p['label_dates'], 'en')} (the date on the pallet labels)." for p in dated]
    es = [f"{p['product']}: FL no tiene un lote, o no tiene suficiente, hecho el {_days(p['label_dates'], 'es')} "
          '(la fecha de las etiquetas de las tarimas).' for p in dated]
    if dated:
        en.append(THOSE_EN)
        es.append(THOSE_ES)
    for p in products:
        if p['reason'] == TWO_LINES:
            en.append(f"{p['product']} is on more than one line of this order, so FL suggests the oldest lots for it, as before.")
            es.append(f"{p['product']} está en más de una línea de este pedido, así que FL sugiere los lotes más antiguos, como antes.")
        elif p['reason'] == OTHER:
            en.append(f"FL suggests the oldest lots for {p['product']}, as before.")
            es.append(f"FL sugiere los lotes más antiguos para {p['product']}, como antes.")
    return {'code': CODE, 'requires_ack': False, 'message': ' '.join([*en, CHECK_EN]), 'message_es': ' '.join([*es, CHECK_ES]),
            'products': [{'product_id': p['product_id'], 'product': p['product'], 'reason': p['reason'],
                          'label_dates': [day.isoformat() for day in p['label_dates']]} for p in products]}


def plans(api, cur, order_id, pounds=None):
    """THE one function behind the Ship draft and the packing slip's forecast (review of 2026-12-20, round 2).

    None when the rule is off for the order (`label_dates`). Otherwise {'lines': {order line id: plan}, 'open':
    {product id: {label date: pounds no lot of that date was found for}}}, one plan per stock line of the order
    whose product is on the dated pallets (a line with no pounds to ship: `need_lb` 0 and no lots).

    `pounds`: {order line id: pounds to ship}. None: the pounds on the pallets (`pallet_entry.ship_fill`, what
    "Fill all remaining quantities" fills on the Ship form). The slip passes None; the Ship draft passes the
    pounds on its ticket. A ticket that ships what is on the pallets therefore asks with the very same inputs,
    and both show the same lots and pounds.

    A plan: {'product_id', 'product', 'need_lb', 'suggested', 'matched_lb', 'reason', 'lots': [{'lot_id',
    'lot_code', 'quantity_lb'}]}. `reason`: why pounds of the line get the oldest lots, for the note (`note`).
    * `suggested` True: lots of the label dates first (`line_plan`), covering the whole of `need_lb` and passing
      the check a person's chosen lots pass. Only when the product is on ONE stock line of the ORDER: with two
      lines of one product nothing is suggested, for the draft and for the slip alike.
    * `suggested` False: `lots` is what Ship suggests without this rule, from Ship's own function
      (`main.py::def _sales_order_ship_plan`, the line's reserved lots, then the oldest it may take), for
      `need_lb`; [] when that function refuses."""
    wanted = label_dates(cur, order_id)
    if wanted is None:
        return None
    cur.execute("""SELECT sol.id AS line_id, sol.product_id, p.name, sol.line_status, COALESCE(p.is_service, false) AS is_service,
                          sol.quantity_lb - sol.quantity_shipped_lb AS remaining_lb
                   FROM sales_order_lines sol JOIN products p ON p.id = sol.product_id
                   WHERE sol.sales_order_id = %s AND sol.line_status != 'cancelled' ORDER BY sol.id""", (order_id,))
    lines = [dict(row) for row in cur.fetchall()]
    on_order = {}
    for line in lines:
        if not line['is_service']:
            on_order[line['product_id']] = on_order.get(line['product_id'], 0) + 1
    if pounds is None:
        pallet_entry.ship_fill(cur, order_id, lines)
        pounds = {line['line_id']: line.get('on_pallets_lb') for line in lines}
    eps, found = api.BALANCE_EPSILON, {}
    for line in lines:
        pid, line_id = line['product_id'], line['line_id']
        need = float(pounds.get(line_id) or 0)
        if line['is_service'] or pid not in wanted:
            continue
        plan = {'product_id': pid, 'product': line['name'], 'need_lb': max(need, 0.0), 'suggested': False, 'matched_lb': 0.0, 'lots': [],
                'reason': TWO_LINES if on_order[pid] != 1 else OTHER}
        found[line_id] = plan
        if need <= eps:
            continue                                            # nothing of this line ships: no lots
        if on_order[pid] == 1:
            tried = line_plan(api, cur, pid, line_id, need, wanted[pid])
            if tried['matched_lb'] <= eps:
                plan['reason'] = NO_LOT                          # no lot of a label date that this line may take
            if tried['matched_lb'] > eps and tried['short_lb'] <= eps:
                picked = [{'lot_id': lot['lot_id'], 'quantity_lb': lot['quantity_lb']} for lot in tried['lots']]
                try:
                    checked = api._sales_order_ship_plan(cur, pid, line_id, need, lock=False, persist_expired=False,
                                                         lot_allocations=picked, require_full=True)
                    if float(checked['actual_ship_lb']) + eps >= need:
                        plan.update(suggested=True, matched_lb=tried['matched_lb'], lots=tried['lots'], reason=NO_LOT)
                        wanted[pid] = tried['wanted_left']
                except Exception as exc:                        # a refusal in plain Python; no statement failed
                    if not hasattr(exc, 'status_code'):
                        raise
                    logger.warning('SHIP_LABEL_LOTS_SKIPPED order %s line %s: %s', order_id, line_id, getattr(exc, 'detail', exc))
        if not plan['suggested']:
            try:
                usual = api._sales_order_ship_plan(cur, pid, line_id, need, lock=False, persist_expired=False)
                plan['lots'] = [{'lot_id': lot['lot_id'], 'lot_code': lot['lot_code'], 'quantity_lb': float(lot['quantity_lb'])}
                                for lot in usual['lots']]
            except Exception as exc:
                if not hasattr(exc, 'status_code'):
                    raise
    return {'lines': found, 'open': wanted}


def for_ticket(api, cur, order_id, lines):
    """For a Ship draft of an order (prepare only): ({line id: [{'lot_id', 'quantity_lb'}]}, note or None).

    `lines`: the ticket's lines as `ship_tickets.validate` holds them. `plans` is asked with the pounds of the
    ticket's stock lines; a line gets its lots only when its plan is `suggested` and the person chose no lots
    for it. Every other line is left alone and is suggested as before; nothing here can turn a request that was
    accepted before into a refusal. ({}, None) when the rule is off for the order, and on any fault."""
    def work():
        stock_lines = [row for row in lines if not row['product']['is_service']]
        found = plans(api, cur, order_id, {row['line_id']: float(row['quantity_lb']) for row in stock_lines})
        if found is None:
            return {}, None
        chosen, asked, matched, names, reason = {}, {}, {}, {}, {}
        for row in stock_lines:
            plan = found['lines'].get(row['line_id'])
            if row.get('lot_allocations') is not None or plan is None:
                continue
            pid = plan['product_id']
            names[pid] = row['product']['name']
            asked[pid] = asked.get(pid, 0.0) + plan['need_lb']
            reason[pid] = plan['reason']
            if plan['suggested']:
                chosen[row['line_id']] = [{'lot_id': lot['lot_id'], 'quantity_lb': lot['quantity_lb']} for lot in plan['lots']]
                matched[pid] = matched.get(pid, 0.0) + plan['matched_lb']
        fell = []
        for pid in sorted(asked, key=lambda p: (names[p], p)):
            open_days = sorted(day for day, left in found['open'][pid].items() if left > api.BALANCE_EPSILON)
            if asked[pid] - matched.get(pid, 0.0) > api.BALANCE_EPSILON and (open_days or reason[pid] != NO_LOT):
                fell.append({'product_id': pid, 'product': names[pid], 'reason': reason[pid], 'label_dates': open_days})
        return chosen, (note(fell) if fell else None)
    found = order_notices._safely(cur, f'SHIP_LABEL_LOTS_FAILED order {order_id}: the oldest lots are suggested', work)
    return found if found is not None else ({}, None)


def posted_lots(cur, shipment_id):
    """{(order line id, product id): {lot id: pounds}} the shipment took out of stock, the pounds as the book
    holds them (four decimals, summed exactly). A shipment without an order has no order line (None): its pounds
    are read per product and lot. Each ship entry is counted once, however many shipment lines point at it (a
    standalone entry has one shipment line per lot)."""
    cur.execute("""SELECT s.line_id, tl.product_id, tl.lot_id, -SUM(tl.quantity_lb) AS lb
                   FROM (SELECT DISTINCT transaction_id, sales_order_line_id AS line_id FROM shipment_lines
                         WHERE shipment_id = %s AND transaction_id IS NOT NULL) s
                   JOIN transaction_lines tl ON tl.transaction_id = s.transaction_id AND tl.quantity_lb < 0
                   GROUP BY 1, 2, 3""", (shipment_id,))
    posted = {}
    for row in cur.fetchall():
        posted.setdefault((row['line_id'], row['product_id']), {})[row['lot_id']] = _exact(row['lb'])
    return posted


def _exact(value):
    """A number of pounds as an exact decimal, unrounded (the book's own sums are already at four decimals)."""
    return value if isinstance(value, Decimal) else Decimal(str(value))


def drafted_lots(api, draft):
    """{(order line id, product id): {lot id: pounds}} the confirmed draft showed (`draft['lines'][n]['lots']`,
    the very lines the Ship draft lists, saved with the ticket at prepare). None when the saved draft does not
    hold them for every stock line: such a ticket is not compared.

    Each row of `lots` is one row the shipment posts (one ship entry per draft line, one row per lot in it), and
    the book keeps four decimals. So each row is rounded on its own, with the rounding of the book
    (`api.to_decimal`: four decimals, half up, what the numeric(14,4) column does when the row is written),
    BEFORE rows of one line or product and lot are added up. Adding the unrounded pounds first would differ from
    the book: four bulk rows of 33.333333 lb are 133.333332 lb on the draft and 4 x 33.3333 = 133.3332 lb posted.

    A value that cannot be read as a lot and its pounds raises (TypeError, ValueError, ArithmeticError): the
    caller treats that draft as one that does not hold the lots."""
    lines = (draft or {}).get('lines')
    if not isinstance(lines, list):
        return None
    shown = {}
    for line in lines:
        if not isinstance(line, dict) or 'is_service' not in line:
            return None
        if line['is_service']:
            continue
        if not isinstance(line.get('lots'), list) or line.get('product_id') is None:
            return None
        lots = shown.setdefault((line.get('line_id'), line['product_id']), {})
        for lot in line['lots']:
            if not isinstance(lot, dict) or lot.get('lot_id') is None or lot.get('quantity_lb') is None:
                return None
            if isinstance(lot['quantity_lb'], bool) or not isinstance(lot['quantity_lb'], (int, float)):
                raise TypeError(f"pounds {lot['quantity_lb']!r}")
            pounds = api.to_decimal(lot['quantity_lb'])            # raises for a number that is not finite
            if pounds > 0:
                lots[lot['lot_id']] = lots.get(lot['lot_id'], Decimal(0)) + pounds
    return shown


def _same(api, want, got):
    return set(want) == set(got) and all(abs(want[lot] - got[lot]) <= api.BALANCE_EPSILON for lot in want)


def posted_as_suggested(api, cur, payload, shipment_id, draft=None):
    """At Record, after the posting and before anything is kept: whether the shipment was posted as confirmed.

    * Issue 497 (owner, 2026-12-20), every Ship ticket: with `draft`, the draft saved with the ticket, every stock
      line is posted from exactly the lots and pounds that draft showed (`drafted_lots`, each row at the book's
      rounding, against `posted_lots`, within `BALANCE_EPSILON`): no line or lot more, none less. A saved draft
      that does not hold the lots per line, or holds values that cannot be read as lots and pounds, is not
      compared (the second is logged): the shipment is recorded as before. Only the reading of the draft is
      forgiven; a fault of the database is not caught here.
    * Issue 490: every line FL suggested lots for (`lot_suggestion` on the ticket) was posted from exactly the
      lots and pounds on the ticket. A ticket without a suggestion has nothing to compare here."""
    posted = posted_lots(cur, shipment_id)
    shown = None
    if draft is not None:
        try:
            shown = drafted_lots(api, draft)
        except (TypeError, ValueError, ArithmeticError, AttributeError, KeyError) as exc:
            logger.warning('SHIP_DRAFT_NOT_COMPARED shipment %s: the saved draft cannot be read as lots and pounds (%s: %s)',
                           shipment_id, type(exc).__name__, exc)
    if shown is not None:
        eps = _exact(api.BALANCE_EPSILON)
        shown = {key: lots for key, lots in shown.items() if lots}
        if set(shown) != set(posted) or any(
                set(shown[key]) != set(posted[key]) or any(abs(shown[key][lot] - posted[key][lot]) > eps for lot in shown[key])
                for key in shown):
            return False
    suggested = set((payload.get('lot_suggestion') or {}).get('line_ids') or [])
    for line in payload['lines'] if suggested else ():
        if line['line_id'] not in suggested:
            continue
        want = {}
        for lot in line.get('lot_allocations') or []:
            want[lot['lot_id']] = want.get(lot['lot_id'], 0.0) + float(lot['quantity_lb'])
        got = {}
        for (line_id, _product), lots in posted.items():
            if line_id == line['line_id']:
                got.update({lot: float(lb) for lot, lb in lots.items()})
        if not _same(api, want, got):
            return False
    return True


def for_slip(api, cur, order_id):
    """For the packing slip's forecast before a shipment: {order line id: {'need_lb', 'lots': [{'id', 'lot_code',
    'supplier_lot_code', 'available'}]}}: for every line `plans` answers for the pounds on the pallets, the
    pounds of this shipment and the lots and pounds Ship's draft shows for them (`available`: the pounds from
    the lot). The slip keeps its own forecast for every other line. {} when the rule is off for the order, and
    on any fault."""
    def work():
        found = plans(api, cur, order_id)
        if found is None:
            return {}
        shown = {}
        for line_id, plan in found['lines'].items():
            cur.execute('SELECT id, supplier_lot_code FROM lots WHERE id = ANY(%s)', ([lot['lot_id'] for lot in plan['lots']],))
            supplier = {row['id']: row['supplier_lot_code'] for row in cur.fetchall()}
            shown[line_id] = {'need_lb': plan['need_lb'],
                              'lots': [{'id': lot['lot_id'], 'lot_code': lot['lot_code'], 'supplier_lot_code': supplier.get(lot['lot_id']),
                                        'available': lot['quantity_lb']} for lot in plan['lots']]}
        return shown
    found = order_notices._safely(cur, f'SLIP_LABEL_LOTS_FAILED order {order_id}: the oldest lots are forecast', work)
    return found or {}
