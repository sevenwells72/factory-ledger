"""Ship suggests the lots that are on the pallets (issue 490, item 1; owner, 2026-12-20; `pallet_lots.py`).

The rehearsal: pallets labelled December 19, and Ship offered 160 lb of an old opening lot plus 40 lb of the new
one. Now, when every pallet of the order on the floor carries a label date, the draft offers the lots made on
that date first, in the amount the pallets with that date carry, and the rest oldest first as before. When no
lot, or not enough, was made on a label date the draft says so. One pallet without a date, no pallet, or no
pallet entry at all: exactly the old suggestion. The person's own choice still wins, Record posts what the
draft showed, and the packing slip forecasts the same lots without ever reading "changed" for it."""
from datetime import date, timedelta
from pathlib import Path

import pytest

import bill_of_lading
import main
import packing_list
import pallet_lots
from tests.test_actor_attribution import client, actors  # noqa: F401  (fixtures)
from tests.test_bill_of_lading import slip
from tests.test_pallet_entry import add, confirm, key, look, make_order, named, on  # noqa: F401
from tests.test_reprint_papers import SLIP, enforce, note as order_note, papers, printed, printed_before, prints, record, states  # noqa: F401
from tests.test_sales_order_readiness import _allocate
from tests.test_ship_tickets import ship_body, shipping, storage  # noqa: F401
from tests.test_trusted_browsers import migrated, people  # noqa: F401
from tests.test_write_tickets import headers, ticket_row
from tests.test_yoshon_marks import marked, seasons_world, world  # noqa: F401

pytestmark = pytest.mark.db
ROOT = Path(__file__).resolve().parents[1]
CODE = 'SHIP_LOTS_OLDEST_FIRST'
REST_EN = ('For those pounds FL suggests the oldest lots, as before. Check the lot on the cases; if it is another one, '
           'choose the actual lots on the Ship form.')
REST_ES = ('Para esas libras FL sugiere los lotes más antiguos, como antes. Revise el lote en las cajas; si es otro, '
           'elija los lotes reales en el formulario de Enviar.')
CHECK_EN = 'Check the lot on the cases; if it is another one, choose the actual lots on the Ship form.'
CHECK_ES = 'Revise el lote en las cajas; si es otro, elija los lotes reales en el formulario de Enviar.'
MONTHS_ES = ('enero', 'febrero', 'marzo', 'abril', 'mayo', 'junio', 'julio', 'agosto', 'septiembre', 'octubre', 'noviembre', 'diciembre')


@pytest.fixture
def order(client, db_cursor, shipping, key):
    return make_order(client, db_cursor, shipping, key)                       # four 25 lb cases of Granola: 100 lb


@pytest.fixture
def today():
    return main.get_plant_now().date()


def words(day):
    """A label date as the note says it, in English and in Spanish."""
    return f"{day.strftime('%B')} {day.day}", f'{day.day} de {MONTHS_ES[day.month - 1]}'


def case_code(day):
    """The lot code a bulk case carries: the day it was baked, as CNS writes it (DEC 19 2026)."""
    return day.strftime('%b %d %Y').upper()


def new_lot(cur, shipping, code, lb, made=None, kind='pack', days_old=0):
    """A lot of Granola with posted stock, newer than the opening lot unless `days_old` says otherwise.
    `made`: the day the Make or Pack that put the stock in happened; without it the stock was received."""
    food = shipping['products']['food']
    cur.execute("INSERT INTO lots(product_id, lot_code, received_at) VALUES(%s, %s, now() - %s * interval '1 day') RETURNING id",
                (food, code, days_old))
    lot = cur.fetchone()['id']
    if made:
        cur.execute("INSERT INTO transactions(type, occurred_at) VALUES(%s, %s::date + interval '12 hours') RETURNING id", (kind, made))
    else:
        cur.execute("INSERT INTO transactions(type) VALUES('receive') RETURNING id")
    txn = cur.fetchone()['id']
    cur.execute('INSERT INTO transaction_lines(transaction_id, product_id, lot_id, quantity_lb) VALUES(%s,%s,%s,%s)', (txn, food, lot, lb))
    return {'id': lot, 'code': code, 'txn': txn}


def opening(cur, shipping):
    """The old opening lot of the rehearsal: the seeded lot, made the oldest."""
    cur.execute("UPDATE lots SET received_at = now() - interval '90 days' WHERE id=%s", (shipping['lot_id'],))
    return {'id': shipping['lot_id'], 'code': shipping['lot_code']}


def prep(client, order, shipping, key, lb=100, lots=(), at=None, **line):
    """The Ship draft for `lb` of the Granola line, with each of `lots` confirmed by its full code.
    `at`: when it happened, for two drafts that must be the same to the letter."""
    confirmations = [{'lot_id': lot['id'], 'method': 'full_code', 'value': lot['code']} for lot in lots]
    body = ship_body(shipping, lines=[{'line_id': order['line']['id'], 'quantity_lb': lb, **line}], **({'occurred_at': at} if at else {}))
    if lots:
        body['lot_confirmations'] = confirmations
    r = client.post(f"/sales/orders/{order['id']}/ship/prepare", headers=headers(key), json=body)
    assert r.status_code == 200, r.text
    return r.json()


def stock(cur, shipping, lot, lb):
    """The lot holds exactly `lb` (the seeded opening lot starts with 2,000 lb)."""
    cur.execute("INSERT INTO transactions(type) VALUES('adjust') RETURNING id")
    cur.execute('INSERT INTO transaction_lines(transaction_id,product_id,lot_id,quantity_lb) VALUES(%s,%s,%s,%s)',
                (cur.fetchone()['id'], shipping['products']['food'], lot['id'], lb - main.lot_on_hand(cur, lot['id'])))
    return lot


def confirm_if_short(client, order):
    """Issue 496: pallets short of the order ship only once "going out short" is confirmed. The draft made before
    stays the draft that is recorded."""
    if look(client, order)['status'] == 'short':
        assert confirm(client, order).status_code == 201


def second_line(cur, order, lb):
    """A second line of Granola on the order (a customer who orders one product on two lines)."""
    cur.execute("""INSERT INTO sales_order_lines(sales_order_id, product_id, quantity_lb, unit_price, ordered_quantity, ordered_unit, ordered_case_weight_lb, amount)
                   SELECT sales_order_id, product_id, %s, unit_price, %s / ordered_case_weight_lb, ordered_unit, ordered_case_weight_lb, 0
                   FROM sales_order_lines WHERE id=%s RETURNING id""", (lb, lb, order['line']['id']))
    return cur.fetchone()['id']


def prep_lines(client, order, shipping, key, lines, lots):
    """The answer to preparing a Ship draft of several lines, each of `lots` confirmed by its full code."""
    body = ship_body(shipping, lines=lines)
    body['lot_confirmations'] = [{'lot_id': lot['id'], 'method': 'full_code', 'value': lot['code']} for lot in lots]
    return client.post(f"/sales/orders/{order['id']}/ship/prepare", headers=headers(key), json=body)


def by_line(draft):
    """{line id: [(lot id, pounds)]} the draft shows."""
    return {l['line_id']: sorted((x['lot_id'], float(x['quantity_lb'])) for x in l['lots']) for l in draft['draft']['lines'] if not l['is_service']}


def posted_by_line(cur, receipt):
    """{line id: [(lot id, pounds)]} the shipment took out."""
    cur.execute("""SELECT sl.sales_order_line_id AS line, tl.lot_id, -sum(tl.quantity_lb) AS lb FROM shipment_lines sl
                   JOIN transaction_lines tl ON tl.transaction_id = sl.transaction_id AND tl.quantity_lb < 0
                   WHERE sl.shipment_id = %s GROUP BY 1, 2""", (receipt['shipment_id'],))
    out = {}
    for row in cur.fetchall():
        out.setdefault(row['line'], []).append((row['lot_id'], float(row['lb'])))
    return {line: sorted(lots) for line, lots in out.items()}


def offered(draft):
    """[(lot id, pounds)] the draft shows for the Granola line, in its order."""
    line = next(l for l in draft['draft']['lines'] if not l['is_service'])
    return [(lot['lot_id'], float(lot['quantity_lb'])) for lot in line['lots']]


def said(draft):
    return next((w for w in draft['warnings'] if w['code'] == CODE), None)


def kept(cur, draft):
    """What the ticket holds: (the Granola line's lot_allocations, lot_suggestion)."""
    payload = ticket_row(cur, draft)['payload']
    return payload['lines'][0].get('lot_allocations'), payload.get('lot_suggestion')


def posted(cur, receipt, product_id):
    """[(lot id, pounds)] the shipment took out, by lot."""
    cur.execute("""SELECT tl.lot_id, sum(tl.quantity_lb) AS lb FROM shipment_lines sl
                   JOIN transaction_lines tl ON tl.transaction_id = sl.transaction_id AND tl.product_id = %s
                   WHERE sl.shipment_id = %s GROUP BY tl.lot_id ORDER BY tl.lot_id""", (product_id, receipt['shipment_id']))
    return sorted((r['lot_id'], float(r['lb'])) for r in cur.fetchall())


def old_suggestion(monkeypatch):
    """The code of before: no label-date suggestion, on the draft or on the slip."""
    monkeypatch.setattr(pallet_lots, 'for_ticket', lambda *a, **k: ({}, None))
    monkeypatch.setattr(pallet_lots, 'for_slip', lambda *a, **k: {})


def forecast(cur, order, shipping):
    """[(lot code, pounds)] the packing slip forecasts for Granola before a shipment."""
    cur.execute('SELECT name FROM products WHERE id=%s', (shipping['products']['food'],))
    name = cur.fetchone()['name']
    _lines, lots, shipped = packing_list.slip_lots(main, cur, order['id'])
    assert shipped is False
    return [(a['lot_code'], float(a['qty_display'].split(' lb')[0])) for a in lots if a['product_name'] == name]


# ───────────────────────── what "made on that date" means ─────────────────────────

UNKNOWN = pallet_lots.UNKNOWN
SHAPES = [                                       # the shapes of lot codes on record (review of 2026-12-20)
    ('DEC 19 2026', date(2026, 12, 19)),         # on a bulk case: the day it was baked
    ('B26-1214-001', date(2026, 12, 14)),        # the batch code FL makes up
    ('2026-04-13', date(2026, 4, 13)),           # the daily Pack's pouch lot
    ('APR 10 2026 Lot', date(2026, 4, 10)), ('APR 12 2026 Lote', date(2026, 4, 12)), ('LOT FEB 24 2026', date(2026, 2, 24)),
    ('FEB-03-2026', date(2026, 2, 3)), ('FEB-02-26', date(2026, 2, 2)), ('dec 1 2026', date(2026, 12, 1)),
    ('BB021627', UNKNOWN), ('BB022427 Lot', UNKNOWN),                           # best-by: never a production day
    ('26-02-05-FOUND-006', UNKNOWN), ('26-12-10-ABCD-001', UNKNOWN),            # the day stock came in
    ('020526', UNKNOWN), ('612141', UNKNOWN), ('261212585122', UNKNOWN), ('SW2605619', UNKNOWN),   # digits: never guessed
    ('26-02-25', UNKNOWN), ('DEC 15', UNKNOWN),                                 # year first or no year: never guessed
    ('FEB 30 2026', UNKNOWN), ('2026-13-45', UNKNOWN), ('DEC192026', UNKNOWN), ('DEC 19 2026 B', UNKNOWN),
    ('LOT 7', None), ('TRIAL', None), ('', None),                               # no date at all
]


@pytest.mark.parametrize('code, day', SHAPES)
def test_the_day_a_lot_code_names(code, day):
    assert pallet_lots.code_day(code) == day


def void(cur, txn):
    cur.execute("""INSERT INTO ledger_corrections(target_table, target_id, event_type, previous_values, replacement_values, reason)
                   VALUES ('transactions', %s, 'void', '{}', '{}', 'test void')""", (txn,))
    cur.execute('SELECT effective_status FROM ledger_current_transactions WHERE id=%s', (txn,))
    assert cur.fetchone()['effective_status'] == 'voided'


def test_made_on_the_code_first_and_the_posted_make_or_pack_only_for_a_code_without_a_date(db_cursor, shipping, today):
    yesterday = today - timedelta(days=1)
    by_code = new_lot(db_cursor, shipping, 'LOT ' + case_code(yesterday), 10, made=today)   # packed today, the case says yesterday
    by_pack = new_lot(db_cursor, shipping, 'LOT 7', 10, made=today)
    by_make = new_lot(db_cursor, shipping, 'LOT 8', 10, made=yesterday, kind='make')
    best_by = new_lot(db_cursor, shipping, 'BB021627', 10, made=today)                     # a date FL cannot read: unknown day
    no_year = new_lot(db_cursor, shipping, today.strftime('%b %d').upper(), 10, made=today)
    arrival = new_lot(db_cursor, shipping, today.strftime('%y-%m-%d-ABCD-001'), 10, made=today)
    received = new_lot(db_cursor, shipping, 'LOT 9', 10)
    ids = [lot['id'] for lot in (by_code, by_pack, by_make, best_by, no_year, arrival, received)]
    assert pallet_lots.made_days(db_cursor, ids) == {by_code['id']: {yesterday}, by_pack['id']: {today}, by_make['id']: {yesterday},
                                                     best_by['id']: set(), no_year['id']: set(), arrival['id']: set(), received['id']: set()}
    # A Pack that was voided made nothing.
    void(db_cursor, by_pack['txn'])
    assert pallet_lots.made_days(db_cursor, [by_pack['id']]) == {by_pack['id']: set()}


def test_a_lot_whose_code_names_another_day_or_an_unreadable_one_is_not_offered_for_the_day_it_was_packed(client, db_cursor, papers, order, shipping, key, today):
    old = opening(db_cursor, shipping)
    new_lot(db_cursor, shipping, 'LOT ' + case_code(today - timedelta(days=1)), 500, made=today)   # LOT FEB 24 2026, packed Feb 25
    new_lot(db_cursor, shipping, 'BB021627', 500, made=today)
    new_lot(db_cursor, shipping, today.strftime('%b %d').upper(), 500, made=today)                  # DEC 15: no year
    add(client, order, 4)                                                     # labelled today
    draft = prep(client, order, shipping, key, lots=[old])
    assert offered(draft) == [(old['id'], 100.0)] and said(draft) is not None and kept(db_cursor, draft) == (None, None)


# ───────────────────────── the Ship draft ─────────────────────────

def test_the_rehearsal_the_lot_of_the_label_date_is_offered_first_and_recorded(client, db_cursor, papers, order, shipping, key, today):
    old, food = opening(db_cursor, shipping), order['food']
    new = new_lot(db_cursor, shipping, case_code(today), 500)
    assert add(client, order, 4).status_code == 201                           # one pallet, four cases, labelled today
    assert pallet_lots.label_dates(db_cursor, order['id']) == {food: {today: 100.0}}
    draft = prep(client, order, shipping, key, lots=[new])
    assert offered(draft) == [(new['id'], 100.0)] and said(draft) is None and draft['can_commit'] is True
    # The ticket holds the suggested lots as the line's chosen lots, and says FL chose them by the label dates.
    assert kept(db_cursor, draft) == ([{'lot_id': new['id'], 'quantity_lb': 100.0}],
                                      {'rule': 'pallet_label_dates', 'line_ids': [order['line']['id']]})
    done = record(client, draft, key)
    assert done.status_code == 200, done.text
    assert posted(db_cursor, done.json(), food) == [(new['id'], -100.0)]       # nothing left the old opening lot
    assert main.lot_on_hand(db_cursor, old['id']) == 2000


def test_a_matching_lot_with_too_little_gives_what_it_has_then_the_oldest_and_the_draft_says_so(client, db_cursor, papers, order, shipping, key, today):
    old = opening(db_cursor, shipping)
    new = new_lot(db_cursor, shipping, case_code(today), 60)
    newest = new_lot(db_cursor, shipping, 'LOT 9', 500, made=today - timedelta(days=2))   # another day's, and not the oldest
    add(client, order, 4)
    draft = prep(client, order, shipping, key, lots=[new, old])
    assert offered(draft) == [(new['id'], 60.0), (old['id'], 40.0)] and newest['id'] not in dict(offered(draft))
    db_cursor.execute('SELECT name FROM products WHERE id=%s', (order['food'],))
    granola, (en, es) = db_cursor.fetchone()['name'], words(today)
    note = said(draft)
    assert note['requires_ack'] is False and draft['can_commit'] is True
    assert note['message'] == f'{granola}: FL has no lot, or not enough, made on {en} (the date on the pallet labels). {REST_EN}'
    assert note['message_es'] == f'{granola}: FL no tiene un lote, o no tiene suficiente, hecho el {es} (la fecha de las etiquetas de las tarimas). {REST_ES}'
    assert note['products'] == [{'product_id': order['food'], 'product': granola, 'reason': 'label_date', 'label_dates': [today.isoformat()]}]
    # Record posts exactly what the draft showed, with no tick for the note.
    done = record(client, draft, key)
    assert done.status_code == 200, done.text
    assert posted(db_cursor, done.json(), order['food']) == sorted([(new['id'], -60.0), (old['id'], -40.0)])


def test_two_label_dates_on_two_pallets_each_take_their_own_lot_the_oldest_of_a_date_first(client, db_cursor, papers, order, shipping, key, today):
    yesterday = today - timedelta(days=1)
    old = opening(db_cursor, shipping)
    of_today = new_lot(db_cursor, shipping, 'LOT 7', 500, made=today)         # made today by its Pack; the code names no day
    pouch = new_lot(db_cursor, shipping, yesterday.isoformat(), 30, days_old=2)           # the daily Pack's lot of yesterday
    later = new_lot(db_cursor, shipping, case_code(yesterday), 500, days_old=1)           # also yesterday's, entered later
    add(client, order, 2, label_date=today.isoformat())
    add(client, order, 2, pallet_number=2, label_date=yesterday.isoformat())
    assert pallet_lots.label_dates(db_cursor, order['id']) == {order['food']: {today: 50.0, yesterday: 50.0}}
    draft = prep(client, order, shipping, key, lots=[of_today, pouch, later])
    # 50 lb of yesterday: the older lot of that day gives its 30, the next one 20. Then 50 lb of today.
    assert offered(draft) == [(pouch['id'], 30.0), (later['id'], 20.0), (of_today['id'], 50.0)]
    assert said(draft) is None and old['id'] not in dict(offered(draft))
    done = record(client, draft, key)
    assert done.status_code == 200, done.text
    assert posted(db_cursor, done.json(), order['food']) == sorted([(pouch['id'], -30.0), (later['id'], -20.0), (of_today['id'], -50.0)])


def test_only_the_pounds_the_pallets_of_a_date_carry_go_to_that_date(client, db_cursor, papers, order, shipping, key, today):
    old = opening(db_cursor, shipping)
    new = new_lot(db_cursor, shipping, case_code(today), 500)
    add(client, order, 2)                                                     # 50 lb labelled today; the order has 100 lb
    draft = prep(client, order, shipping, key, lb=50, lots=[new])
    assert offered(draft) == [(new['id'], 50.0)] and said(draft) is None
    # A ticket for more than the pallets hold: the label date covers its 50 lb, the rest is oldest first. The
    # pallet check says the ticket is not what is on the pallets; this note has nothing to add.
    more = prep(client, order, shipping, key, lb=100, lots=[new, old])
    assert offered(more) == [(new['id'], 50.0), (old['id'], 50.0)] and said(more) is None
    assert 'SHIP_NOT_AS_PALLETS' in [w['code'] for w in more['warnings']]


def test_no_lot_of_the_label_date_falls_back_to_the_oldest_and_says_so(client, db_cursor, papers, order, shipping, key, today, monkeypatch):
    old = opening(db_cursor, shipping)
    other = new_lot(db_cursor, shipping, case_code(today - timedelta(days=5)), 500)        # made, but on another day
    add(client, order, 4)
    at = main.get_plant_now().isoformat()
    draft = prep(client, order, shipping, key, lots=[old], at=at)
    assert offered(draft) == [(old['id'], 100.0)] and other['id'] not in dict(offered(draft))
    db_cursor.execute('SELECT name FROM products WHERE id=%s', (order['food'],))
    granola, (en, es) = db_cursor.fetchone()['name'], words(today)
    assert said(draft) == {'code': CODE, 'requires_ack': False,
                           'message': f'{granola}: FL has no lot, or not enough, made on {en} (the date on the pallet labels). {REST_EN}',
                           'message_es': f'{granola}: FL no tiene un lote, o no tiene suficiente, hecho el {es} (la fecha de las etiquetas de las tarimas). {REST_ES}',
                           'products': [{'product_id': order['food'], 'product': granola, 'reason': 'label_date', 'label_dates': [today.isoformat()]}]}
    # Nothing matched, so the ticket is the ticket of before: no chosen lots on it, the same payload and hash.
    assert kept(db_cursor, draft) == (None, None)
    old_suggestion(monkeypatch)
    before = prep(client, order, shipping, key, lots=[old], at=at)
    assert before['payload_hash'] == draft['payload_hash'] and before['draft']['lines'] == draft['draft']['lines']
    assert said(before) is None


@pytest.mark.parametrize('pallets', ['one_without_a_date', 'none', 'pallet_entry_off'])
def test_without_a_date_on_every_pallet_the_suggestion_is_exactly_the_old_one(client, db_cursor, people, order, shipping, key, today, monkeypatch, pallets):
    old = opening(db_cursor, shipping)
    new = new_lot(db_cursor, shipping, case_code(today), 500)                 # the lot of the label date is there
    if pallets != 'pallet_entry_off':
        db_cursor.execute((ROOT / 'migrations/125_order_pallets.sql').read_text())
    if pallets == 'one_without_a_date':
        add(client, order, 2)
        assert add(client, order, 2, pallet_number=2, label_date=None, no_label_date=True).status_code == 201
    assert pallet_lots.label_dates(db_cursor, order['id']) is None
    at = main.get_plant_now().isoformat()
    draft = prep(client, order, shipping, key, lots=[old], at=at)
    assert offered(draft) == [(old['id'], 100.0)] and said(draft) is None and kept(db_cursor, draft) == (None, None)
    lots_now = forecast(db_cursor, order, shipping)
    assert lots_now == [(old['code'], 100.0)]
    # Byte for byte what the code of before answers: the same payload hash, the same draft, the same warnings, the same slip lots.
    old_suggestion(monkeypatch)
    before = prep(client, order, shipping, key, lots=[old], at=at)
    same = lambda d: {k: v for k, v in d['draft'].items() if k not in ('happened_vs_now_minutes',)}
    assert before['payload_hash'] == draft['payload_hash'] and same(before) == same(draft) and before['warnings'] == draft['warnings']
    assert forecast(db_cursor, order, shipping) == lots_now
    assert new['id'] not in dict(offered(draft))


def test_a_lot_on_hold_is_not_offered_even_with_the_label_date(client, db_cursor, papers, order, shipping, key, today):
    for name in ('101_kosher_oats_guard', '105_lot_holds'):
        db_cursor.execute((ROOT / f'migrations/{name}.sql').read_text())
    old = opening(db_cursor, shipping)
    held = new_lot(db_cursor, shipping, case_code(today), 500)
    db_cursor.execute("INSERT INTO lot_holds(lot_id, transaction_id, reason_code) VALUES (%s, %s, 'KOSHER_OATS_NOT_YASHAN')", (held['id'], held['txn']))
    add(client, order, 4)
    draft = prep(client, order, shipping, key, lots=[old])
    assert offered(draft) == [(old['id'], 100.0)] and said(draft) is not None   # as the old suggestion: never a held lot
    assert kept(db_cursor, draft) == (None, None)
    assert forecast(db_cursor, order, shipping) == [(old['code'], 100.0)]


def test_the_persons_own_choice_still_wins(client, db_cursor, papers, order, shipping, key, today):
    old = opening(db_cursor, shipping)
    new = new_lot(db_cursor, shipping, case_code(today), 500)
    add(client, order, 4)
    chosen = [{'lot_id': old['id'], 'quantity_lb': 100}]
    draft = prep(client, order, shipping, key, lots=[old], lot_allocations=chosen)
    assert offered(draft) == [(old['id'], 100.0)] and said(draft) is None      # nothing suggested, nothing to say
    allocations, suggestion = kept(db_cursor, draft)
    assert [(a['lot_id'], float(a['quantity_lb'])) for a in allocations] == [(old['id'], 100.0)] and suggestion is None
    done = record(client, draft, key)
    assert done.status_code == 200, done.text
    assert posted(db_cursor, done.json(), order['food']) == [(old['id'], -100.0)]
    assert main.lot_on_hand(db_cursor, new['id']) == 500


def test_record_never_suggests_stock_that_moved_refuses_and_an_older_draft_records_as_before(client, db_cursor, papers, order, shipping, key, today, monkeypatch):
    old = opening(db_cursor, shipping)
    new = new_lot(db_cursor, shipping, case_code(today), 60)
    add(client, order, 4)
    draft = prep(client, order, shipping, key, lots=[new, old])
    assert offered(draft) == [(new['id'], 60.0), (old['id'], 40.0)]
    # Between the draft and Record, 30 lb of the suggested lot goes elsewhere: Record does not re-plan, it refuses.
    db_cursor.execute("INSERT INTO transactions(type) VALUES('adjust') RETURNING id")
    db_cursor.execute('INSERT INTO transaction_lines(transaction_id,product_id,lot_id,quantity_lb) VALUES(%s,%s,%s,-30)',
                      (db_cursor.fetchone()['id'], order['food'], new['id']))
    refused = record(client, draft, key)
    assert refused.status_code == 409 and refused.json()['detail']['error_code'] == 'TICKET_STALE', refused.text
    assert refused.json()['detail']['blockers'][0]['code'] == 'INSUFFICIENT_STOCK'
    db_cursor.execute('SELECT count(*) AS n FROM shipments WHERE sales_order_id=%s', (order['id'],))
    assert db_cursor.fetchone()['n'] == 0
    # A draft made by the code of before (no lots on the ticket) is recorded by the code of now exactly as it was
    # prepared: the oldest lot, although a lot of the label date is in stock.
    with monkeypatch.context() as patch:
        old_suggestion(patch)
        before = prep(client, order, shipping, key, lots=[old])
    assert offered(before) == [(old['id'], 100.0)] and kept(db_cursor, before) == (None, None)
    done = record(client, before, key)
    assert done.status_code == 200, done.text
    assert posted(db_cursor, done.json(), order['food']) == [(old['id'], -100.0)]


def test_a_fault_in_the_suggestion_leaves_the_old_one(client, db_cursor, papers, order, shipping, key, today, monkeypatch):
    old = opening(db_cursor, shipping)
    new_lot(db_cursor, shipping, case_code(today), 500)
    add(client, order, 4)

    def broken(*a, **k):
        raise RuntimeError('no label dates today')
    monkeypatch.setattr(pallet_lots, 'made_days', broken)
    draft = prep(client, order, shipping, key, lots=[old])
    assert offered(draft) == [(old['id'], 100.0)] and said(draft) is None and kept(db_cursor, draft) == (None, None)
    assert forecast(db_cursor, order, shipping) == [(old['code'], 100.0)]


# ───────────────────────── Record posts the draft (review of 2026-12-20) ─────────────────────────

def test_one_product_on_two_lines_is_suggested_as_before_and_record_posts_the_draft(client, db_cursor, papers, shipping, key, today, monkeypatch):
    """Review finding 1. The old lot has 60 lb, the lot of the label date 100 lb of which another order reserved 40.
    Line A ships 60 lb and holds 40 lb of the old lot; line B ships 40 lb and holds 20 lb of the product. A lot
    suggested for one line would set A's reservation free at Record and the other line would be posted from other
    lots than the draft showed. So nothing is suggested for a product on two lines."""
    old = stock(db_cursor, shipping, opening(db_cursor, shipping), 60)
    new = new_lot(db_cursor, shipping, case_code(today), 100)
    other = make_order(client, db_cursor, shipping, key)
    _allocate(db_cursor, other['id'], other['line']['id'], other['food'], 40, lot_id=new['id'])
    order = make_order(client, db_cursor, shipping, key)
    a, b = order['line']['id'], second_line(db_cursor, order, 50)
    _allocate(db_cursor, order['id'], a, order['food'], 40, lot_id=old['id'])
    _allocate(db_cursor, order['id'], b, order['food'], 20)
    add(client, order, 4)
    lines = [{'line_id': a, 'quantity_lb': 60}, {'line_id': b, 'quantity_lb': 40}]
    with monkeypatch.context() as patch:
        old_suggestion(patch)
        before = prep_lines(client, order, shipping, key, lines, [new, old]).json()
    draft = prep_lines(client, order, shipping, key, lines, [new, old]).json()
    assert by_line(draft) == by_line(before) == {a: [(old['id'], 40.0), (new['id'], 20.0)], b: [(old['id'], 20.0), (new['id'], 20.0)]}
    assert kept(db_cursor, draft) == (None, None)
    # And the draft says why, truly: a lot of the label date is there; the product is on two lines.
    db_cursor.execute('SELECT name FROM products WHERE id=%s', (order['food'],))
    granola = db_cursor.fetchone()['name']
    assert said(draft)['requires_ack'] is False
    assert said(draft)['message'] == f'{granola} is on more than one line of this order, so FL suggests the oldest lots for it, as before. {CHECK_EN}'
    assert said(draft)['message_es'] == f'{granola} está en más de una línea de este pedido, así que FL sugiere los lotes más antiguos, como antes. {CHECK_ES}'
    confirm_if_short(client, order)
    done = record(client, draft, key)
    assert done.status_code == 200, done.text
    assert posted_by_line(db_cursor, done.json()) == by_line(draft)
    # The plan of an order with the product on two lines: nothing suggested, Ship's own lots for the pallet pounds.
    again = make_order(client, db_cursor, shipping, key)
    extra = second_line(db_cursor, again, 50)
    add(client, again, 4)
    found = pallet_lots.plans(main, db_cursor, again['id'])['lines']
    assert [(line, plan['suggested'], plan['need_lb']) for line, plan in sorted(found.items())] == [(again['line']['id'], False, 100.0), (extra, False, 0.0)]


@pytest.mark.parametrize('chosen_first', [True, False])
def test_a_choice_on_one_line_never_makes_the_other_line_of_the_product_a_refusal(client, db_cursor, papers, shipping, key, today, monkeypatch, chosen_first):
    """Review finding 2. The lot of the label date has 100 lb, the old lot 200 lb. The person chooses 60 lb of the
    label-date lot on one line; the other line is suggested as before (the old lot), in either order of the lines."""
    old = stock(db_cursor, shipping, opening(db_cursor, shipping), 200)
    new = new_lot(db_cursor, shipping, case_code(today), 100)
    order = make_order(client, db_cursor, shipping, key)
    a, b = order['line']['id'], second_line(db_cursor, order, 100)
    add(client, order, 4)
    chosen = {'line_id': a, 'quantity_lb': 60, 'lot_allocations': [{'lot_id': new['id'], 'quantity_lb': 60}]}
    plain = {'line_id': b, 'quantity_lb': 60}
    lines = [chosen, plain] if chosen_first else [plain, chosen]
    with monkeypatch.context() as patch:
        old_suggestion(patch)
        before = prep_lines(client, order, shipping, key, lines, [new, old])
    answer = prep_lines(client, order, shipping, key, lines, [new, old])
    assert before.status_code == answer.status_code == 200, answer.text
    assert by_line(answer.json()) == by_line(before.json()) == {a: [(new['id'], 60.0)], b: [(old['id'], 60.0)]}
    assert ticket_row(db_cursor, answer.json())['payload'].get('lot_suggestion') is None
    done = record(client, answer.json(), key)
    assert done.status_code == 200, done.text
    assert posted_by_line(db_cursor, done.json()) == by_line(answer.json())


def test_a_line_that_holds_another_lot_is_suggested_the_label_date_lot_and_record_posts_the_draft(client, db_cursor, papers, order, shipping, key, today):
    """One line of the product, with a reservation on the old lot: Record posts exactly the suggested lots, and
    lets go of the reservation only beyond what the line still has to ship (as for a lot chosen by hand)."""
    old = opening(db_cursor, shipping)
    new = new_lot(db_cursor, shipping, case_code(today), 500)
    _allocate(db_cursor, order['id'], order['line']['id'], order['food'], 40, lot_id=old['id'])
    add(client, order, 4)
    draft = prep(client, order, shipping, key, lb=50, lots=[new])
    assert offered(draft) == [(new['id'], 50.0)] and said(draft) is None
    done = record(client, draft, key)
    assert done.status_code == 200, done.text
    assert posted_by_line(db_cursor, done.json()) == {order['line']['id']: [(new['id'], 50.0)]}
    db_cursor.execute("SELECT lot_id, quantity_lb FROM sales_order_allocations WHERE sales_order_line_id=%s AND status='active'", (order['line']['id'],))
    assert [(r['lot_id'], float(r['quantity_lb'])) for r in db_cursor.fetchall()] == [(old['id'], 40.0)]   # 50 lb still to ship


def test_record_undoes_a_shipment_that_was_not_posted_as_suggested(client, db_cursor, papers, order, shipping, key, today, monkeypatch):
    """The second guard. `posted_as_suggested` reads the posting; when it differs Record keeps nothing and the
    draft is stale, in the words Ship already has."""
    old = opening(db_cursor, shipping)
    new = new_lot(db_cursor, shipping, case_code(today), 60)
    add(client, order, 4)
    draft = prep(client, order, shipping, key, lots=[new, old])
    assert offered(draft) == [(new['id'], 60.0), (old['id'], 40.0)]
    payload = ticket_row(db_cursor, draft)['payload']
    with monkeypatch.context() as patch:
        patch.setattr(pallet_lots, 'posted_as_suggested', lambda *a, **k: False)
        refused = record(client, draft, key)
    assert refused.status_code == 409 and refused.json()['detail']['error_code'] == 'TICKET_STALE', refused.text
    blocker = refused.json()['detail']['blockers'][0]
    assert blocker['code'] == 'SHIP_PLAN_CHANGED' and blocker['message'] == 'The shipping plan changed; confirm the actual lots.'
    db_cursor.execute('SELECT count(*) AS n FROM shipments WHERE sales_order_id=%s', (order['id'],))
    assert db_cursor.fetchone()['n'] == 0 and main.lot_on_hand(db_cursor, new['id']) == 60
    # The real check, on a real posting.
    again = prep(client, order, shipping, key, lots=[new, old])
    done = record(client, again, key)
    assert done.status_code == 200, done.text
    sid = done.json()['shipment_id']
    assert pallet_lots.posted_as_suggested(main, db_cursor, payload, sid) is True
    assert pallet_lots.posted_as_suggested(main, db_cursor, {'lines': payload['lines']}, sid) is True      # nothing was suggested
    for wrong in ([{'lot_id': new['id'], 'quantity_lb': 50}, {'lot_id': old['id'], 'quantity_lb': 50}],    # other pounds
                  [{'lot_id': new['id'], 'quantity_lb': 100}],                                              # a lot less
                  [{'lot_id': old['id'], 'quantity_lb': 100}]):                                             # another lot
        lines = [dict(line, lot_allocations=wrong) if line['line_id'] == order['line']['id'] else line for line in payload['lines']]
        assert pallet_lots.posted_as_suggested(main, db_cursor, dict(payload, lines=lines), sid) is False


def test_record_and_the_posting_code_do_not_know_the_suggestion():
    """The suggestion is made at prepare only. Record (`validate(lock=True)`) and the posting code never ask it."""
    source = (ROOT / 'ship_tickets.py').read_text()
    assert source.count('pallet_lots.for_ticket(') == 1
    assert 'pallet_lots.for_ticket(api,cur,order[\'id\'],lines) if order and not lock else ({},None)' in source
    assert 'pallet_lots' not in (ROOT / 'main.py').read_text()
    assert source.count('pallet_lots.posted_as_suggested(') == 1               # Record only compares what it posted


# ───────────────────────── the packing slip ─────────────────────────

def test_the_slip_forecasts_the_lots_ship_suggests(client, db_cursor, papers, order, shipping, key, today):
    old = opening(db_cursor, shipping)
    new = new_lot(db_cursor, shipping, case_code(today), 60)
    add(client, order, 4)
    draft = prep(client, order, shipping, key, lots=[new, old])
    code = {new['id']: new['code'], old['id']: old['code']}
    assert forecast(db_cursor, order, shipping) == [(code[lot], lb) for lot, lb in offered(draft)] == [(new['code'], 60.0), (old['code'], 40.0)]
    # And on the paper itself.
    paper = slip(client, order, headers=named('Arturo'))
    assert printed(paper)
    from tests.test_bill_of_lading import pages
    text = ' '.join(pages(paper))
    assert text.index(new['code']) < text.index(old['code'])


def test_a_slip_already_printed_does_not_read_changed_because_the_forecast_differs(client, db_cursor, enforce, order, shipping, key, today, monkeypatch):
    old = opening(db_cursor, shipping)
    new = new_lot(db_cursor, shipping, case_code(today), 500)
    add(client, order, 4)
    # Printed by the code of before: the forecast was the oldest lot.
    with monkeypatch.context() as patch:
        old_suggestion(patch)
        assert forecast(db_cursor, order, shipping) == [(old['code'], 100.0)]
        assert printed(slip(client, order, headers=named('Arturo')))
        mark = prints(db_cursor, order, SLIP)[-1]['order_fingerprint']
        order_part, _colon, whole = mark.partition(':')
        assert bill_of_lading.slip_now(db_cursor, order['id'], forecast=True) == (order_part, whole)
    # The code of now forecasts the lot of the label date: the whole paper would differ, the order part does not.
    assert forecast(db_cursor, order, shipping) == [(new['code'], 100.0)]
    now = bill_of_lading.slip_now(db_cursor, order['id'], forecast=True)
    assert now[0] == order_part and now[1] != whole
    assert states(look(client, order))[SLIP] == 'current'
    # With the shipment check on, Ship is not held up for a reprint either.
    draft = prep(client, order, shipping, key, lots=[new])
    assert 'PAPERS_CHANGED' not in [b['code'] for b in draft['blockers']]
    assert offered(draft) == [(new['id'], 100.0)]


@pytest.mark.parametrize('before_po', [True, False])
def test_a_slip_record_from_before_card_b69_does_not_read_changed_because_the_forecast_differs(client, db_cursor, enforce, order, shipping, key, today, monkeypatch, before_po):
    """Review finding 4. A print record from before card B69 holds only the mark of the whole paper, forecast and
    all, and that forecast was the oldest lot. It is compared with the forecast of that time too, with and
    without the purchase order number (pull request 491)."""
    old = opening(db_cursor, shipping)
    new = new_lot(db_cursor, shipping, case_code(today), 500)
    add(client, order, 4)
    with monkeypatch.context() as patch:
        old_suggestion(patch)
        assert forecast(db_cursor, order, shipping) == [(old['code'], 100.0)]
        if before_po:
            printed_before(db_cursor, order, whole_only=True)                 # the header of that time
        else:
            whole = bill_of_lading.slip_now(db_cursor, order['id'], forecast=True)[1]
            version = packing_list.build(db_cursor, order['id'])['pallet_version']
            db_cursor.execute("SELECT actor_id FROM person_choices WHERE display_name='Arturo'")
            db_cursor.execute("""INSERT INTO order_paper_prints(sales_order_id, document, version, pallet_version, order_fingerprint, copies, printed_by_actor_id, client_request_id)
                                 VALUES(%s, 'packing_slip', 1, %s, %s, 1, %s, 'whole-only-490')""",
                              (order['id'], version, whole, db_cursor.fetchone()['actor_id']))
    assert ':' not in prints(db_cursor, order, SLIP)[-1]['order_fingerprint']
    assert forecast(db_cursor, order, shipping) == [(new['code'], 100.0)]      # the forecast of now differs
    assert states(look(client, order))[SLIP] == 'current'
    assert bill_of_lading.ship_blocker(db_cursor, order['id']) is None
    draft = prep(client, order, shipping, key, lots=[new])
    assert 'PAPERS_CHANGED' not in [b['code'] for b in draft['blockers']]
    # What the paper showed still counts: the order's note changes, and the slip reads changed.
    order_note(db_cursor, order, 'Deliver to the back door')
    assert states(look(client, order))[SLIP] == 'changed'
    assert bill_of_lading.ship_blocker(db_cursor, order['id']) is not None


# ───────────────────────── the Yoshon rule ─────────────────────────

def test_a_lot_of_the_label_date_made_with_regular_oats_is_never_suggested_to_a_customer_who_needs_yoshon(client, db_cursor, marked, actors, today, monkeypatch):
    """The Yoshon rule itself is the real one (`kosher_tiers.sale_lots`, the marks of 126, a batch made on a
    ticket with regular oats); only the pallet label dates are given here, the pallet screen is not part of it."""
    from tests.test_health_v3 import _add_line, _seed_order
    from tests.test_kosher_oats_guard import confirmed_commit, make_body, prepare
    from tests.test_stock_check import day
    w, customers = marked
    pid, key = w['regular']['id'], actors['floor']['key']
    regular = confirmed_commit(client, prepare(client, '/make/prepare', make_body(w['regular']), key), key).json()['lot_id']
    assert pallet_lots.made_days(db_cursor, [regular]) == {regular: {today}}        # made today, with regular oats
    monkeypatch.setattr(pallet_lots, 'label_dates', lambda cur, order_id: {pid: {today: 30.0}})

    def suggested(customer, lb=30):
        order, _ = _seed_order(db_cursor, customers[customer], w['token'], ship_date=day(1))
        line = _add_line(db_cursor, order, pid, lb)
        row = {'line_id': line, 'product_id': pid, 'quantity_lb': float(lb), 'product': {'id': pid, 'name': w['regular']['name'], 'is_service': False}}
        lots, said = pallet_lots.for_ticket(main, db_cursor, order, [row])
        return [(lot['lot_id'], float(lot['quantity_lb'])) for lot in lots.get(line, [])], said

    # The only lot of the label date is the regular one: a marked customer is suggested the oldest lots, as before.
    lots, said = suggested('Sunshine Granola')
    assert lots == [] and said['code'] == CODE
    # A customer without the mark is suggested it.
    lots, said = suggested('Sunshine Bakery', lb=5)
    assert lots == [(regular, 5.0)] and said is None
    # A lot of the label date that the marked customer may get: that one, never the regular one.
    db_cursor.execute("INSERT INTO lots(product_id, lot_code, received_at) VALUES(%s, %s, now() + interval '1 minute') RETURNING id", (pid, case_code(today)))
    good = db_cursor.fetchone()['id']
    db_cursor.execute("INSERT INTO transactions(type) VALUES('receive') RETURNING id")
    db_cursor.execute('INSERT INTO transaction_lines(transaction_id,product_id,lot_id,quantity_lb) VALUES(%s,%s,%s,500)', (db_cursor.fetchone()['id'], pid, good))
    lots, said = suggested('Sunshine Granola')
    assert lots == [(good, 30.0)] and said is None


# ───────────────────────── the slip and the draft are the same (review round 2) ─────────────────────────

def slip_forecast(cur, order, shipping):
    """[(lot code, pounds)] the slip forecasts for Granola, in its order; a missing-stock row as ('INSUFFICIENT', lb)."""
    cur.execute('SELECT name FROM products WHERE id=%s', (shipping['products']['food'],))
    name = cur.fetchone()['name']
    _lines, lots, shipped = packing_list.slip_lots(main, cur, order['id'])
    assert shipped is False
    return [(a['lot_code'], float(a['qty_display'].split(' lb')[0])) for a in lots if a['product_name'] == name]


def on_the_pallets(client, order):
    """[{'line_id', 'quantity_lb'}] of "Fill all remaining quantities" on the Ship form: what is on the pallets."""
    page = client.get(f"/sales/orders/{order['id']}", headers=named('Arturo'))
    assert page.status_code == 200, page.text
    assert page.json()['ship_from_pallets'] is True
    return [{'line_id': l['line_id'], 'quantity_lb': l['on_pallets_lb']} for l in page.json()['lines'] if l.get('on_pallets_lb')]


def draft_of(client, order, shipping, key, ticket, lots):
    """The answer to preparing `ticket`, with exactly the lots the draft shows confirmed by their full codes."""
    first = prep_lines(client, order, shipping, key, ticket, [])
    if first.status_code != 200:
        return first
    used = {lot['lot_id'] for line in first.json()['draft']['lines'] for lot in line['lots']}
    return prep_lines(client, order, shipping, key, ticket, [lot for lot in lots if lot['id'] in used])


GRID = [(lines, cases, dates, match, extra)
        for lines in (1, 2)
        for cases in (2, 4, 6)                                 # the pallets carry part of the first line, all of it, more
        for dates in (1, 2)
        for match in ('enough', 'too_little', 'none')
        for extra in ('plain', 'hand_choice', 'undated_pallet', 'reserved_elsewhere')]


@pytest.mark.parametrize('lines, cases, dates, match, extra', GRID)
def test_the_slip_forecasts_exactly_what_the_draft_for_the_pallets_shows_and_record_posts_it(client, db_cursor, papers, shipping, key, today, monkeypatch,
                                                                                               lines, cases, dates, match, extra):
    yesterday = today - timedelta(days=1)
    old = opening(db_cursor, shipping)
    stock_lots = [old]
    new = None
    if match != 'none':
        new = new_lot(db_cursor, shipping, case_code(today), 500 if match == 'enough' else 30)
        stock_lots.append(new)
    if dates == 2:
        stock_lots.append(new_lot(db_cursor, shipping, case_code(yesterday), 40, days_old=1))
    codes = {lot['id']: lot['code'] for lot in stock_lots}
    order = make_order(client, db_cursor, shipping, key)                      # 100 lb of Granola
    if lines == 2:
        second_line(db_cursor, order, 100)
    if extra == 'reserved_elsewhere':
        other = make_order(client, db_cursor, shipping, key)
        _allocate(db_cursor, other['id'], other['line']['id'], other['food'], 20, lot_id=(new or old)['id'])
    if dates == 1:
        assert add(client, order, cases).status_code == 201
    else:
        assert add(client, order, cases // 2).status_code == 201
        assert add(client, order, cases // 2, pallet_number=2, label_date=yesterday.isoformat()).status_code == 201
    if extra == 'undated_pallet':
        assert add(client, order, 1, pallet_number=3, label_date=None, no_label_date=True).status_code == 201
    ticket = on_the_pallets(client, order)
    assert sum(l['quantity_lb'] for l in ticket) == min(25 * (cases + (extra == 'undated_pallet')), 100 * lines)
    slip = slip_forecast(db_cursor, order, shipping)
    answer = draft_of(client, order, shipping, key, ticket, stock_lots)
    assert answer.status_code == 200, answer.text                             # stock is there in every case of the grid
    draft = answer.json()
    shown = [(codes[lot['lot_id']], float(lot['quantity_lb'])) for line in draft['draft']['lines'] if not line['is_service'] for lot in line['lots']]
    if extra == 'undated_pallet':
        # Allowed to differ: the rule is off, and both are to the letter what they were before (the slip's own
        # forecast reads the oldest lots for the whole of each line and knows no reservation).
        with monkeypatch.context() as patch:
            old_suggestion(patch)
            assert slip_forecast(db_cursor, order, shipping) == slip
            assert by_line(draft_of(client, order, shipping, key, ticket, stock_lots).json()) == by_line(draft)
        assert kept(db_cursor, draft)[1] is None
    else:
        assert slip == shown, (slip, shown)
    if extra == 'hand_choice':
        # Allowed to differ: the slip was printed before the person chose; it shows what FL suggested (above).
        first = ticket[0]
        ticket = [dict(first, lot_allocations=[{'lot_id': old['id'], 'quantity_lb': first['quantity_lb']}]), *ticket[1:]]
        draft = draft_of(client, order, shipping, key, ticket, stock_lots).json()
        assert by_line(draft)[first['line_id']] == [(old['id'], float(first['quantity_lb']))]
        assert slip_forecast(db_cursor, order, shipping) == slip
    confirm_if_short(client, order)
    done = record(client, draft, key)
    assert done.status_code == 200, done.text
    assert posted_by_line(db_cursor, done.json()) == by_line(draft)


def test_the_two_cases_of_review_round_2(client, db_cursor, papers, shipping, key, today):
    old = stock(db_cursor, shipping, opening(db_cursor, shipping), 200)
    new = new_lot(db_cursor, shipping, case_code(today), 200)
    # 1. Two 100 lb lines of the product, one 100 lb dated pallet, a ticket that ships the first line only: the
    #    product is twice on the ORDER, so the draft and the slip both show the oldest lot, and the draft says so.
    two = make_order(client, db_cursor, shipping, key)
    second_line(db_cursor, two, 100)
    add(client, two, 4)
    draft = prep_lines(client, two, shipping, key, [{'line_id': two['line']['id'], 'quantity_lb': 100}], [old]).json()
    assert by_line(draft) == {two['line']['id']: [(old['id'], 100.0)]} and said(draft) is not None and kept(db_cursor, draft)[1] is None
    assert slip_forecast(db_cursor, two, shipping) == [(old['code'], 100.0)]          # and nothing for the line that stays
    # 2. One 200 lb line, 100 lb on the dated pallets: the slip lists the label-date lot for the 100 lb that ship,
    #    and no lot for the 100 lb that stay.
    one = make_order(client, db_cursor, shipping, key, cases=8)
    add(client, one, 4)
    draft = prep_lines(client, one, shipping, key, [{'line_id': one['line']['id'], 'quantity_lb': 100}], [new]).json()
    assert by_line(draft) == {one['line']['id']: [(new['id'], 100.0)]} and said(draft) is None
    assert slip_forecast(db_cursor, one, shipping) == [(new['code'], 100.0)]
    # The paper itself prints, with the pallets and that one lot.
    from tests.test_bill_of_lading import pages
    paper = slip(client, one, headers=named('Arturo'))
    assert printed(paper)
    text = ' '.join(pages(paper))
    assert new['code'] in text and old['code'] not in text
    paper = slip(client, two, headers=named('Arturo'))
    assert printed(paper) and old['code'] in ' '.join(pages(paper))


# ───────────────────────── every reason, its own true words ─────────────────────────

DAY = date(2026, 10, 16)
WORDS = [
    # no lot of the label date, or the label-date lots covered only part of the pounds
    ('label_date', 'Granola: FL has no lot, or not enough, made on October 16 (the date on the pallet labels). '
                   'For those pounds FL suggests the oldest lots, as before. ' + CHECK_EN,
                   'Granola: FL no tiene un lote, o no tiene suficiente, hecho el 16 de octubre (la fecha de las etiquetas de las tarimas). '
                   'Para esas libras FL sugiere los lotes más antiguos, como antes. ' + CHECK_ES),
    # the product is on more than one line of the order
    ('two_lines', 'Granola is on more than one line of this order, so FL suggests the oldest lots for it, as before. ' + CHECK_EN,
                  'Granola está en más de una línea de este pedido, así que FL sugiere los lotes más antiguos, como antes. ' + CHECK_ES),
    # the lots found do not cover the line, or the plan did not pass the check of chosen lots
    ('other', 'FL suggests the oldest lots for Granola, as before. ' + CHECK_EN,
              'FL sugiere los lotes más antiguos para Granola, como antes. ' + CHECK_ES),
]


@pytest.mark.parametrize('reason, en, es', WORDS)
def test_each_reason_for_the_oldest_lots_has_its_own_true_words(reason, en, es):
    said = pallet_lots.note([{'product_id': 7, 'product': 'Granola', 'reason': reason, 'label_dates': [DAY]}])
    assert (said['message'], said['message_es']) == (en, es)
    assert said['code'] == CODE and said['requires_ack'] is False and said['products'][0]['reason'] == reason


def test_several_products_each_keep_their_own_words():
    said = pallet_lots.note([{'product_id': 1, 'product': 'Granola', 'reason': 'label_date', 'label_dates': [DAY]},
                             {'product_id': 2, 'product': 'Coconut', 'reason': 'two_lines', 'label_dates': [DAY]},
                             {'product_id': 3, 'product': 'Oats', 'reason': 'other', 'label_dates': []}])
    assert said['message'] == ('Granola: FL has no lot, or not enough, made on October 16 (the date on the pallet labels). '
                               'For those pounds FL suggests the oldest lots, as before. '
                               'Coconut is on more than one line of this order, so FL suggests the oldest lots for it, as before. '
                               'FL suggests the oldest lots for Oats, as before. ' + CHECK_EN)


def test_the_reason_the_plan_gives_in_each_case(client, db_cursor, papers, order, shipping, key, today, monkeypatch):
    """Which reason `plans` gives, and that the draft's note carries it: no lot of the date; the label-date lot
    gives only part; the plan does not pass the check of chosen lots; an inner fault (nothing is said)."""
    old = opening(db_cursor, shipping)
    add(client, order, 4)
    line = order['line']['id']
    reason = lambda: pallet_lots.plans(main, db_cursor, order['id'])['lines'][line]
    assert (reason()['suggested'], reason()['reason']) == (False, 'label_date')            # no lot made today
    new = new_lot(db_cursor, shipping, case_code(today), 30)
    assert (reason()['suggested'], reason()['reason']) == (True, 'label_date')             # 30 lb of it, 70 lb oldest
    draft = prep(client, order, shipping, key, lots=[new, old])
    assert said(draft)['products'][0]['reason'] == 'label_date' and said(draft)['message'].endswith(REST_EN)
    # The plan does not pass the check a person's chosen lots pass: nothing suggested, and only that is said.
    real = main._sales_order_ship_plan

    def refuses_chosen(*a, **k):
        if k.get('lot_allocations') is not None and not k.get('lock'):
            raise main.HTTPException(409, {'error_code': 'INSUFFICIENT_STOCK', 'message': 'test'})
        return real(*a, **k)
    with monkeypatch.context() as patch:
        patch.setattr(main, '_sales_order_ship_plan', refuses_chosen)
        assert (reason()['suggested'], reason()['reason']) == (False, 'other')
        draft = prep(client, order, shipping, key, lots=[old])
        db_cursor.execute('SELECT name FROM products WHERE id=%s', (order['food'],))
        granola = db_cursor.fetchone()['name']
        assert offered(draft) == [(old['id'], 100.0)] and kept(db_cursor, draft) == (None, None)
        assert said(draft)['message'] == f'FL suggests the oldest lots for {granola}, as before. {CHECK_EN}'
        assert said(draft)['message_es'] == f'FL sugiere los lotes más antiguos para {granola}, como antes. {CHECK_ES}'
    # An inner fault: the old suggestion and no note at all.
    with monkeypatch.context() as patch:
        patch.setattr(pallet_lots, 'made_days', lambda *a, **k: 1 / 0)
        draft = prep(client, order, shipping, key, lots=[old])
        assert offered(draft) == [(old['id'], 100.0)] and said(draft) is None
