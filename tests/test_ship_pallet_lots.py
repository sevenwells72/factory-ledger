"""Ship suggests the lots that are on the pallets (issue 490, item 1; owner, 2026-12-20; `pallet_lots.py`).

The rehearsal: pallets labelled December 19, and Ship offered 160 lb of an old opening lot plus 40 lb of the new
one. Now, when every pallet of the order on the floor carries a label date, the draft offers the lots made on
that date first, in the amount the pallets with that date carry, and the rest oldest first as before. When no
lot, or not enough, was made on a label date the draft says so. One pallet without a date, no pallet, or no
pallet entry at all: exactly the old suggestion. The person's own choice still wins, Record posts what the
draft showed, and the packing slip forecasts the same lots without ever reading "changed" for it."""
from datetime import timedelta
from pathlib import Path

import pytest

import bill_of_lading
import main
import packing_list
import pallet_lots
from tests.test_actor_attribution import client, actors  # noqa: F401  (fixtures)
from tests.test_bill_of_lading import slip
from tests.test_pallet_entry import add, key, look, make_order, named, on  # noqa: F401
from tests.test_reprint_papers import SLIP, enforce, papers, printed, prints, record, states  # noqa: F401
from tests.test_ship_tickets import ship_body, shipping, storage  # noqa: F401
from tests.test_trusted_browsers import migrated, people  # noqa: F401
from tests.test_write_tickets import headers, ticket_row

pytestmark = pytest.mark.db
ROOT = Path(__file__).resolve().parents[1]
CODE = 'SHIP_LOTS_OLDEST_FIRST'
REST_EN = ('For those pounds FL suggests the oldest lots, as before. Check the lot on the cases; if it is another one, '
           'choose the actual lots on the Ship form.')
REST_ES = ('Para esas libras FL sugiere los lotes más antiguos, como antes. Revise el lote en las cajas; si es otro, '
           'elija los lotes reales en el formulario de Enviar.')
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

def test_the_day_a_lot_code_names(today):
    day = today.replace(month=12, day=19)
    assert pallet_lots.code_day(case_code(day), today) == day                 # DEC 19 2026, on a bulk case
    assert pallet_lots.code_day(day.strftime('B%y-%m%d-001'), today) == day     # the batch code FL makes up
    assert pallet_lots.code_day(day.isoformat(), today) == day                # the daily Pack's pouch lot
    assert pallet_lots.code_day('DEC 19', day + timedelta(days=3)) == day     # no year: the year nearest the lot
    # A receiving or found code carries the day the stock came in, never a production day; a plain code none.
    assert pallet_lots.code_day(day.strftime('%y-%m-%d-ABCD-001'), today) is None
    assert pallet_lots.code_day(day.strftime('%y-%m-%d-FOUND-001'), today) is None
    assert pallet_lots.code_day('LOT 7', today) is None and pallet_lots.code_day('2026-13-45', today) is None


def test_made_on_the_code_first_then_the_posted_make_or_pack(db_cursor, shipping, today):
    yesterday = today - timedelta(days=1)
    by_code = new_lot(db_cursor, shipping, case_code(yesterday), 10, made=today)          # packed today, the case says yesterday
    by_pack = new_lot(db_cursor, shipping, 'LOT 7', 10, made=today)
    by_make = new_lot(db_cursor, shipping, 'LOT 8', 10, made=yesterday, kind='make')
    received = new_lot(db_cursor, shipping, today.strftime('%y-%m-%d-ABCD-001'), 10, made=today, kind='receive')
    days = pallet_lots.made_days(db_cursor, [by_code['id'], by_pack['id'], by_make['id'], received['id'], shipping['lot_id']])
    assert days == {by_code['id']: {yesterday}, by_pack['id']: {today}, by_make['id']: {yesterday}, received['id']: set(),
                    shipping['lot_id']: set()}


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
    assert note['products'] == [{'product_id': order['food'], 'product': granola, 'label_dates': [today.isoformat()]}]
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
                           'products': [{'product_id': order['food'], 'product': granola, 'label_dates': [today.isoformat()]}]}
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


def test_record_and_the_posting_code_do_not_know_the_suggestion():
    """The suggestion is made at prepare only. Record (`validate(lock=True)`) and the posting code never ask it."""
    source = (ROOT / 'ship_tickets.py').read_text()
    assert source.count('pallet_lots.for_ticket(') == 1
    assert 'pallet_lots.for_ticket(api,cur,order[\'id\'],lines) if order and not lock else ({},None)' in source
    assert 'pallet_lots' not in (ROOT / 'main.py').read_text()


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
