"""Issue 497 (owner, 2026-12-20): Record keeps a shipment only when it was posted as the confirmed draft showed.

"At Record, compare what would be posted per line and lot with the confirmed draft, and refuse with the existing
words "The shipping plan changed; confirm the actual lots." when they differ, so the person makes a new draft."

The fault: an order with two lines of one product, a lot chosen by hand on one line, the other line left to
FL, and stock so tight that the two lines compete. The draft showed 40 lb for the second line; Record posted
20 lb, answered that it worked, and the order read partially shipped.

What is compared: the lots and pounds of every stock line in the draft saved with the ticket at prepare
(`write_tickets.draft -> lines -> lots`, the lines the Ship draft lists) against the stock lines the shipment
posted (`pallet_lots.posted_lots`), within `main.BALANCE_EPSILON`.
"""
import copy
import json
from uuid import uuid4

import pytest

import main
import pallet_lots
from tests.test_actor_attribution import client, actors  # noqa: F401  (fixtures)
from tests.test_pallet_entry import add, confirm, key, make_order, on  # noqa: F401
from tests.test_reprint_papers import papers, record  # noqa: F401
from tests.test_sales_order_readiness import _allocate
from tests.test_ship_pallet_lots import (by_line, case_code, new_lot, opening, posted_by_line, prep_lines, second_line, stock,  # noqa: F401
                                         today, void)
from tests.test_ship_tickets import ship_body, shipping, storage  # noqa: F401
from tests.test_trusted_browsers import migrated, people  # noqa: F401
from tests.test_write_tickets import commit, headers, ticket_row

pytestmark = pytest.mark.db
WORDS = 'The shipping plan changed; confirm the actual lots.'


def drafted(client, order, shipping, key, rows, lots):
    """The answer to preparing a Ship draft of these lines with every lot the draft uses confirmed by its full
    code: a first look without confirmations says which of `lots` the draft uses."""
    look = prep_lines(client, order, shipping, key, rows, [])
    if look.status_code != 200:
        return look
    used = {lot['lot_id'] for line in look.json()['draft']['lines'] for lot in line['lots']}
    return prep_lines(client, order, shipping, key, rows, [lot for lot in lots if lot['id'] in used])


def refused_as_changed(answer):
    """Record's refusal: the draft is stale, in the words Ship already has."""
    detail = answer.json()['detail']
    assert answer.status_code == 409 and detail['error_code'] == 'TICKET_STALE', answer.text
    assert [(b['code'], b['message']) for b in detail['blockers']] == [('SHIP_PLAN_CHANGED', WORDS)], answer.text
    return True


def book(cur, order_ids, lot_ids):
    """Everything a shipment changes, as it is now: shipments, ship entries, stock per lot, the order and its
    lines, reservations, notices."""
    seen = {}
    cur.execute('SELECT count(*) AS n FROM shipments WHERE sales_order_id = ANY(%s)', (order_ids,))
    seen['shipments'] = cur.fetchone()['n']
    cur.execute("SELECT count(*) AS n FROM transactions WHERE type='ship'")
    seen['ship_entries'] = cur.fetchone()['n']
    seen['stock'] = {lot: float(main.lot_on_hand(cur, lot)) for lot in lot_ids}
    cur.execute('SELECT id, status FROM sales_orders WHERE id = ANY(%s) ORDER BY id', (order_ids,))
    seen['orders'] = [tuple(r.values()) for r in cur.fetchall()]
    cur.execute('SELECT id, quantity_shipped_lb, line_status FROM sales_order_lines WHERE sales_order_id = ANY(%s) ORDER BY id', (order_ids,))
    seen['lines'] = [(r['id'], float(r['quantity_shipped_lb']), r['line_status']) for r in cur.fetchall()]
    cur.execute('SELECT id, lot_id, quantity_lb, status FROM sales_order_allocations WHERE sales_order_id = ANY(%s) ORDER BY id', (order_ids,))
    seen['reservations'] = [(r['id'], r['lot_id'], float(r['quantity_lb']), r['status']) for r in cur.fetchall()]
    cur.execute("SELECT to_regclass('public.order_notices') AS t")
    if cur.fetchone()['t']:
        cur.execute('SELECT count(*) AS n FROM order_notices')
        seen['notices'] = cur.fetchone()['n']
    return seen


def world(client, cur, shipping, key, *, lines, tight, other, held):
    """Lot OLD and lot NEW of Granola and an order with one or two lines of it.
    `tight`: OLD 60 lb and NEW 100 lb (line A ships 60, line B 40: every pound is needed); else 500 lb each.
    `other`: another order has 40 lb of NEW reserved.
    `held`: the order's own reservations of the issue: line A 40 lb of OLD, line B 20 lb of the product."""
    old = stock(cur, shipping, opening(cur, shipping), 60 if tight else 500)
    new = new_lot(cur, shipping, 'NEW-' + uuid4().hex[:6].upper(), 100 if tight else 500)
    orders = []
    if other:
        elsewhere = make_order(client, cur, shipping, key)
        _allocate(cur, elsewhere['id'], elsewhere['line']['id'], elsewhere['food'], 40, lot_id=new['id'])
        orders.append(elsewhere['id'])
    order = make_order(client, cur, shipping, key)                        # line A: 100 lb of Granola, and a pallet charge
    a, b = order['line']['id'], (second_line(cur, order, 50) if lines == 2 else None)
    if held:
        _allocate(cur, order['id'], a, order['food'], 40, lot_id=old['id'])
        if b:
            _allocate(cur, order['id'], b, order['food'], 20)
    return {'old': old, 'new': new, 'order': order, 'a': a, 'b': b, 'orders': orders + [order['id']], 'lots': [old['id'], new['id']]}


def request(w, chosen):
    """The lines of the Ship request: A ships 60 lb, B 40 lb; `chosen` names the lines whose lot the person chose
    by hand (the lot NEW for the whole line)."""
    rows = [{'line_id': w['a'], 'quantity_lb': 60}] + ([{'line_id': w['b'], 'quantity_lb': 40}] if w['b'] else [])
    for row, name in zip(rows, 'ab'):
        if name in chosen:
            row['lot_allocations'] = [{'lot_id': w['new']['id'], 'quantity_lb': row['quantity_lb']}]
    return rows


CELLS = [(lines, chosen, tight, other, held)
         for lines in (1, 2) for chosen in (('', 'a') if lines == 1 else ('', 'a', 'b', 'ab'))
         for tight in (False, True) for other in (False, True) for held in (False, True)]
# The cells whose draft Record could not post as shown. Before issue 497 each of them was recorded, differently
# from the draft, and answered success (proved below with the comparison switched off).
CHANGED = {
    (2, 'a', True, True, True),          # the issue's example
}
# Not touched by issue 497, the same with the comparison on and off:
# the draft itself is refused (two lines left to FL would both take the 60 lb of OLD: not enough stock), and
NO_DRAFT = {(2, '', True, False, False), (2, '', True, True, False)}
# Record refuses before it posts anything (both lines chose NEW, 100 lb, and another order holds 40 lb of it).
NO_STOCK_AT_RECORD = {(2, 'ab', True, True, False), (2, 'ab', True, True, True)}


def cell_id(cell):
    lines, chosen, tight, other, held = cell
    return f"{lines}line-chose_{chosen or 'none'}-{'tight' if tight else 'plenty'}-{'other_order' if other else 'no_other'}-{'held' if held else 'free'}"


@pytest.mark.parametrize('compare', [True, False], ids=['issue497', 'before'])
@pytest.mark.parametrize('cell', CELLS, ids=cell_id)
def test_record_posts_exactly_the_draft_or_keeps_nothing(client, db_cursor, shipping, key, monkeypatch, cell, compare):
    """The grid: one or two lines of one product x the lot chosen by hand on none, one or both x stock plentiful or
    tight x another order's reservation x the order's own reservations. Record either posts every line and lot as
    the draft showed, or refuses with SHIP_PLAN_CHANGED and keeps nothing. With the comparison switched off (the
    code of before) the very same cells that are refused now were recorded differently from the draft."""
    lines, chosen, tight, other, held = cell
    w = world(client, db_cursor, shipping, key, lines=lines, tight=tight, other=other, held=held)
    answer = drafted(client, w['order'], shipping, key, request(w, chosen), [w['new'], w['old']])
    before = book(db_cursor, w['orders'], w['lots'])
    assert (answer.status_code != 200) == (cell in NO_DRAFT), answer.text
    if cell in NO_DRAFT:                                                  # the draft itself is refused: nothing to record
        assert answer.status_code == 409 and answer.json()['detail']['error_code'] == 'INSUFFICIENT_STOCK', answer.text
        assert book(db_cursor, w['orders'], w['lots']) == before
        return
    draft, verdicts, real = answer.json(), [], pallet_lots.posted_as_suggested

    def watched(api, cur, payload, shipment_id, draft=None):
        """The real check, and beside it what this test reads itself: the posting against the prepare answer."""
        same = posted_by_line(cur, {'shipment_id': shipment_id}) == by_line(answer.json())
        verdict = real(api, cur, payload, shipment_id, draft=draft if compare else None)
        verdicts.append((same, verdict))
        return verdict
    monkeypatch.setattr(pallet_lots, 'posted_as_suggested', watched)
    done = record(client, draft, key)
    assert (not verdicts) == (cell in NO_STOCK_AT_RECORD)
    if cell in NO_STOCK_AT_RECORD:                                        # refused before anything is posted, as before
        detail = done.json()['detail']
        assert done.status_code == 409 and detail['error_code'] == 'TICKET_STALE', done.text
        assert [b['code'] for b in detail['blockers']] == ['INSUFFICIENT_STOCK']
        assert book(db_cursor, w['orders'], w['lots']) == before
        return
    assert len(verdicts) == 1
    same, verdict = verdicts[0]
    assert same == (cell not in CHANGED), (cell, by_line(draft))
    if not compare:                                                       # before: recorded whatever was posted
        assert verdict is True and done.status_code == 200, done.text
        assert (posted_by_line(db_cursor, done.json()) == by_line(draft)) == same
        return
    assert verdict == same                                                # refused exactly when the posting differs
    if same:
        assert done.status_code == 200, done.text
        assert posted_by_line(db_cursor, done.json()) == by_line(draft)
        assert ticket_row(db_cursor, draft)['status'] == 'committed'
    else:
        assert refused_as_changed(done)
        assert book(db_cursor, w['orders'], w['lots']) == before
        assert ticket_row(db_cursor, draft)['status'] == 'rejected'


def issue(client, cur, shipping, key):
    """The example of issue 497, with its pallets: OLD 60 lb; NEW 100 lb of which another order reserved 40.
    Line A ships 60 lb and holds 40 lb of OLD; line B ships 40 lb and holds 20 lb of the product."""
    w = world(client, cur, shipping, key, lines=2, tight=True, other=True, held=True)
    assert add(client, w["order"], 4).status_code == 201
    # 100 lb on the pallets, 150 lb on the order. Since issue 496 such a load ships only once "going out short" is
    # confirmed; unconfirmed, the draft already carries SHIP_SHORT_NOT_CONFIRMED (prepare still answers 200).
    assert confirm(client, w["order"]).status_code == 201
    return w


def test_the_example_of_the_issue_is_refused_and_a_new_draft_records(client, db_cursor, papers, shipping, key):
    w = issue(client, db_cursor, shipping, key)
    a, b, old, new = w['a'], w['b'], w['old'], w['new']
    answer = prep_lines(client, w['order'], shipping, key, request(w, 'a'), [new, old])
    assert answer.status_code == 200, answer.text
    draft = answer.json()
    assert by_line(draft) == {a: [(new['id'], 60.0)], b: [(old['id'], 20.0), (new['id'], 20.0)]}    # what the person confirms
    before = book(db_cursor, w['orders'], w['lots'])
    refused = record(client, draft, key)
    assert refused_as_changed(refused)
    assert book(db_cursor, w['orders'], w['lots']) == before               # nothing posted, reserved, shipped or told
    assert ticket_row(db_cursor, draft)['status'] == 'rejected'
    # The refused ticket stays refused: Record again answers that the draft is no longer good, and posts nothing.
    again = record(client, draft, key)
    assert again.status_code == 409 and book(db_cursor, w['orders'], w['lots']) == before, again.text
    # The same choice again gives the same draft and the same refusal: the stock is not there for it.
    same = prep_lines(client, w['order'], shipping, key, request(w, 'a'), [new, old]).json()
    assert by_line(same) == by_line(draft) and refused_as_changed(record(client, same, key))
    assert book(db_cursor, w['orders'], w['lots']) == before
    # A new draft with the lots left to FL shows what can be posted, and Record posts exactly that.
    fresh = prep_lines(client, w['order'], shipping, key, request(w, ''), [new, old]).json()
    assert by_line(fresh) == {a: [(old['id'], 40.0), (new['id'], 20.0)], b: [(old['id'], 20.0), (new['id'], 20.0)]}
    done = record(client, fresh, key)
    assert done.status_code == 200, done.text
    assert posted_by_line(db_cursor, done.json()) == by_line(fresh)
    # Record of the same ticket once more answers the same receipt and posts nothing more.
    after = book(db_cursor, w['orders'], w['lots'])
    replay = record(client, fresh, key)
    assert replay.status_code == 200 and replay.json()['replayed'] is True
    assert replay.json()['receipt_number'] == done.json()['receipt_number'] and book(db_cursor, w['orders'], w['lots']) == after


@pytest.mark.parametrize('saved', ['no_lines', 'a_line_without_lots', 'lines_of_another_shape'])
def test_a_ticket_whose_saved_draft_does_not_hold_the_lots_is_recorded_as_before(client, db_cursor, papers, shipping, key, saved):
    """A ticket is compared only when its saved draft holds the lots of every stock line. One that does not (a
    draft of another shape) is never refused for the missing part: it is recorded as before issue 497, here
    with the very posting the issue describes."""
    w = issue(client, db_cursor, shipping, key)
    draft = prep_lines(client, w['order'], shipping, key, request(w, 'a'), [w['new'], w['old']]).json()
    stored = copy.deepcopy(ticket_row(db_cursor, draft)['draft'])
    if saved == 'no_lines':
        del stored['lines']
    elif saved == 'a_line_without_lots':
        next(l for l in stored['lines'] if l['line_id'] == w['b']).pop('lots')
    else:
        stored['lines'] = {'shape': 'unknown'}
    db_cursor.execute('UPDATE write_tickets SET draft=%s WHERE id=%s', (json.dumps(stored), draft['ticket_id']))
    done = record(client, draft, key)
    assert done.status_code == 200, done.text
    assert posted_by_line(db_cursor, done.json()) == {w['a']: [(w['new']['id'], 60.0)], w['b']: [(w['old']['id'], 20.0)]}


def test_what_is_compared(client, db_cursor, shipping, key):
    """`drafted_lots` reads the saved draft; `posted_lots` reads the shipment; `posted_as_suggested` with the draft
    says whether they are the same line by line and lot by lot, within the balance tolerance."""
    w = world(client, db_cursor, shipping, key, lines=2, tight=False, other=False, held=False)
    a, b, old, new, food = w['a'], w['b'], w['old']['id'], w['new']['id'], w['order']['food']
    rows = request(w, 'a')
    rows[1]['lot_allocations'] = [{'lot_id': old, 'quantity_lb': 15}, {'lot_id': new, 'quantity_lb': 25}]
    draft = drafted(client, w['order'], shipping, key, rows, [w['new'], w['old']]).json()
    done = record(client, draft, key)
    assert done.status_code == 200, done.text
    sid, row = done.json()['shipment_id'], ticket_row(db_cursor, draft)
    shown = {(a, food): {new: 60.0}, (b, food): {old: 15.0, new: 25.0}}
    assert pallet_lots.drafted_lots(main, row['draft']) == shown == pallet_lots.posted_lots(db_cursor, sid)
    check = lambda saved: pallet_lots.posted_as_suggested(main, db_cursor, row['payload'], sid, draft=saved)
    assert check(row['draft']) is True

    def changed(edit):
        saved = copy.deepcopy(row['draft'])
        edit({l['line_id']: l for l in saved['lines'] if not l['is_service']}, saved)
        return saved
    wrong = {
        'other pounds': lambda by, d: by[b]['lots'].__setitem__(slice(None), [{'lot_id': old, 'quantity_lb': 20}, {'lot_id': new, 'quantity_lb': 20}]),
        'a lot less': lambda by, d: by[b]['lots'].__setitem__(slice(None), [{'lot_id': new, 'quantity_lb': 40}]),
        'another lot': lambda by, d: by[a]['lots'].__setitem__(slice(None), [{'lot_id': old, 'quantity_lb': 60}]),
        'a lot more': lambda by, d: by[a]['lots'].append({'lot_id': old, 'quantity_lb': 5}),
        'a line that posted nothing': lambda by, d: d['lines'].append(dict(by[a], line_id=a + 100000)),
        'a line the draft did not show': lambda by, d: d['lines'].remove(by[b]),
        'pounds beyond the tolerance': lambda by, d: by[a]['lots'][0].__setitem__('quantity_lb', 60 + 3 * main.BALANCE_EPSILON),
    }
    for name, edit in wrong.items():
        assert check(changed(edit)) is False, name
    same = {
        'pounds within the tolerance': lambda by, d: by[a]['lots'][0].__setitem__('quantity_lb', 60 + main.BALANCE_EPSILON / 2),
        'one lot listed in two parts': lambda by, d: by[a]['lots'].__setitem__(slice(None), [{'lot_id': new, 'quantity_lb': 45}, {'lot_id': new, 'quantity_lb': 15}]),
        'a lot with no pounds': lambda by, d: by[a]['lots'].append({'lot_id': old, 'quantity_lb': 0}),
    }
    for name, edit in same.items():
        assert check(changed(edit)) is True, name
    # A saved draft that does not hold the lots for every stock line is not compared at all.
    for name, edit in {'no lines': lambda by, d: d.pop('lines'), 'no lots on a line': lambda by, d: by[b].pop('lots'),
                       'a lot without pounds': lambda by, d: by[b]['lots'][0].pop('quantity_lb'),
                       'a line without its kind': lambda by, d: by[b].pop('is_service')}.items():
        saved = changed(edit)
        assert pallet_lots.drafted_lots(main, saved) is None and check(saved) is True, name
    assert check(None) is True and check({}) is True


def test_a_service_charge_a_partial_shipment_a_second_one_and_one_after_a_void_are_recorded(client, db_cursor, shipping, key):
    """No false refusal: the pallet charge has no lots and posts none; a line shipped in two parts is compared
    shipment by shipment; a voided earlier shipment does not count against the next one. Odd pounds (a
    catch-weight amount with more decimals than the book keeps) are within the tolerance."""
    w = world(client, db_cursor, shipping, key, lines=2, tight=False, other=False, held=True)
    a, b, order = w['a'], w['b'], w['order']
    charge = next(l['id'] for l in order['lines'] if l['product_id'] == order['pallet'])
    lots = [w['new'], w['old']]
    first = drafted(client, order, shipping, key, [{'line_id': a, 'quantity_lb': 33.333333}], lots).json()
    done = record(client, first, key)
    assert done.status_code == 200, done.text
    assert set(posted_by_line(db_cursor, done.json())) == {a}
    db_cursor.execute('SELECT DISTINCT transaction_id FROM shipment_lines WHERE shipment_id=%s', (done.json()['shipment_id'],))
    for txn in db_cursor.fetchall():
        void(db_cursor, txn['transaction_id'])
    second = drafted(client, order, shipping, key, [{'line_id': a, 'quantity_lb': 25}, {'line_id': b, 'quantity_lb': 12.5}], lots).json()
    done = record(client, second, key)
    assert done.status_code == 200, done.text
    assert posted_by_line(db_cursor, done.json()) == by_line(second)
    body = ship_body(shipping, ship_all=True, lot_confirmations=[])        # the rest of both lines and the pallet charge
    look = client.post(f"/sales/orders/{order['id']}/ship/prepare", headers=headers(key), json=body)
    assert look.status_code == 200, look.text
    used = {lot['lot_id'] for line in look.json()['draft']['lines'] for lot in line['lots']}
    body['lot_confirmations'] = [{'lot_id': lot['id'], 'method': 'full_code', 'value': lot['code']} for lot in lots if lot['id'] in used]
    last = client.post(f"/sales/orders/{order['id']}/ship/prepare", headers=headers(key), json=body)
    assert last.status_code == 200, last.text
    assert {l['line_id'] for l in last.json()['draft']['lines'] if l['is_service']} == {charge}
    done = record(client, last.json(), key)
    assert done.status_code == 200, done.text
    assert posted_by_line(db_cursor, done.json()) == by_line(last.json())


@pytest.mark.parametrize('action', ['ship_standalone', 'ship_bulk'])
def test_a_shipment_without_an_order_is_compared_by_product_and_lot(client, db_cursor, shipping, key, monkeypatch, action):
    """A shipment without an order has no order lines: the draft's lots and the posting are compared per product
    and lot. One with lots chosen, one left to FL over two lots: both are recorded as shown."""
    old = stock(db_cursor, shipping, opening(db_cursor, shipping), 60)
    new = new_lot(db_cursor, shipping, 'NEW-' + uuid4().hex[:6].upper(), 100)
    food = shipping['products']['food']
    body = ship_body(shipping, customer_id=shipping['customer'], order_reference='P-497')
    body['lot_confirmations'] = [{'lot_id': lot['id'], 'method': 'full_code', 'value': lot['code']} for lot in (old, new)]
    if action == 'ship_standalone':
        path, shown = '/ship/prepare', {(None, food): {old['id']: 60.0, new['id']: 30.0}}
        body.update(product_id=food, quantity_lb=90)                       # FL takes the oldest first, over two lots
    else:
        path, shown = '/ship/bulk/prepare', {(None, food): {old['id']: 35.0, new['id']: 45.0}}
        body['lines'] = [{'product_id': food, 'lot_id': new['id'], 'quantity_lb': 20}, {'product_id': food, 'lot_id': old['id'], 'quantity_lb': 35},
                         {'product_id': food, 'lot_id': new['id'], 'quantity_lb': 25}]
    answer = client.post(path, headers=headers(key), json=body)
    assert answer.status_code == 200, answer.text
    draft, verdicts, real = answer.json(), [], pallet_lots.posted_as_suggested
    assert pallet_lots.drafted_lots(main, ticket_row(db_cursor, draft)['draft']) == shown

    def watched(api, cur, payload, shipment_id, draft=None):
        verdicts.append((pallet_lots.posted_lots(cur, shipment_id), draft is not None, real(api, cur, payload, shipment_id, draft=draft)))
        return verdicts[-1][-1]
    monkeypatch.setattr(pallet_lots, 'posted_as_suggested', watched)
    done = commit(client, draft, key, acknowledged_warnings=[w['code'] for w in draft['warnings'] if w.get('requires_ack')])
    assert done.status_code == 200, done.text
    assert verdicts == [(shown, True, True)]
    assert pallet_lots.posted_lots(db_cursor, done.json()['shipment_id']) == shown


@pytest.mark.parametrize('compare', [True, False], ids=['issue497', 'before'])
def test_stock_that_moved_between_the_draft_and_record_no_longer_changes_the_pounds_quietly(client, db_cursor, shipping, key, monkeypatch, compare):
    """One line, the lots left to FL: the draft shows OLD 60 lb + NEW 40 lb. Before Record, 20 lb of OLD goes
    elsewhere. Record plans again and would post OLD 40 lb + NEW 60 lb: the same two lots, both confirmed, other
    pounds than the person confirmed. Before issue 497 that was recorded without a word; now it is refused and a
    new draft shows, and records, the pounds as they are."""
    w = world(client, db_cursor, shipping, key, lines=1, tight=True, other=False, held=False)
    old, new, a = w['old'], w['new'], w['a']
    rows = [{'line_id': a, 'quantity_lb': 100}]
    draft = drafted(client, w['order'], shipping, key, rows, [new, old]).json()
    assert by_line(draft) == {a: [(old['id'], 60.0), (new['id'], 40.0)]}
    stock(db_cursor, shipping, old, 40)
    before = book(db_cursor, w['orders'], w['lots'])
    real = pallet_lots.posted_as_suggested
    monkeypatch.setattr(pallet_lots, 'posted_as_suggested', lambda api, cur, payload, sid, draft=None: real(api, cur, payload, sid, draft=draft if compare else None))
    done = record(client, draft, key)
    moved = {a: [(old['id'], 40.0), (new['id'], 60.0)]}
    if not compare:
        assert done.status_code == 200 and posted_by_line(db_cursor, done.json()) == moved, done.text
        return
    assert refused_as_changed(done) and book(db_cursor, w['orders'], w['lots']) == before
    fresh = drafted(client, w['order'], shipping, key, rows, [new, old]).json()
    assert by_line(fresh) == moved
    done = record(client, fresh, key)
    assert done.status_code == 200 and posted_by_line(db_cursor, done.json()) == moved, done.text


# ───────────── the book keeps four decimals: each draft row is rounded as its posting is (review, round 1) ─────────────

def test_each_draft_row_is_rounded_as_the_book_rounds_it_before_rows_are_added():
    """`drafted_lots` uses `main.to_decimal` (four decimals, half up: what the numeric(14,4) column does) on every
    row, then adds. Unrounded pounds added first would not be what the book holds."""
    from decimal import Decimal
    row = lambda line, lot, lb: {'line_id': line, 'product_id': 7, 'is_service': False, 'lots': [{'lot_id': lot, 'quantity_lb': lb}]}
    bulk = {'lines': [row(None, 1, 33.333333)] * 4}                       # four bulk rows of one product and lot
    assert pallet_lots.drafted_lots(main, bulk) == {(None, 7): {1: Decimal('133.3332')}}
    assert pallet_lots.drafted_lots(main, {'lines': [row(None, 1, 10.00006)] * 10}) == {(None, 7): {1: Decimal('100.0010')}}
    # Two rows of one lot on one order line; a lot on two lines stays apart; half a ten-thousandth goes up.
    split = {'lines': [{'line_id': 5, 'product_id': 7, 'is_service': False,
                        'lots': [{'lot_id': 1, 'quantity_lb': 16.666666}, {'lot_id': 1, 'quantity_lb': 16.666667}, {'lot_id': 2, 'quantity_lb': 0.00005}]},
                       row(6, 1, 33.333333)]}
    assert pallet_lots.drafted_lots(main, split) == {(5, 7): {1: Decimal('33.3334'), 2: Decimal('0.0001')}, (6, 7): {1: Decimal('33.3333')}}
    assert main.to_decimal(33.333333) == Decimal('33.3333') and main.to_decimal(10.00005) == Decimal('10.0001')


def confirmations(*lots):
    return [{'lot_id': lot['id'], 'method': 'full_code', 'value': lot['code']} for lot in lots]


@pytest.mark.parametrize('rows', [[33.333333] * 4, [10.00006] * 10, [0.33333] * 7, [33.333333, 16.666667, 8.3333333]], ids=['4x33.333333', '10x10.00006', '7x0.33333', 'mixed'])
@pytest.mark.parametrize('lots', ['one_lot', 'two_lots'])
def test_bulk_rows_of_odd_pounds_are_recorded(client, db_cursor, shipping, key, rows, lots):
    """The reviewer's case: several bulk rows of one product and lot, pounds with more decimals than the book
    keeps. Each row is posted on its own and rounded on its own; the draft's rows are rounded the same way
    before they are added, so the correct shipment is recorded."""
    old = stock(db_cursor, shipping, opening(db_cursor, shipping), 500)
    new = new_lot(db_cursor, shipping, 'NEW-' + uuid4().hex[:6].upper(), 500)
    food = shipping['products']['food']
    pick = lambda n: old if lots == 'one_lot' or n % 2 == 0 else new
    body = ship_body(shipping, customer_id=shipping['customer'], order_reference='P-497-ODD',
                     lot_confirmations=confirmations(*([old] if lots == 'one_lot' else [old, new])),
                     lines=[{'product_id': food, 'lot_id': pick(n)['id'], 'quantity_lb': lb} for n, lb in enumerate(rows)])
    answer = client.post('/ship/bulk/prepare', headers=headers(key), json=body)
    assert answer.status_code == 200, answer.text
    draft = answer.json()
    done = commit(client, draft, key, acknowledged_warnings=[w['code'] for w in draft['warnings'] if w.get('requires_ack')])
    assert done.status_code == 200, done.text
    expected = {}
    for n, lb in enumerate(rows):
        expected[pick(n)['id']] = expected.get(pick(n)['id'], 0) + main.to_decimal(lb)
    assert pallet_lots.posted_lots(db_cursor, done.json()['shipment_id']) == {(None, food): expected}
    assert pallet_lots.drafted_lots(main, ticket_row(db_cursor, draft)['draft']) == {(None, food): expected}


def test_a_standalone_shipment_of_odd_pounds_over_two_lots_is_recorded(client, db_cursor, shipping, key):
    from decimal import Decimal
    old = stock(db_cursor, shipping, opening(db_cursor, shipping), 60.00005)
    new = new_lot(db_cursor, shipping, 'NEW-' + uuid4().hex[:6].upper(), 100)
    food = shipping['products']['food']
    body = ship_body(shipping, customer_id=shipping['customer'], order_reference='P-497-ODD', lot_confirmations=confirmations(old, new),
                     product_id=food, quantity_lb=90.555555)
    answer = client.post('/ship/prepare', headers=headers(key), json=body)
    assert answer.status_code == 200, answer.text
    done = commit(client, answer.json(), key, acknowledged_warnings=[w['code'] for w in answer.json()['warnings'] if w.get('requires_ack')])
    assert done.status_code == 200, done.text
    posted = pallet_lots.posted_lots(db_cursor, done.json()['shipment_id'])
    assert posted == pallet_lots.drafted_lots(main, ticket_row(db_cursor, answer.json())['draft'])
    assert sum(posted[(None, food)].values()) in (Decimal('90.5555'), Decimal('90.5556'), Decimal('90.5557'))


@pytest.mark.parametrize('case', ['two_lines_one_lot', 'one_line_two_chosen_lots', 'one_line_fl_over_two_lots', 'two_lines_chosen_and_fl'])
def test_order_lines_of_odd_pounds_are_recorded(client, db_cursor, shipping, key, case):
    """Order lines with pounds the book cannot hold to the last decimal (a case weight that does not divide
    evenly): one lot on two lines, two chosen lots on one line, FL's own split over two lots, and both together.
    Every one is recorded, and the draft read row by row is the posting to the last decimal the book keeps."""
    w = world(client, db_cursor, shipping, key, lines=2, tight=False, other=False, held=False)
    a, b, old, new = w['a'], w['b'], w['old'], w['new']
    if case == 'two_lines_one_lot':
        rows = [{'line_id': a, 'quantity_lb': 33.333333}, {'line_id': b, 'quantity_lb': 33.333333}]
    elif case == 'one_line_two_chosen_lots':
        rows = [{'line_id': a, 'quantity_lb': 66.666667, 'lot_allocations': [{'lot_id': old['id'], 'quantity_lb': 33.333333}, {'lot_id': new['id'], 'quantity_lb': 33.333334}]}]
    elif case == 'one_line_fl_over_two_lots':
        stock(db_cursor, shipping, old, 16.66665)
        rows = [{'line_id': a, 'quantity_lb': 83.333333}]
    else:
        stock(db_cursor, shipping, old, 41.66665)
        rows = [{'line_id': a, 'quantity_lb': 16.666667, 'lot_allocations': [{'lot_id': new['id'], 'quantity_lb': 16.666667}]},
                {'line_id': b, 'quantity_lb': 49.999999}]
    answer = drafted(client, w['order'], shipping, key, rows, [new, old])
    assert answer.status_code == 200, answer.text
    done = record(client, answer.json(), key)
    assert done.status_code == 200, done.text
    posted = pallet_lots.posted_lots(db_cursor, done.json()['shipment_id'])
    assert posted == pallet_lots.drafted_lots(main, ticket_row(db_cursor, answer.json())['draft'])
    assert {line for line, _ in posted} == {row['line_id'] for row in rows}
    if case in ('one_line_fl_over_two_lots', 'two_lines_chosen_and_fl'):
        assert any(len(lots) == 2 for lots in posted.values())               # FL's split really used both lots


# ───────────── a saved draft that cannot be read is not compared, and is no server error (review, round 1) ─────────────

UNREADABLE = {'pounds as words': ('quantity_lb', 'forty'), 'pounds as a number in a text': ('quantity_lb', '40'), 'pounds as a list': ('quantity_lb', [40]),
              'pounds true': ('quantity_lb', True), 'pounds not a number': ('quantity_lb', float('nan')), 'pounds without end': ('quantity_lb', float('inf')),
              'a lot that is a list': ('lot_id', [1]), 'a lot that is a dict': ('lot_id', {'id': 1})}


@pytest.mark.parametrize('name', sorted(UNREADABLE))
def test_a_saved_draft_that_cannot_be_read_as_lots_and_pounds_is_not_compared(client, db_cursor, shipping, key, caplog, name):
    """Reading the saved draft never fails Record: such a draft is treated like one that does not hold the lots
    (the shipment is recorded as before) and one warning line is written."""
    w = world(client, db_cursor, shipping, key, lines=1, tight=False, other=False, held=False)
    draft = drafted(client, w['order'], shipping, key, [{'line_id': w['a'], 'quantity_lb': 60}], [w['new'], w['old']]).json()
    done = record(client, draft, key)
    assert done.status_code == 200, done.text
    sid, row = done.json()['shipment_id'], ticket_row(db_cursor, draft)
    field, value = UNREADABLE[name]
    saved = copy.deepcopy(row['draft'])
    next(l for l in saved['lines'] if not l['is_service'])['lots'][0][field] = value
    caplog.clear()
    with caplog.at_level('WARNING', logger='pallet_lots'):
        assert pallet_lots.posted_as_suggested(main, db_cursor, row['payload'], sid, draft=saved) is True
    lines = [r.getMessage() for r in caplog.records if r.name == 'pallet_lots']
    assert len(lines) == 1 and lines[0].startswith(f'SHIP_DRAFT_NOT_COMPARED shipment {sid}:'), lines


def test_record_with_an_unreadable_saved_draft_records_as_before_and_a_database_fault_is_not_hidden(client, db_cursor, papers, shipping, key, caplog, monkeypatch):
    """End to end, on the issue's example: with pounds that cannot be read in the saved draft, Record answers 200
    and posts what it posted before issue 497, with the warning. A fault while reading the posting is raised."""
    w = issue(client, db_cursor, shipping, key)
    draft = prep_lines(client, w['order'], shipping, key, request(w, 'a'), [w['new'], w['old']]).json()
    stored = copy.deepcopy(ticket_row(db_cursor, draft)['draft'])
    next(l for l in stored['lines'] if l['line_id'] == w['b'])['lots'][0]['quantity_lb'] = 'twenty'
    db_cursor.execute('UPDATE write_tickets SET draft=%s WHERE id=%s', (json.dumps(stored), draft['ticket_id']))
    with caplog.at_level('WARNING', logger='pallet_lots'):
        done = record(client, draft, key)
    assert done.status_code == 200, done.text
    assert posted_by_line(db_cursor, done.json()) == {w['a']: [(w['new']['id'], 60.0)], w['b']: [(w['old']['id'], 20.0)]}
    assert sum(r.getMessage().startswith('SHIP_DRAFT_NOT_COMPARED') for r in caplog.records) == 1

    class Fault(Exception):
        pass

    def broken(cur, shipment_id):
        raise Fault('the database failed')
    monkeypatch.setattr(pallet_lots, 'posted_lots', broken)
    with pytest.raises(Fault):
        pallet_lots.posted_as_suggested(main, db_cursor, {'lines': []}, done.json()['shipment_id'], draft=stored)
