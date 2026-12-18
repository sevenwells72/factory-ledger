"""Luz is told when an open order cannot be filled in full by its date (order_notices.py; card B66,
audit lines A6-05.3-04 and A8-05.3-01), LOCAL test database only.

The weekday job (scripts/notice_reminders.py) asks stock_check, the same count as "Short N lb"
beside the order, and tells Luz once per order and shortage picture.
"""
from datetime import date, timedelta

import pytest

import main
import order_notices
import person_notices
import stock_check
from scripts import notice_reminders
from tests.test_actor_attribution import actors, client  # noqa: F401  (fixtures)
from tests.test_health_v3 import _add_line
from tests.test_kosher_oats_guard import world  # noqa: F401
from tests.test_order_notices import key, order as ready_order, ready_since, tick  # noqa: F401
from tests.test_person_notices import notices_on, rows  # noqa: F401
from tests.test_ship_tickets import shipping, storage  # noqa: F401
from tests.test_stock_check import day, listed, order, ready, shop, stock  # noqa: F401
from tests.test_trusted_browsers import migrated, people  # noqa: F401
from tests.test_write_tickets import headers
from tests.test_write_tickets_part2 import items  # noqa: F401

pytestmark = pytest.mark.db
KIND = 'order_short_by_date'
MONDAY = date(2026, 12, 21)


FIRST = 'order_short_by_date_first'


@pytest.fixture
def later(db_cursor, notices_on):
    """Not the first run any more: Luz had the combined first notice long ago."""
    assert person_notices.notify(None, db_cursor, to=['Luz'], kind=FIRST, source_key=f'{FIRST}:2026-01-05',
                                 subject='Orders that cannot be filled by their date: 1', body='Long ago.', email=False)
    return notices_on


def run(cur, when=MONDAY):
    return person_notices.run_reminders(None, cur, when, [notice_reminders.SHORT_RULE])[KIND]


def number(cur, order_id):
    cur.execute('SELECT order_number FROM sales_orders WHERE id=%s', (order_id,))
    return cur.fetchone()['order_number']


def test_a_short_order_tells_luz_once_in_both_languages(client, db_cursor, later, shop):
    stock(shop, 'chips', 100)
    soon, _ = order(shop, 'chips', 70, day(2))
    late, _ = order(shop, 'chips', 80, day(9))
    db_cursor.execute("UPDATE sales_orders SET customer_po='4471' WHERE id=%s", (late,))
    assert run(db_cursor) == 1
    [note] = rows(db_cursor, kind=KIND)
    label, name = f"{number(db_cursor, late)} ({shop['name']}, PO 4471)", shop['chips']['name']
    assert note['recipient_name'] == 'Luz'
    assert note['subject'] == f"Short for its date: {shop['name']}, {number(db_cursor, late)}"
    assert note['subject_es'] == f"No alcanza para su fecha: {shop['name']}, {number(db_cursor, late)}"
    assert note['body'] == (f'Order {label} cannot be filled in full by {day(9)}.\n'
                            f'- {name}: 80 lb to ship, short 50 lb\n'
                            'Decide: wait, ship short, or change the date.')
    assert note['body_es'] == (f'El pedido {label} no se puede completar para el {day(9)}.\n'
                               f'- {name}: 80 lb por enviar, faltan 50 lb\n'
                               'Decide: esperar, enviar incompleto o cambiar la fecha.')
    assert note['link'] == order_notices.order_link(late) and note['email_status'] in ('pending', 'none')
    # The same number as beside the order on the orders screen.
    assert listed(client, shop)[late]['shortage_lb'] == 50 and listed(client, shop)[soon]['shortage_lb'] == 0


def test_only_luz_is_told(db_cursor, later, shop):
    order(shop, 'chips', 80, day(3))
    run(db_cursor)
    assert [n['recipient_name'] for n in rows(db_cursor)] == ['Luz', 'Luz']


def test_enough_stock_tells_nobody(db_cursor, later, shop):
    stock(shop, 'chips', 100)
    order(shop, 'chips', 100, day(2))
    assert run(db_cursor) == 0 and rows(db_cursor, kind=KIND) == []


def test_the_same_picture_is_told_once_whatever_the_pounds(db_cursor, later, shop):
    stock(shop, 'chips', 30)
    _, line = order(shop, 'chips', 80, day(9))
    assert [run(db_cursor), run(db_cursor)] == [1, 0]                       # twice the same morning
    assert run(db_cursor, MONDAY + timedelta(days=1)) == 0                  # the next day
    db_cursor.execute('UPDATE sales_order_lines SET quantity_lb=95 WHERE id=%s', (line,))
    assert run(db_cursor, MONDAY + timedelta(days=2)) == 0                  # short by more: nothing new
    assert len(rows(db_cursor, kind=KIND)) == 1


def test_a_newly_short_product_tells_her_again_at_most_once_a_day(db_cursor, later, shop):
    stock(shop, 'bar', 100)
    oid, _ = order(shop, 'chips', 80, day(9))
    assert run(db_cursor) == 1
    _add_line(db_cursor, oid, shop['bar']['id'], 130)
    assert run(db_cursor) == 1                                              # a new picture, even the same day
    assert run(db_cursor) == 0
    body = rows(db_cursor, kind=KIND)[-1]['body']
    assert f"- {shop['bar']['name']}: 130 lb to ship, short 30 lb" in body
    assert f"- {shop['chips']['name']}: 80 lb to ship, short 80 lb" in body
    assert len(rows(db_cursor, kind=KIND)) == 2


def test_a_shortage_that_goes_away_says_nothing_and_the_same_one_coming_back_is_not_repeated(db_cursor, later, shop):
    oid, _ = order(shop, 'chips', 80, day(9))
    assert run(db_cursor) == 1
    stock(shop, 'chips', 80)
    assert run(db_cursor, MONDAY + timedelta(days=1)) == 0                  # enough now: nothing sent
    order(shop, 'chips', 80, day(1))                          # takes the stock first
    assert run(db_cursor, MONDAY + timedelta(days=2)) == 0                  # the picture Luz already has
    assert len(rows(db_cursor, kind=KIND)) == 1


def test_another_date_that_is_still_short_tells_her_again(db_cursor, later, shop):
    oid, _ = order(shop, 'chips', 80, day(9))
    assert run(db_cursor) == 1
    db_cursor.execute('UPDATE sales_orders SET requested_ship_date=%s WHERE id=%s', (day(20), oid))
    assert run(db_cursor, MONDAY + timedelta(days=1)) == 1
    assert f'by {day(20)}.' in rows(db_cursor, kind=KIND)[-1]['body']


def test_a_date_in_the_past_counts(db_cursor, later, shop):
    order(shop, 'chips', 80, day(-3))
    assert run(db_cursor) == 1
    assert f'cannot be filled in full by {day(-3)}.' in rows(db_cursor, kind=KIND)[0]['body']


def test_cancelled_closed_shipped_undated_and_ready_orders_tell_nobody(db_cursor, later, shop):
    cur = db_cursor
    order(shop, 'chips', 80, None)                                          # no date wanted
    cancelled, _ = order(shop, 'chips', 80, day(2))
    closed, _ = order(shop, 'chips', 80, day(2))
    cur.execute("UPDATE sales_orders SET state='cancelled', state_reason='customer_cancelled' WHERE id=%s", (cancelled,))
    cur.execute("UPDATE sales_orders SET state='closed', state_reason='short_closed' WHERE id=%s", (closed,))
    _, line = order(shop, 'chips', 80, day(2))                              # all of it shipped
    lot = stock(shop, 'chips', 80)
    cur.execute("INSERT INTO transactions(type,notes) VALUES ('ship','SBD') RETURNING id")
    txn = cur.fetchone()['id']
    cur.execute('INSERT INTO transaction_lines(transaction_id,product_id,lot_id,quantity_lb) VALUES (%s,%s,%s,-80)',
                (txn, shop['chips']['id'], lot['id']))
    cur.execute('INSERT INTO sales_order_shipments(sales_order_line_id,transaction_id,quantity_lb) VALUES (%s,%s,80)', (line, txn))
    _, line = order(shop, 'chips', 80, day(2))                              # its only line cancelled
    cur.execute("UPDATE sales_order_lines SET line_status='cancelled' WHERE id=%s", (line,))
    pallet, _ = order(shop, 'chips', 80, day(2))                            # Ready: Luz has the Ready notice
    ready(shop, pallet)
    assert run(cur) == 0 and rows(cur, kind=KIND) == []
    ready(shop, pallet, on=False)
    assert run(cur) == 1


def test_the_next_expected_delivery_is_the_one_stock_check_gives(db_cursor, later, shop):
    cur = db_cursor
    order(shop, 'chips', 80, day(2))
    cur.execute("INSERT INTO suppliers(name) VALUES (%s) RETURNING id", ('Mill ' + shop['token'],))
    supplier = cur.fetchone()['id']
    cur.execute('''INSERT INTO expected_receipts(product_id,supplier_id,expected_qty,expected_date,reference_number,status)
                   VALUES (%s,%s,500,%s,'PO-500','open')''', (shop['chips']['id'], supplier, day(6)))
    assert run(cur) == 1
    note = rows(cur, kind=KIND)[0]
    tail = f"500 lb (Mill {shop['token']}, PO-500), {day(6)}"
    assert f'short 80 lb. Next delivery expected: {tail}\n' in note['body']
    assert f'faltan 80 lb. Próxima entrega esperada: {tail}\n' in note['body_es']
    cur.execute('UPDATE expected_receipts SET expected_date=NULL WHERE product_id=%s', (shop['chips']['id'],))
    cur.execute('DELETE FROM notices WHERE kind=%s', (KIND,))
    [found] = order_notices.short_by_date_reminders(main, cur, MONDAY)
    assert 'PO-500), no date yet\n' in found['body'] and 'PO-500), aún sin fecha\n' in found['body_es']


def test_the_numbers_are_stock_checks_answer_for_each_order(client, db_cursor, later, shop):
    """Every order told, and every pound in it, is what the orders screen and the To make list say."""
    stock(shop, 'chips', 100)
    stock(shop, 'bar', 20)
    a, _ = order(shop, 'chips', 70, day(2))
    b, _ = order(shop, 'chips', 80, day(9))
    _add_line(db_cursor, b, shop['bar']['id'], 45.4)
    c, _ = order(shop, 'bar', 12, day(1))
    notes = {n['source_key'].split(':')[1]: n for n in order_notices.short_by_date_reminders(main, db_cursor, MONDAY)}
    screen = listed(client, shop)
    assert set(notes) == {str(o) for o in (a, b, c) if screen[o]['shortage_lb'] > 0.01} == {str(b)}
    answer = stock_check.short_orders(main, db_cursor)[b]
    assert sum(p['short_lb'] for p in answer) == pytest.approx(screen[b]['shortage_lb'])
    assert {p['product']: p['short_lb'] for p in answer} == {
        line['product']: pytest.approx(line['shortage_lb']) for line in screen[b]['pallet_lines'] if line['shortage_lb'] > 0.01}
    body = notes[str(b)]['body']
    assert f"- {shop['chips']['name']}: 80 lb to ship, short 50 lb" in body
    assert f"- {shop['bar']['name']}: 45 lb to ship, short 37 lb" in body        # 45.4 and 37.4 on the screen too
    to_make = {i['product_id']: i for i in stock_check.to_make(main, db_cursor)['items']}
    for p in answer:
        assert [o['short_lb'] for o in to_make[p['product_id']]['orders'] if o['order_id'] == b] == [pytest.approx(p['short_lb'], abs=0.005)]


def test_nothing_before_the_notices_exist(db_cursor, people, shop):
    order(shop, 'chips', 80, day(2))
    assert order_notices.short_by_date_reminders(main, db_cursor, MONDAY) == []
    assert person_notices.run_reminders(None, db_cursor, MONDAY, [notice_reminders.SHORT_RULE]) == {}


def test_a_fault_in_this_rule_leaves_the_other_reminders_alone(client, db_cursor, notices_on, ready_order, key, monkeypatch, capsys):
    tick(client, ready_order, key)
    ready_since(db_cursor, ready_order, main.get_plant_now().replace(year=2026, month=12, day=14, hour=10))
    def broken(api, cur):
        cur.execute('SELECT no_such_column FROM sales_orders')
    monkeypatch.setattr(stock_check, 'short_orders', broken)
    counts = person_notices.run_reminders(None, db_cursor, MONDAY, [notice_reminders.SHORT_RULE, notice_reminders.READY_RULE])
    assert counts == {KIND: 0, 'ready_waiting': 1}
    assert 'Short-by-date reminders failed (UndefinedColumn)' in capsys.readouterr().err



def test_pounds_round_as_on_the_orders_screen(db_cursor, later, shop):
    """so-list.js: whole pounds, a half rounds up, and only a shortage is never written below 1 lb."""
    stock(shop, 'chips', 20)
    stock(shop, 'bar', 0.3)
    oid, _ = order(shop, 'chips', 32.5, day(2))              # short 12.5: "Short 13 lb" on the screen
    _add_line(db_cursor, oid, shop['bar']['id'], 0.4)        # 0.4 lb to ship, short 0.1
    [found] = order_notices.short_by_date_reminders(main, db_cursor, MONDAY)
    assert f"- {shop['chips']['name']}: 33 lb to ship, short 13 lb\n" in found['body']
    assert f"- {shop['bar']['name']}: 0 lb to ship, short 1 lb\n" in found['body']
    assert f"- {shop['chips']['name']}: 33 lb por enviar, faltan 13 lb\n" in found['body_es']
    assert f"- {shop['bar']['name']}: 0 lb por enviar, faltan 1 lb\n" in found['body_es']
    assert [order_notices._whole_lb(v) for v in (0.5, 1.5, 2.5, 1249.5, 0.4)] == ['1 lb', '2 lb', '3 lb', '1,250 lb', '0 lb']
    assert [order_notices._whole_lb(v, least=1) for v in (0.02, 0.4, 12.5)] == ['1 lb', '1 lb', '13 lb']


def test_a_then_b_then_a_again_is_two_notices(db_cursor, later, shop):
    oid, chips = order(shop, 'chips', 80, day(9))
    bar = _add_line(db_cursor, oid, shop['bar']['id'], 60)
    stock(shop, 'bar', 60)

    def short(key):                                             # only this product is short
        db_cursor.execute('UPDATE sales_order_lines SET quantity_lb=%s WHERE id=%s', (80 if key == 'chips' else 0, chips))
        db_cursor.execute('UPDATE sales_order_lines SET quantity_lb=%s WHERE id=%s', (90 if key == 'bar' else 60, bar))
    short('chips')
    assert run(db_cursor, MONDAY) == 1                          # A
    short('bar')
    assert run(db_cursor, MONDAY + timedelta(days=1)) == 1      # B
    short('chips')
    assert run(db_cursor, MONDAY + timedelta(days=2)) == 0      # A again: she was told on Monday
    short('bar')
    assert run(db_cursor, MONDAY + timedelta(days=3)) == 0
    assert len(rows(db_cursor, kind=KIND)) == 2


def test_a_shortage_that_lasts_is_told_again_after_fourteen_days(db_cursor, later, shop):
    assert order_notices.SHORT_REPEAT_DAYS == 14
    order(shop, 'chips', 80, day(30))
    assert run(db_cursor, MONDAY) == 1
    assert [run(db_cursor, MONDAY + timedelta(days=d)) for d in (1, 7, 13)] == [0, 0, 0]
    assert run(db_cursor, MONDAY + timedelta(days=14)) == 1     # two weeks later, still short
    assert run(db_cursor, MONDAY + timedelta(days=15)) == 0
    assert len(rows(db_cursor, kind=KIND)) == 2


def test_amounts_are_rounded_once_from_the_unrounded_count(client, db_cursor, later, shop):
    """12.499 lb is "12 lb" on the screen: rounding to cents first and then to pounds would say 13."""
    oid, _ = order(shop, 'chips', 12.499, day(2))
    [found] = order_notices.short_by_date_reminders(main, db_cursor, MONDAY)
    assert f"- {shop['chips']['name']}: 12 lb to ship, short 12 lb\n" in found['body']
    assert f"- {shop['chips']['name']}: 12 lb por enviar, faltan 12 lb\n" in found['body_es']
    assert listed(client, shop)[oid]['shortage_lb'] == pytest.approx(12.499)
    [product] = stock_check.short_orders(main, db_cursor)[oid]
    assert product['short_lb'] == pytest.approx(12.499, abs=1e-9) and product['to_ship_lb'] == pytest.approx(12.499, abs=1e-9)


def test_tiny_shortages_that_add_up_on_the_screen_are_told_too(client, db_cursor, later, shop):
    """Two lines each 0.006 lb short: the screen adds them up and says "Short 1 lb"; so does the notice."""
    stock(shop, 'chips', 9.994)
    stock(shop, 'bar', 9.994)
    oid, _ = order(shop, 'chips', 10, day(2))
    _add_line(db_cursor, oid, shop['bar']['id'], 10)
    screen = listed(client, shop)[oid]
    assert screen['shortage_lb'] == pytest.approx(0.012) and screen['shortage_lb'] > 0.01
    assert [i for i in stock_check.to_make(main, db_cursor)['items'] if i['product_id'] in (shop['chips']['id'], shop['bar']['id'])] == []
    assert run(db_cursor) == 1
    body = rows(db_cursor, kind=KIND)[0]['body']
    assert f"- {shop['chips']['name']}: 10 lb to ship, short 1 lb\n" in body
    assert f"- {shop['bar']['name']}: 10 lb to ship, short 1 lb\n" in body


def test_one_tiny_shortage_the_screen_calls_enough_tells_nobody(client, db_cursor, later, shop):
    stock(shop, 'chips', 9.994)
    oid, _ = order(shop, 'chips', 10, day(2))
    assert listed(client, shop)[oid]['shortage_lb'] == pytest.approx(0.006)        # "Enough stock" on the screen
    assert run(db_cursor) == 0 and stock_check.short_orders(main, db_cursor) == {}


def test_tiny_shortages_of_bought_items_still_show_their_next_delivery(db_cursor, later, shop, monkeypatch):
    """Two bought items each 0.006 lb short are not on the To make list; the delivery is read without it."""
    cur = db_cursor
    cur.execute('UPDATE products SET parent_batch_product_id=NULL WHERE id=%s', (shop['bag']['id'],))     # bought now
    stock(shop, 'chips', 9.994)
    stock(shop, 'bag', 9.994)
    stock(shop, 'bar', 9.994)
    oid, _ = order(shop, 'chips', 10, day(2))
    _add_line(cur, oid, shop['bag']['id'], 10)
    _add_line(cur, oid, shop['bar']['id'], 10)                  # made from the batch: no delivery of its own
    cur.execute("INSERT INTO suppliers(name) VALUES (%s) RETURNING id", ('Mill ' + shop['token'],))
    supplier = cur.fetchone()['id']
    for key, qty in (('chips', 40), ('bag', 60), ('bar', 70)):
        cur.execute('''INSERT INTO expected_receipts(product_id,supplier_id,expected_qty,expected_date,reference_number,status)
                       VALUES (%s,%s,%s,%s,%s,'open')''', (shop[key]['id'], supplier, qty, day(6), f'PO-{qty}'))
    monkeypatch.setattr(stock_check, 'to_make', lambda *a: pytest.fail('the stock is counted once'))
    [found] = order_notices.short_by_date_reminders(main, cur, MONDAY)
    mill = 'Mill ' + shop['token']
    assert f"- {shop['chips']['name']}: 10 lb to ship, short 1 lb. Next delivery expected: 40 lb ({mill}, PO-40), {day(6)}\n" in found['body']
    assert f"- {shop['bag']['name']}: 10 lb to ship, short 1 lb. Next delivery expected: 60 lb ({mill}, PO-60), {day(6)}\n" in found['body']
    assert f"- {shop['bar']['name']}: 10 lb to ship, short 1 lb\n" in found['body']


# ── The first run after release: one combined notice (owner, 2026-12-17, issue 410) ──────────────

TOLD = 'order_short_told'


def seen(cur, **where):
    """What Luz can see: the records "told in the combined notice" are not notices."""
    return [n for n in rows(cur, **where) if n['kind'] != TOLD]


def first(cur, when=MONDAY):
    """Run the rule; the number of new notices Luz can see."""
    before = len(seen(cur))
    person_notices.run_reminders(None, cur, when, [notice_reminders.SHORT_RULE])
    return len(seen(cur)) - before


@pytest.fixture
def three(db_cursor, notices_on, shop):
    """Three short orders (c wanted first), and one with enough stock."""
    stock(shop, 'bar', 20)
    a, _ = order(shop, 'chips', 80, day(9))
    db_cursor.execute("UPDATE sales_orders SET customer_po='4471' WHERE id=%s", (a,))
    b, _ = order(shop, 'chips', 12.5, day(12))
    _add_line(db_cursor, b, shop['bag']['id'], 30)
    c, _ = order(shop, 'bar', 45, day(-1))
    fine, _ = order(shop, 'bar', 10, day(-2))
    return {'a': a, 'b': b, 'c': c, 'fine': fine, 'shop': shop,
            'label': {k: f"{number(db_cursor, o)} ({shop['name']}{', PO 4471' if k == 'a' else ''})" for k, o in (('a', a), ('b', b), ('c', c))}}


def test_the_first_run_is_one_combined_notice(db_cursor, three):
    shop, label = three['shop'], three['label']
    assert first(db_cursor) == 1
    [note] = seen(db_cursor)                                   # one notice, and no single ones
    assert (note['recipient_name'], note['kind']) == ('Luz', FIRST)
    assert note['subject'] == 'Orders that cannot be filled by their date: 3'
    assert note['subject_es'] == 'Pedidos que no se pueden completar para su fecha: 3'
    assert note['body'] == (
        'These orders cannot be filled in full by their date:\n\n'
        f"{label['c']}, date wanted {day(-1)}\n"
        f"- {shop['bar']['name']}: 45 lb to ship, short 35 lb\n\n"
        f"{label['a']}, date wanted {day(9)}\n"
        f"- {shop['chips']['name']}: 80 lb to ship, short 80 lb\n\n"
        f"{label['b']}, date wanted {day(12)}\n"
        f"- {shop['bag']['name']}: 30 lb to ship, short 30 lb\n"
        f"- {shop['chips']['name']}: 13 lb to ship, short 13 lb\n\n"
        'Decide for each: wait, ship short, or change the date.')
    assert note['body_es'] == (
        'Estos pedidos no se pueden completar para su fecha:\n\n'
        f"{label['c']}, fecha pedida {day(-1)}\n"
        f"- {shop['bar']['name']}: 45 lb por enviar, faltan 35 lb\n\n"
        f"{label['a']}, fecha pedida {day(9)}\n"
        f"- {shop['chips']['name']}: 80 lb por enviar, faltan 80 lb\n\n"
        f"{label['b']}, fecha pedida {day(12)}\n"
        f"- {shop['bag']['name']}: 30 lb por enviar, faltan 30 lb\n"
        f"- {shop['chips']['name']}: 13 lb por enviar, faltan 13 lb\n\n"
        'Decide para cada uno: esperar, enviar incompleto o cambiar la fecha.')
    assert note['link'] == 'index.html?section=orders' and note['source_key'] == f'{FIRST}:{MONDAY}'
    # Beside it, one record per order that it was told that day: never emailed, not a notice to read.
    records = rows(db_cursor, kind=TOLD)
    assert sorted(r['source_key'].split(':')[1] for r in records) == sorted(str(three[k]) for k in 'abc')
    assert {(r['recipient_name'], r['email_status'], r['sent_at'], r['source_key'].split(':')[3]) for r in records} == {('Luz', 'none', None, str(MONDAY))}
    assert first(db_cursor) == 0 and len(rows(db_cursor)) == 4                 # a second run the same morning


def test_after_the_first_run_unchanged_orders_wait_fourteen_days_and_a_new_product_is_told_singly(db_cursor, three):
    shop = three['shop']
    assert first(db_cursor) == 1
    assert first(db_cursor, MONDAY + timedelta(days=1)) == 0                   # nothing changed
    _add_line(db_cursor, three['c'], shop['chips']['id'], 5)                   # a newly short product on one order
    assert first(db_cursor, MONDAY + timedelta(days=2)) == 1
    [single] = rows(db_cursor, kind=KIND)
    assert single['source_key'].split(':')[1] == str(three['c']) and single['link'] == order_notices.order_link(three['c'])
    assert single['body'].startswith(f"Order {three['label']['c']} cannot be filled in full by {day(-1)}.\n")
    assert [first(db_cursor, MONDAY + timedelta(days=d)) for d in (3, 13)] == [0, 0]
    assert first(db_cursor, MONDAY + timedelta(days=14)) == 2                  # a and b: told on the first day
    assert sorted(n['source_key'].split(':')[1] for n in rows(db_cursor, kind=KIND)[1:]) == sorted(str(three[k]) for k in 'ab')
    assert first(db_cursor, MONDAY + timedelta(days=15)) == 0
    assert first(db_cursor, MONDAY + timedelta(days=16)) == 1                  # c: told singly on day 2
    assert len(rows(db_cursor, kind=FIRST)) == 1 and len(rows(db_cursor, kind=KIND)) == 4


def test_a_first_run_with_nothing_short_writes_nothing_and_the_next_one_is_still_combined(db_cursor, notices_on, shop):
    stock(shop, 'chips', 100)
    order(shop, 'chips', 60, day(2))
    assert first(db_cursor) == 0 and rows(db_cursor) == []
    order(shop, 'chips', 60, day(3))
    order(shop, 'bar', 5, day(4))
    assert first(db_cursor, MONDAY + timedelta(days=1)) == 1
    [note] = seen(db_cursor)
    assert note['kind'] == FIRST and note['subject'].endswith(': 2')


def test_a_failed_first_notice_tells_nothing_and_the_other_reminders_go_out(client, db_cursor, notices_on, ready_order, key, shop, monkeypatch):
    """The combined notice cannot be written: its records alone tell nothing, and the next run is still the first."""
    tick(client, ready_order, key)
    ready_since(db_cursor, ready_order, main.get_plant_now().replace(year=2026, month=12, day=14, hour=10))
    order(shop, 'chips', 80, day(2))
    order(shop, 'bar', 80, day(3))
    notify = person_notices.notify

    def broken(api, cur, **kw):
        if kw['kind'] == FIRST:
            kw = dict(kw, kind='Not A Kind')                                   # the table refuses it; notify swallows that
        return notify(api, cur, **kw)
    monkeypatch.setattr(person_notices, 'notify', broken)
    rules = [notice_reminders.SHORT_RULE, notice_reminders.READY_RULE]
    counts = person_notices.run_reminders(None, db_cursor, MONDAY, rules)
    assert counts['ready_waiting'] == 1 and seen(db_cursor, recipient_name='Luz', kind='ready_waiting')
    assert rows(db_cursor, kind=FIRST) == rows(db_cursor, kind=KIND) == [] and len(rows(db_cursor, kind=TOLD)) == 2
    monkeypatch.undo()
    assert first(db_cursor, MONDAY + timedelta(days=1)) == 1                   # still the first run: combined
    [note] = rows(db_cursor, kind=FIRST)
    assert note['subject'].endswith(': 2') and rows(db_cursor, kind=KIND) == []
    assert first(db_cursor, MONDAY + timedelta(days=2)) == 0


def test_a_hundred_and_twenty_short_orders_are_still_one_email(db_cursor, notices_on, shop):
    """Owner, issue 410: one combined first email however many orders are short; every one counts as told."""
    orders = [order(shop, 'chips', 10 + n, day(n))[0] for n in range(120)]
    assert first(db_cursor) == 1
    [note] = seen(db_cursor)
    assert note['kind'] == FIRST and note['subject'] == 'Orders that cannot be filled by their date: 120'
    assert note['subject_es'] == 'Pedidos que no se pueden completar para su fecha: 120'
    assert note['link'] == 'index.html?section=orders' and len(note['body']) <= 8000 and len(note['body_es']) <= 8000
    # As many as fit are written in full, the date wanted first; the rest are counted, never dropped silently.
    written = [o for o in orders if number(db_cursor, o) + ' (' in note['body']]
    assert written == orders[:len(written)] and 10 < len(written) < 120
    assert written == [o for o in orders if number(db_cursor, o) + ' (' in note['body_es']]
    left = 120 - len(written)
    assert note['body'].endswith(f'\n\nand {left} more orders: see the orders list\n\nDecide for each: wait, ship short, or change the date.')
    assert note['body_es'].endswith(f'\n\ny {left} pedidos más: mira la lista de pedidos\n\nDecide para cada uno: esperar, enviar incompleto o cambiar la fecha.')
    assert sorted(int(r['source_key'].split(':')[1]) for r in rows(db_cursor, kind=TOLD)) == sorted(orders)       # all told
    assert first(db_cursor, MONDAY + timedelta(days=1)) == 0                   # the next morning: nothing
    last = orders[-1]                                                          # not written in full, told all the same
    _add_line(db_cursor, last, shop['bar']['id'], 5)                           # its shortage changes
    assert first(db_cursor, MONDAY + timedelta(days=2)) == 1
    [single] = rows(db_cursor, kind=KIND)
    assert single['source_key'].split(':')[1] == str(last) and single['link'] == order_notices.order_link(last)
    assert first(db_cursor, MONDAY + timedelta(days=13)) == 0
    assert first(db_cursor, MONDAY + timedelta(days=14)) == 119                # one each, two weeks after the combined email
    assert sorted(int(n['source_key'].split(':')[1]) for n in rows(db_cursor, kind=KIND)[1:]) == sorted(orders[:-1])
    assert first(db_cursor, MONDAY + timedelta(days=15)) == 0 and len(rows(db_cursor, kind=FIRST)) == 1


def test_the_text_ends_with_one_more_order_in_the_singular():
    found = [{'order': {'id': n, 'order_number': f'SO-{n}'}, 'label': f'SO-{n} (Customer)', 'wanted': date(2026, 12, 21),
              'picture': 'abcdef1234', 'en': ['- Chips: 10 lb to ship, short 10 lb ' + 'x' * 3900],
              'es': ['- Chips: 10 lb por enviar, faltan 10 lb ' + 'x' * 3900]} for n in (1, 2)]
    note, *records = order_notices._first_short_notices(found)
    assert 'SO-1 (' in note['body'] and 'SO-2 (' not in note['body'] and len(note['body']) <= 8000
    assert note['body'].endswith('\n\nand 1 more order: see the orders list\n\nDecide for each: wait, ship short, or change the date.')
    assert note['body_es'].endswith('\n\ny 1 pedido más: mira la lista de pedidos\n\nDecide para cada uno: esperar, enviar incompleto o cambiar la fecha.')
    assert [r['source_key'] for r in records] == ['order_short_told:1:abcdef1234', 'order_short_told:2:abcdef1234']
    assert all(r['kind'] == TOLD and r['email'] is False for r in records)


def test_the_records_are_not_in_luzs_list_or_her_unread_count(client, db_cursor, three):
    from tests.test_person_notices import named
    assert first(db_cursor) == 1 and len(rows(db_cursor, kind=TOLD)) == 3
    luz = {**headers(), **named('Luz')}
    listed_ = client.get('/notices', headers=luz).json()
    assert [n['kind'] for n in listed_['notices']] == [FIRST] and listed_['unread'] == 1
    assert client.get('/notices/count', headers=luz).json()['unread'] == 1
    hidden = rows(db_cursor, kind=TOLD)[0]['id']
    assert client.post(f'/notices/{hidden}/read', headers=luz).status_code == 404
    assert client.post('/notices/read-all', headers=luz).json()['marked_read'] == 1
    assert all(r['read_at'] is None and r['email_status'] == 'none' for r in rows(db_cursor, kind=TOLD))


def test_two_lines_of_one_product_count_all_the_pounds_to_ship(client, db_cursor, notices_on, shop):
    """Two 50 lb lines and 75 lb in stock: 100 lb to ship, short 25; not "50 lb to ship"."""
    stock(shop, 'chips', 75)
    oid, _ = order(shop, 'chips', 50, day(2))
    _add_line(db_cursor, oid, shop['chips']['id'], 50)
    assert listed(client, shop)[oid]['shortage_lb'] == 25
    line = f"- {shop['chips']['name']}: 100 lb to ship, short 25 lb"
    linea = f"- {shop['chips']['name']}: 100 lb por enviar, faltan 25 lb"
    assert first(db_cursor) == 1                                               # the combined first notice
    [note] = rows(db_cursor, kind=FIRST)
    assert f'\n{line}\n\n' in note['body'] and f'\n{linea}\n\n' in note['body_es']
    db_cursor.execute('UPDATE sales_orders SET requested_ship_date=%s WHERE id=%s', (day(3), oid))
    assert first(db_cursor, MONDAY + timedelta(days=1)) == 1                   # its own notice
    [single] = rows(db_cursor, kind=KIND)
    assert f'\n{line}\n' in single['body'] and f'\n{linea}\n' in single['body_es']


def test_an_order_with_very_many_short_products_says_how_many_more(db_cursor, notices_on, shop):
    from tests.test_kosher_oats_guard import _product
    oid, _ = order(shop, 'chips', 10, day(2))
    for n in range(27):
        _add_line(db_cursor, oid, _product(db_cursor, f'p{n:02d}', 'finished', shop['token'])['id'], 5)
    assert first(db_cursor) == 1
    [note] = rows(db_cursor, kind=FIRST)
    assert note['body'].count('\n- ') == 26 and '\n- and 3 more products: see the orders list\n\n' in note['body']
    assert '\n- y 3 productos más: mira la lista de pedidos\n\n' in note['body_es']
