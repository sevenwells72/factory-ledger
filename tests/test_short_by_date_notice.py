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
from tests.test_write_tickets_part2 import items  # noqa: F401

pytestmark = pytest.mark.db
KIND = 'order_short_by_date'
MONDAY = date(2026, 12, 21)


FIRST = 'order_short_by_date_first'


@pytest.fixture
def later(db_cursor, notices_on):
    """Not the first run any more: Luz had the combined first notice long ago."""
    assert person_notices.notify(None, db_cursor, to=['Luz'], kind=FIRST, source_key=f'{FIRST}:1:2026-01-05',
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

def first(cur, when=MONDAY):
    return person_notices.run_reminders(None, cur, when, [notice_reminders.SHORT_RULE])[KIND]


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
    [note] = rows(db_cursor)                                   # one notice, and no single ones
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
    assert note['link'].startswith('index.html?section=orders&told=') and len(note['link']) <= 500
    assert [mark.split('.')[0] for mark in note['link'].split('&told=')[1].split('-')] == [str(three[k]) for k in 'cab']
    assert first(db_cursor) == 0 and len(rows(db_cursor)) == 1                 # a second run the same morning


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
    [note] = rows(db_cursor)
    assert note['kind'] == FIRST and note['subject'].endswith(': 2')


def test_a_failed_first_notice_leaves_nothing_and_the_other_reminders_go_out(client, db_cursor, notices_on, ready_order, key, shop, monkeypatch):
    tick(client, ready_order, key)
    ready_since(db_cursor, ready_order, main.get_plant_now().replace(year=2026, month=12, day=14, hour=10))
    order(shop, 'chips', 80, day(2))
    order(shop, 'bar', 80, day(3))
    emails_to = person_notices.emails_to

    def broken(cur, name):
        cur.execute("SELECT 1 FROM notices WHERE kind='order_ready'")          # the Ready reminder is another notice
        cur.execute('SELECT no_such_column FROM notices')
    monkeypatch.setattr(person_notices, 'emails_to', lambda cur, name: broken(cur, name) if 'short' in _kind[0] else emails_to(cur, name))
    _kind, notify = [''], person_notices.notify

    def watched(api, cur, **kw):
        _kind[0] = kw['kind']
        return notify(api, cur, **kw)
    monkeypatch.setattr(person_notices, 'notify', watched)
    rules = [notice_reminders.SHORT_RULE, notice_reminders.READY_RULE]
    assert person_notices.run_reminders(None, db_cursor, MONDAY, rules) == {KIND: 0, 'ready_waiting': 1}
    assert rows(db_cursor, kind=FIRST) == rows(db_cursor, kind=KIND) == []
    monkeypatch.undo()
    assert first(db_cursor, MONDAY + timedelta(days=1)) == 1                   # still the first run: combined
    [note] = rows(db_cursor, kind=FIRST)
    assert note['subject'].endswith(': 2') and rows(db_cursor, kind=KIND) == []


def test_more_orders_than_one_notice_holds_go_on_in_further_ones_and_none_is_left_out(db_cursor, notices_on, shop):
    """How many notices it takes depends on how long the order ids and labels are (a database that has
    seen many orders has longer ids), so the rule is checked, not a fixed number of parts."""
    orders = [order(shop, 'chips', 10 + n, day(n))[0] for n in range(70)]
    made = first(db_cursor)
    notes = rows(db_cursor, kind=FIRST)
    assert made == len(notes) >= 2 and rows(db_cursor, kind=KIND) == []        # 70 marks never fit one 500-character link
    for n, note in enumerate(notes, 1):
        assert note['subject'] == f'Orders that cannot be filled by their date: 70 (part {n} of {made})'
        assert note['subject_es'] == f'Pedidos que no se pueden completar para su fecha: 70 (parte {n} de {made})'
        assert len(note['link']) <= 500 and len(note['body']) <= 8000 and len(note['body_es']) <= 8000
        assert note['body'].startswith('These orders cannot be filled in full by their date:\n\n')
        assert note['body'].endswith('\n\nDecide for each: wait, ship short, or change the date.')
        assert note['body_es'].endswith('\n\nDecide para cada uno: esperar, enviar incompleto o cambiar la fecha.')
        # The orders written in a notice are exactly the ones its link records as told.
        marked = [int(mark.split('.')[0]) for mark in note['link'].split('&told=')[1].split('-')]
        assert [o for o in orders if number(db_cursor, o) + ' (' in note['body']] == marked
    told = [int(mark.split('.')[0]) for note in notes for mark in note['link'].split('&told=')[1].split('-')]
    assert told == orders                                                      # each once, in the order of the date wanted
    for text in (''.join(n['body'] for n in notes), ''.join(n['body_es'] for n in notes)):
        assert all(text.count(number(db_cursor, o) + ' (') == 1 for o in orders)
    assert first(db_cursor, MONDAY + timedelta(days=1)) == 0                   # every one of them counts as told


def test_long_order_ids_split_earlier_and_still_leave_none_out():
    """The same split with seven-digit order ids, as after years of orders: more parts, nothing lost."""
    found = [{'order': {'id': 1000000 + n}, 'label': f'SO-{n} (Customer)', 'wanted': date(2026, 12, 21), 'picture': 'abcdef1234',
              'en': ['- Chips: 10 lb to ship, short 10 lb'], 'es': ['- Chips: 10 lb por enviar, faltan 10 lb']} for n in range(70)]
    notes = order_notices._first_short_notices(found)
    assert len(notes) == 3 and all(len(n['link']) <= 500 for n in notes)       # 70 marks of 14 characters and a hyphen
    marks = [mark for n in notes for mark in n['link'].split('&told=')[1].split('-')]
    assert marks == [f'{1000000 + n}.abcdef' for n in range(70)]
    assert [n['source_key'] for n in notes] == [f'order_short_by_date_first:{k}' for k in (1, 2, 3)]


def test_an_order_with_very_many_short_products_says_how_many_more(db_cursor, notices_on, shop):
    from tests.test_kosher_oats_guard import _product
    oid, _ = order(shop, 'chips', 10, day(2))
    for n in range(27):
        _add_line(db_cursor, oid, _product(db_cursor, f'p{n:02d}', 'finished', shop['token'])['id'], 5)
    assert first(db_cursor) == 1
    [note] = rows(db_cursor, kind=FIRST)
    assert note['body'].count('\n- ') == 26 and '\n- and 3 more products: see the orders list\n\n' in note['body']
    assert '\n- y 3 productos más: mira la lista de pedidos\n\n' in note['body_es']
