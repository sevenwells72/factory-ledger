"""Stock is counted Ready orders first. A "Ready, short" mark whose confirmation no longer stands is not Ready
there either (issue 490 item 4, review round 3): `main.py::_load_sales_order_readiness` hands the ids from
`ready_from_pallets.unconfirmed_short_ids` to the one count every page and notice uses. LOCAL test database only.

The fault: two orders each need 100 lb and 100 lb is in stock. The later order carries such a mark. It took all
the stock, so Luz was told the EARLIER order was short, and the later one never entered the short list."""
from pathlib import Path

import pytest

import main
import order_notices
import ready_from_pallets
import stock_check
from tests.test_actor_attribution import actors, client  # noqa: F401  (fixtures)
from tests.test_kosher_oats_guard import world  # noqa: F401
from tests.test_person_notices import notices_on, rows  # noqa: F401
from tests.test_short_by_date_notice import KIND, later, number, run  # noqa: F401
from tests.test_stock_check import day, listed, order, ready, shop, stock  # noqa: F401
from tests.test_trusted_browsers import migrated, people  # noqa: F401
from tests.test_write_tickets_part2 import items  # noqa: F401

pytestmark = pytest.mark.db
ROOT = Path(__file__).resolve().parents[1]


def pallets_on(cur):
    """125 and 130: pallet entry and Ready from the pallets, as in production."""
    cur.execute((ROOT / 'migrations/125_order_pallets.sql').read_text())
    cur.execute((ROOT / 'migrations/130_ready_from_pallets.sql').read_text())


def mark_short(shop, order_id):
    """The order carries a "Ready, short" mark. It has no pallet line and no confirmation, so nothing stands
    behind the mark: what a product edit, or a mark from before the rule, leaves behind."""
    ready(shop, order_id)
    shop['cur'].execute("""UPDATE sales_order_flags SET ready_source='pallets_short'
                           WHERE so_number=(SELECT order_number FROM sales_orders WHERE id=%s)""", (order_id,))


def count(cur, shop):
    """The whole count for the customer's open orders, as the pages and the notice get it."""
    cur.execute("""SELECT so.id, so.order_number, so.requested_ship_date, COALESCE(f.ready, false) AS ready
                   FROM sales_orders so LEFT JOIN sales_order_flags f ON f.so_number=so.order_number
                   WHERE so.customer_id=%s AND so.state='open' ORDER BY so.id""", (shop['customer'],))
    return main._load_sales_order_readiness(cur, cur.fetchall()), stock_check.short_orders(main, cur)


def test_the_earlier_order_keeps_the_stock_and_luz_is_told_about_the_later_one(client, db_cursor, later, shop):
    pallets_on(db_cursor)
    stock(shop, 'chips', 100)
    early, _ = order(shop, 'chips', 100, day(2))
    late, _ = order(shop, 'chips', 100, day(9))
    mark_short(shop, late)
    assert ready_from_pallets.unconfirmed_short_ids(db_cursor) == {late}
    # The real count: the later order is the short one, on the page and in the list the notice reads.
    assert set(stock_check.short_orders(main, db_cursor)) == {late}
    assert [listed(client, shop)[o]['shortage_lb'] for o in (early, late)] == [0, 100]
    assert run(db_cursor) == 1
    [note] = rows(db_cursor, kind=KIND)
    assert number(db_cursor, late) in note['subject'] and number(db_cursor, early) not in note['body']
    assert note['source_key'].startswith(f'{KIND}:{late}:')


def test_an_order_that_is_really_ready_still_comes_first(client, db_cursor, later, shop):
    """Unchanged: a Ready tick from before the pallets, and a Ready from pallets that match, keep the stock."""
    pallets_on(db_cursor)
    stock(shop, 'chips', 100)
    early, _ = order(shop, 'chips', 100, day(2))
    late, _ = order(shop, 'chips', 100, day(9))
    ready(shop, late)                                                         # a hand tick: no source
    assert ready_from_pallets.unconfirmed_short_ids(db_cursor) == set()
    assert set(stock_check.short_orders(main, db_cursor)) == {early}
    assert [listed(client, shop)[o]['shortage_lb'] for o in (early, late)] == [100, 0]
    assert run(db_cursor) == 1 and number(db_cursor, early) in rows(db_cursor, kind=KIND)[0]['subject']


def test_with_no_such_order_the_count_is_exactly_what_it_was(client, db_cursor, shop, monkeypatch):
    """Several competing orders, some Ready. The count is the same with the markers absent, with them on, and
    with the old query (no ids passed): only an order with such a mark can change anything."""
    stock(shop, 'chips', 250)
    stock(shop, 'bar', 60)
    a, _ = order(shop, 'chips', 100, day(1))
    b, _ = order(shop, 'chips', 100, day(3))
    c, _ = order(shop, 'chips', 100, day(5))
    d, _ = order(shop, 'bar', 70, day(2))
    e, _ = order(shop, 'bar', 30, day(8))
    ready(shop, c)
    ready(shop, e)
    asked = []
    real = ready_from_pallets.unconfirmed_short_ids
    monkeypatch.setattr(ready_from_pallets, 'unconfirmed_short_ids', lambda cur, ids=None: asked.append(1) or real(cur, ids))
    off = count(db_cursor, shop)                                              # markers absent
    assert asked and real(db_cursor) == set()
    assert set(off[1]) == {b, d}                                              # Ready orders first, then by date
    pallets_on(db_cursor)
    on = count(db_cursor, shop)                                               # markers on, no such order
    assert on == off and repr(on) == repr(off)
    # The query as it was before this change gives the same rows: the new condition is "and not in an empty list".
    assert main.SALES_ORDER_READINESS_SQL.count('AND NOT (so.id = ANY(%s::integer[]))) AS order_ready') == 1
    old_sql = main.SALES_ORDER_READINESS_SQL.replace(
        '(COALESCE(sof.ready, false) AND NOT (so.id = ANY(%s::integer[]))) AS order_ready', 'COALESCE(sof.ready, false) AS order_ready')
    ids = sorted((a, b, c, d, e))
    db_cursor.execute(old_sql, (ids, [], [], main.BALANCE_EPSILON))
    before = db_cursor.fetchall()
    db_cursor.execute(main.SALES_ORDER_READINESS_SQL, (ids, [], [], [], main.BALANCE_EPSILON))
    assert db_cursor.fetchall() == before and len(before) == 5
    # And only such a mark changes it: c loses its place, so b is covered and c is short.
    mark_short(shop, c)
    assert set(count(db_cursor, shop)[1]) == {c, d}


def test_a_fault_reading_the_marks_leaves_the_count_as_it_was(client, db_cursor, shop, monkeypatch):
    pallets_on(db_cursor)
    stock(shop, 'chips', 100)
    early, _ = order(shop, 'chips', 100, day(2))
    late, _ = order(shop, 'chips', 100, day(9))
    ready(shop, late)

    def broken(cur, order_id):
        raise RuntimeError('TEST fault')
    monkeypatch.setattr(ready_from_pallets, 'wanted', broken)
    mark_short(shop, late)
    assert ready_from_pallets.unconfirmed_short_ids(db_cursor) == set()      # logged, in a savepoint
    assert [listed(client, shop)[o]['shortage_lb'] for o in (early, late)] == [100, 0]   # the page still answers
