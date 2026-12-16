"""B49/B50: one search over customer, product, order number and customer PO, with product and date filters."""
from datetime import date

import pytest

from tests.test_sales_order_state_model import client  # noqa: F401
from tests.test_actor_attribution import actors  # noqa: F401

pytestmark = pytest.mark.db


@pytest.fixture
def orders(db_cursor):
    """Five orders, two customers (one with two aliases), three products."""
    cur, ids = db_cursor, {}

    def one(sql, *args):
        cur.execute(sql, args)
        return cur.fetchone()['id']
    acme = one("INSERT INTO customers(name) VALUES ('Zephyr Bakery QX') RETURNING id")
    other = one("INSERT INTO customers(name) VALUES ('Quill Market QX') RETURNING id")
    for alias in ('ZB Foods QX', 'Zeph QX'):
        cur.execute('INSERT INTO customer_aliases(customer_id,alias) VALUES (%s,%s)', (acme, alias))
    honey = one("INSERT INTO products(name,type,odoo_code,case_size_lb) VALUES ('Honey Nut QX 25 LB','finished','QX-100',25) RETURNING id")
    cocoa = one("INSERT INTO products(name,type,odoo_code,case_size_lb) VALUES ('Cocoa Crunch QX 10 LB','finished','QX-200',10) RETURNING id")

    def order(name, customer, wanted, po, lines, state='open'):
        status = {'open': 'confirmed', 'closed': 'shipped', 'cancelled': 'cancelled'}[state]
        ids[name] = one("""INSERT INTO sales_orders(order_number,customer_id,requested_ship_date,status,customer_po,state,state_reason)
                           VALUES (%s,%s,%s,%s,%s,%s,%s) RETURNING id""",
                        f'SO-QX-{name}', customer, wanted, status, po, state,
                        {'open': None, 'closed': 'shipped_recorded', 'cancelled': 'duplicate'}[state])
        for product, lb, line_status in lines:
            cur.execute("INSERT INTO sales_order_lines(sales_order_id,product_id,quantity_lb,line_status) VALUES (%s,%s,%s,%s)",
                        (ids[name], product, lb, line_status))
    order('A1', acme, date(2027, 1, 5), 'PO_77%x', [(honey, 100, 'pending')])
    order('A2', acme, date(2027, 1, 9), None, [(cocoa, 50, 'pending'), (honey, 25, 'cancelled')])
    order('Q1', other, date(2027, 1, 7), '4471', [(honey, 75, 'pending')])
    order('OLD', acme, date(2026, 1, 2), '4471-B', [(honey, 30, 'fulfilled')], 'closed')
    order('CXL', other, None, None, [(cocoa, 30, 'cancelled')], 'cancelled')
    return ids


def found(client, orders, **params):
    r = client.get('/sales/orders', params={'limit': 200, **params})
    assert r.status_code == 200, r.text
    back = {v: k for k, v in orders.items()}
    return [back[o['order_id']] for o in r.json()['orders'] if o['order_id'] in back]


@pytest.mark.parametrize('text,expected', [
    ('zephyr', ['A1', 'A2', 'OLD']),                      # customer, closed orders included, open first
    ('zb foods', ['A1', 'A2', 'OLD']),                    # an alias
    ('honey qx', ['A1', 'Q1', 'OLD']),                    # product; a cancelled line does not count
    ('zephyr cocoa', ['A2']),                             # customer and product together
    ('QX-200 zeph', ['A2']),                              # product code
    ('so-qx-q1', ['Q1']),                                 # full order number
    ('PO 4471', ['Q1', 'OLD']),                           # customer PO, shipped orders too
    ('#4471', ['Q1', 'OLD']),
    ('77%', ['A1']), ('po_77', ['A1']),                   # % and _ are only characters
    ('qx%zephyr', []),
])
def test_one_search_over_customer_product_number_and_po(client, orders, text, expected):
    assert found(client, orders, search=text) == expected


def test_the_short_number_and_the_whole_order_name_find_that_order(client, orders):
    n = orders['Q1']
    for text in (f'order {n}', f'Order #{n}', f'pedido {n}', f'Quill Market QX, Jan 7, order {n}'):
        assert found(client, orders, search=text) == ['Q1'], text
    assert 'Q1' in found(client, orders, search=str(n))


def test_a_customer_po_that_reads_like_a_short_number_is_still_found(client, orders, db_cursor):
    db_cursor.execute("UPDATE sales_orders SET customer_po=%s WHERE id=%s", (f"Order {orders['Q1']}", orders['A2']))
    assert found(client, orders, search=f"PO Order {orders['Q1']}") == ['Q1', 'A2']
    assert found(client, orders, search=f"Order {orders['Q1']}", date_from='2027-01-08') == ['A2']      # filters still narrow


def test_product_and_date_filters_narrow_with_and_without_a_search(client, orders):
    assert found(client, orders, product='honey 25', state='open') == ['A1', 'Q1']
    assert found(client, orders, product='cocoa 25') == []                        # all words on one product
    assert found(client, orders, date_from='2027-01-06', date_to='2027-01-09') == ['Q1', 'A2']
    assert found(client, orders, search='zephyr', date_from='2027-01-06') == ['A2']
    assert found(client, orders, date_from='2027-01-07', date_to='2027-01-07') == ['Q1']
    assert client.get('/sales/orders', params={'date_from': 'soon'}).status_code == 422


def test_totals_are_not_doubled_by_customer_aliases_and_the_old_customer_filter_still_works(client, orders):
    rows = {o['order_id']: o for o in client.get('/sales/orders', params={'limit': 200, 'customer': 'zeph qx'}).json()['orders']}
    assert rows[orders['A1']]['total_lb'] == 100 and rows[orders['A1']]['total_units'] == 4
    assert rows[orders['A1']]['line_count'] == 1
    assert found(client, orders, customer='zephyr', state='open') == ['A1', 'A2']


def test_without_a_search_the_order_stays_by_date_wanted(client, orders):
    listed = found(client, orders, customer='QX')
    assert listed == ['OLD', 'A1', 'Q1', 'A2', 'CXL']
