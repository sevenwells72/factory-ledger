"""B48: warn when the customer already has an order with the same products around the same date wanted."""
import pytest

from tests.test_actor_attribution import actors, client  # noqa: F401
from tests.test_office_tickets import document_body
from tests.test_order_tickets import catalog, commit, create_body, create_order, office, prepare  # noqa: F401

pytestmark = pytest.mark.db


def body(catalog, day, products=('food',), cases=2, **over):
    lines = [{'product_id': catalog['products'][p], 'quantity_lb': 40 * cases} if p == 'bulk' else
             {'product_id': catalog['products'][p], 'quantity': 1, 'unit': 'each'} if p == 'pallet' else
             {'product_id': catalog['products'][p], 'quantity': cases, 'unit': 'cases'} for p in products]
    return {'customer_id': catalog['customer'], 'customer_po': None, 'requested_ship_date': day, 'lines': lines, **over}


def order(client, *args, key=None, **over):
    prepared = prepare(client, '/sales/orders/prepare', body(*args, **over), key)
    r = commit(client, prepared, key, acknowledged_warnings=[w['code'] for w in prepared['warnings'] if w['requires_ack']])
    assert r.status_code == 200, r.text
    return r.json()


def warning(client, *args, key=None, **over):
    prepared = prepare(client, '/sales/orders/prepare', body(*args, **over), key)
    found = [w for w in prepared['warnings'] if w['code'] == 'SIMILAR_ORDER']
    return found[0] if found else None


def test_same_products_around_the_same_date_warn_and_can_still_be_saved(client, catalog, actors):
    key = office(actors)
    first = order(client, catalog, '2027-03-10', customer_po='PO 88', key=key)
    prepared = prepare(client, '/sales/orders/prepare', body(catalog, '2027-03-12', cases=9), key)
    [found] = [w for w in prepared['warnings'] if w['code'] == 'SIMILAR_ORDER']
    assert found['requires_ack'] is True
    assert found['refs'] == {'existing_orders': [{'order_id': first['order_id'], 'order_number': first['order_number']}]}
    assert f"{first['order_number']} (wanted 2027-03-10, PO PO 88)" in found['message']
    assert f"{first['order_number']} (fecha pedida 2027-03-10, PO PO 88)" in found['message_es']
    refused = commit(client, prepared, key)
    assert refused.status_code == 409 and refused.json()['detail']['missing'] == ['SIMILAR_ORDER']
    assert commit(client, prepared, key, acknowledged_warnings=['SIMILAR_ORDER']).status_code == 200


@pytest.mark.parametrize('day,warns', [('2027-03-06', False), ('2027-03-07', True), ('2027-03-10', True),
                                       ('2027-03-13', True), ('2027-03-14', False), (None, False)])
def test_around_means_three_days_either_way(client, catalog, day, warns):
    order(client, catalog, '2027-03-10')
    assert bool(warning(client, catalog, day, cases=7)) is warns


@pytest.mark.parametrize('first,second,warns', [
    (('food', 'bulk'), ('food',), True),          # one order's products are all on the other, either way round
    (('food',), ('food', 'bulk'), True),
    (('food',), ('bulk',), False),
    (('food', 'pallet'), ('bulk', 'pallet'), False),     # a pallet charge is not a product
    (('pallet',), ('pallet',), False),
])
def test_same_products_ignore_quantities_and_services(client, catalog, first, second, warns):
    order(client, catalog, '2027-03-10', first)
    assert bool(warning(client, catalog, '2027-03-10', second, cases=5)) is warns


def test_cancelled_orders_lines_and_other_customers_do_not_warn(client, catalog, db_cursor):
    first = order(client, catalog, '2027-03-10')
    db_cursor.execute("INSERT INTO customers(name,active) VALUES (%s,true) RETURNING id", ('Other ' + catalog['suffix'],))
    other = db_cursor.fetchone()['id']
    assert warning(client, catalog, '2027-03-10', cases=5, customer_id=other) is None
    db_cursor.execute("UPDATE sales_orders SET state='closed', state_reason='shipped_recorded' WHERE id=%s", (first['order_id'],))
    assert 'already closed' in warning(client, catalog, '2027-03-10', cases=5)['message']
    db_cursor.execute("UPDATE sales_orders SET state='cancelled', state_reason='duplicate', status='cancelled' WHERE id=%s", (first['order_id'],))
    assert warning(client, catalog, '2027-03-10', cases=5) is None
    db_cursor.execute("UPDATE sales_orders SET state='open', state_reason=NULL, status='confirmed' WHERE id=%s", (first['order_id'],))
    db_cursor.execute("UPDATE sales_order_lines SET line_status='cancelled' WHERE sales_order_id=%s", (first['order_id'],))
    assert warning(client, catalog, '2027-03-10', cases=5) is None


def test_an_order_another_warning_already_names_is_not_named_twice(client, catalog):
    order(client, catalog, '2027-03-10', customer_po='PO-1')
    same_po = prepare(client, '/sales/orders/prepare', body(catalog, '2027-03-10', cases=5, customer_po='PO-1'))
    assert [w['code'] for w in same_po['warnings']] == ['DUPLICATE_CUSTOMER_PO']
    same_lines = prepare(client, '/sales/orders/prepare', body(catalog, '2027-03-10', customer_po='PO-2'))
    assert [w['code'] for w in same_lines['warnings']] == ['POSSIBLE_DUPLICATE']


def test_many_similar_orders_name_the_nearest_three(client, catalog):
    numbers = [order(client, catalog, f'2027-03-{day}', cases=day)['order_number'] for day in (13, 12, 11, 10)]
    text = warning(client, catalog, '2027-03-10', cases=3)['message']
    assert 'and 1 more' in text and numbers[0] not in text and text.index(numbers[3]) < text.index(numbers[2])


def test_an_uploaded_customer_po_warns_too(client, catalog, actors, db_cursor):
    key = office(actors)
    first = order(client, catalog, '2027-03-10', key=key)
    upload = document_body(db_cursor, catalog, customer_po='PO-NEW', requested_ship_date='2027-03-11')
    prepared = prepare(client, '/sales/orders/extract/approve/prepare', upload, key)
    [found] = [w for w in prepared['warnings'] if w['requires_ack']]
    assert found['code'] == 'SIMILAR_ORDER' and first['order_number'] in found['message']
    assert commit(client, prepared, key).status_code == 409
    assert commit(client, prepared, key, acknowledged_warnings=['SIMILAR_ORDER']).status_code == 200
