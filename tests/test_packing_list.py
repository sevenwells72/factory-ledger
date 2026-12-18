"""Packing list made from the pallet entry (packing_list.py; B13), LOCAL test database only."""
from pathlib import Path

import pytest

import main
import packing_list
from tests.test_actor_attribution import client, actors  # noqa: F401  (fixtures)
from tests.test_pallet_entry import add, confirm, key, make_order, on, order, remove  # noqa: F401
from tests.test_ready_check import ship
from tests.test_ship_tickets import shipping, storage  # noqa: F401
from tests.test_trusted_browsers import migrated, people  # noqa: F401
from tests.test_write_tickets import headers  # noqa: F401

pytestmark = pytest.mark.db
TODAY = main.get_plant_now().date().isoformat()


def built(db_cursor, order):
    return packing_list.build(db_cursor, order['id'])


def columns(result):
    return [(r['product_id'], r['ordered'], r['shipped']) for r in result['rows']]


def pallets(result, which='pallets'):
    return [(p['pallet_number'], p['label_date'], p['count']) for p in result[which]]


def slip(client, order, key):
    r = client.get(f"/sales/orders/{order['id']}/packing-slip", headers={'X-API-Key': key})
    assert r.status_code == 200, r.text[:300]
    assert r.headers['content-type'] == 'application/pdf' and r.content.startswith(b'%PDF')
    return r


def test_the_slip_stays_as_it_was_without_pallet_entry_or_without_pallets(client, db_cursor, people, shipping, key):
    order = make_order(client, db_cursor, shipping, key)
    assert built(db_cursor, order) is None                       # migration 125 is not applied
    slip(client, order, key)
    db_cursor.execute((Path(__file__).resolve().parents[1] / 'migrations/125_order_pallets.sql').read_text())
    assert built(db_cursor, order) is None                       # switched on, no pallet line
    line = add(client, order, 2).json()['pallets'][0]['lines'][0]['id']
    assert built(db_cursor, order) is not None
    assert remove(client, order, line).status_code == 201
    assert built(db_cursor, order) is None                       # a line taken out as wrong is not a pallet line
    slip(client, order, key)


def test_ordered_and_shipped_per_product_and_the_pallets_under_them(client, db_cursor, on, shipping, key):
    order = make_order(client, db_cursor, shipping, key, bulk_lb=100)
    add(client, order, 3)
    add(client, order, 1, pallet_number=2, label_date=None, no_label_date=True)
    add(client, order, 40.5, pallet_number=2, product_id=order['bulk'])
    result = built(db_cursor, order)
    assert result['after_shipment'] is False and result['status'] == 'short' and result['notes'] == []
    # Granola by the case, the pallet charge (its count in both columns) and coconut by the pound, which is short.
    assert columns(result) == [(order['food'], '4 cases (100 lb)', '4 cases (100 lb)'), (order['pallet'], '3', '3'),
                               (order['bulk'], '100 lb', '40.5 lb')]
    assert pallets(result) == [(1, TODAY, '3 cases'), (2, 'No date on label', '1 case'), (2, TODAY, '40.5 lb')]
    assert result['pallets_left'] == []
    assert all(set(r) == {'product_id', 'product', 'ordered', 'shipped'} for r in result['rows'])   # no lot comes from a pallet
    slip(client, order, key)


def test_a_short_order_shows_both_numbers_and_who_confirmed_it(client, db_cursor, on, order, key):
    add(client, order, 3)
    result = built(db_cursor, order)
    assert columns(result)[0] == (order['food'], '4 cases (100 lb)', '3 cases (75 lb)') and result['notes'] == []
    assert confirm(client, order, note='Customer agreed').status_code == 201
    assert built(db_cursor, order)['notes'] == [f'Going out short, confirmed by Arturo on {TODAY}']
    slip(client, order, key)
    # Another pallet makes the confirmation old: the line goes away.
    add(client, order, 1, pallet_number=2)
    result = built(db_cursor, order)
    assert result['notes'] == [] and result['status'] == 'matches'


def test_more_on_the_pallets_than_ordered_prints_with_a_warning(client, db_cursor, on, order, key):
    add(client, order, 5)
    result = built(db_cursor, order)
    assert columns(result)[0] == (order['food'], '4 cases (100 lb)', '5 cases (125 lb)')
    assert result['notes'] == ['The pallets hold more than the order. Correct the pallet entry before shipping.']
    slip(client, order, key)


def test_a_product_on_a_pallet_and_no_longer_on_the_order_still_shows(client, db_cursor, on, shipping, key):
    order = make_order(client, db_cursor, shipping, key, bulk_lb=100)
    add(client, order, 4)
    add(client, order, 60, pallet_number=2, product_id=order['bulk'])
    db_cursor.execute("UPDATE sales_order_lines SET line_status='cancelled' WHERE sales_order_id=%s AND product_id=%s", (order['id'], order['bulk']))
    result = built(db_cursor, order)
    assert columns(result)[-1] == (order['bulk'], 'Not on the order', '60 lb') and result['status'] == 'over'
    slip(client, order, key)


def test_after_a_shipment_shipped_is_what_really_left(client, db_cursor, on, shipping, key):
    order = make_order(client, db_cursor, shipping, key)                      # 4 cases
    add(client, order, 2)
    add(client, order, 2, pallet_number=2)
    ship(client, order, shipping, key, 50)                                    # two cases left
    result = built(db_cursor, order)
    assert result['after_shipment'] is True
    # The two cases still on pallet 2 have not left: they are not counted as shipped.
    assert columns(result)[0] == (order['food'], '4 cases (100 lb)', '2 cases (50 lb)')
    assert pallets(result) == [(2, TODAY, '2 cases')] and pallets(result, 'pallets_left') == [(1, TODAY, '2 cases')]
    slip(client, order, key)
    ship(client, order, shipping, key, 50)                                    # the rest left
    result = built(db_cursor, order)
    assert columns(result)[0] == (order['food'], '4 cases (100 lb)', '4 cases (100 lb)')
    assert result['pallets'] == [] and pallets(result, 'pallets_left') == [(1, TODAY, '2 cases'), (2, TODAY, '2 cases')]
    assert result['notes'] == []
    slip(client, order, key)


def test_a_part_of_a_pallet_line_that_left_and_a_short_shipment(client, db_cursor, on, shipping, key):
    order = make_order(client, db_cursor, shipping, key)
    add(client, order, 3)
    assert confirm(client, order).status_code == 201
    ship(client, order, shipping, key, 25)                                    # one of the three cases left
    result = built(db_cursor, order)
    assert columns(result)[0] == (order['food'], '4 cases (100 lb)', '1 case (25 lb)')
    assert pallets(result) == [(1, TODAY, '2 cases')] and pallets(result, 'pallets_left') == [(1, TODAY, '1 case')]
    assert result['notes'] == []                                              # the comparison changed: the confirmation is old
    slip(client, order, key)


def test_quantity_text():
    assert packing_list.quantity_text(100, 25) == '4 cases (100 lb)'
    assert packing_list.quantity_text(25, 25) == '1 case (25 lb)'
    assert packing_list.quantity_text(30, 25) == '1.2 cases (30 lb)'          # never rounded to a whole case
    assert packing_list.quantity_text(0, 25) == '0 cases (0 lb)'
    assert packing_list.quantity_text('40.50', None) == '40.5 lb'
