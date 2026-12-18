"""Packing list made from the pallet entry (packing_list.py; B13), LOCAL test database only."""
import io
from datetime import timedelta
from pathlib import Path

import pypdf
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


def text(response):
    """The words printed on the slip, one string."""
    return ' '.join(' '.join(page.extract_text() for page in pypdf.PdfReader(io.BytesIO(response.content)).pages).split())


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


def test_a_case_count_uses_the_case_weight_saved_then_not_the_product_of_today(client, db_cursor, on, shipping, key):
    order = make_order(client, db_cursor, shipping, key)                      # four 25 lb cases
    add(client, order, 4)
    db_cursor.execute('UPDATE products SET case_size_lb=50 WHERE id=%s', (order['food'],))
    result = built(db_cursor, order)
    assert columns(result)[0] == (order['food'], '4 cases (100 lb)', '4 cases (100 lb)') and pallets(result) == [(1, TODAY, '4 cases')]
    assert '4 cases (100 lb) 4 cases (100 lb)' in text(slip(client, order, key))
    ship(client, order, shipping, key, 50)                                    # two of the 25 lb cases left
    result = built(db_cursor, order)
    assert columns(result)[0] == (order['food'], '4 cases (100 lb)', '2 cases (50 lb)')
    assert pallets(result) == [(1, TODAY, '2 cases')] and pallets(result, 'pallets_left') == [(1, TODAY, '2 cases')]
    assert '4 cases (100 lb) 2 cases (50 lb)' in text(slip(client, order, key))


def test_pounds_only_where_no_one_case_weight_holds(client, db_cursor, on, shipping, key):
    order = make_order(client, db_cursor, shipping, key)
    add(client, order, 1)                                                     # one 25 lb case
    db_cursor.execute('UPDATE products SET case_size_lb=50 WHERE id=%s', (order['food'],))
    assert add(client, order, 1, pallet_number=2).status_code == 201          # one 50 lb case
    result = built(db_cursor, order)
    assert columns(result)[0] == (order['food'], '4 cases (100 lb)', '75 lb')
    assert pallets(result) == [(1, TODAY, '1 case'), (2, TODAY, '1 case')]
    # A line ordered by the pound has no case count of its own.
    db_cursor.execute("UPDATE sales_order_lines SET ordered_unit='lb', ordered_quantity=quantity_lb WHERE id=%s", (order['line']['id'],))
    assert columns(built(db_cursor, order))[0][1] == '100 lb'


def test_the_printed_slip_with_pallets(client, db_cursor, on, shipping, key):
    order = make_order(client, db_cursor, shipping, key, bulk_lb=100)
    label = (main.get_plant_now().date() - timedelta(days=3)).isoformat()
    add(client, order, 3, label_date=label)
    add(client, order, 40.5, pallet_number=2, product_id=order['bulk'], label_date=None, no_label_date=True)
    assert confirm(client, order).status_code == 201
    printed = text(slip(client, order, key))
    assert 'DATE ACTIVITY LOT # ORDERED SHIPPED' in printed and ' QTY' not in printed
    assert '4 cases (100 lb) 3 cases (75 lb)' in printed and '100 lb 40.5 lb' in printed
    assert f'Going out short, confirmed by Arturo on {TODAY}' in printed
    block = printed.index('PALLET PRODUCT DATE ON LABEL COUNT')
    assert printed.index('PALLETS') < block and '3 cases' in printed[block:] and 'No date on label 40.5 lb' in printed[block:]
    # The date read from the label is printed once, in the pallet block, never among the lots.
    assert printed.count(label) == 1 and printed.index(label) > block
    db_cursor.execute('SELECT lot_code FROM lots WHERE product_id=%s', (order['food'],))
    assert all(lot['lot_code'] in printed[:block] for lot in db_cursor.fetchall())
    ship(client, order, shipping, key, 50)
    after = text(slip(client, order, key))
    assert '4 cases (100 lb) 2 cases (50 lb)' in after and '100 lb 0 lb' in after
    assert 'PALLETS STILL ON THE FLOOR, NOT SHIPPED YET' in after and 'PALLETS THAT LEFT WITH A SHIPMENT' in after
    assert after.count(label) == 2 and after.index(label) > after.index('PALLETS STILL ON THE FLOOR')


def test_the_printed_slip_without_pallet_lines_is_the_old_one(client, db_cursor, on, shipping, key):
    order = make_order(client, db_cursor, shipping, key)
    before = text(slip(client, order, key))
    db_cursor.execute('SELECT lot_code FROM lots WHERE product_id=%s', (order['food'],))
    [lot] = db_cursor.fetchall()
    for printed in [before]:
        assert 'DATE ACTIVITY LOT # QTY' in printed and f"{lot['lot_code']} 100 lb \u00b7 4 units" in printed
        assert not any(word in printed for word in ('ORDERED', 'SHIPPED', 'PALLETS', 'cases'))
    ship(client, order, shipping, key, 50)
    shipped = text(slip(client, order, key))
    assert 'DATE ACTIVITY LOT # QTY' in shipped and f"{lot['lot_code']} 50 lb \u00b7 2 units" in shipped
    assert not any(word in shipped for word in ('ORDERED', 'SHIPPED', 'PALLETS', 'cases'))


def test_an_older_line_with_no_saved_case_weight_never_takes_the_product_of_today(client, db_cursor, on, shipping, key):
    order = make_order(client, db_cursor, shipping, key)                      # 100 lb as four 25 lb cases
    add(client, order, 4)
    db_cursor.execute('UPDATE sales_order_lines SET ordered_case_weight_lb=NULL WHERE id=%s', (order['line']['id'],))
    db_cursor.execute('UPDATE products SET case_size_lb=50 WHERE id=%s', (order['food'],))
    # The line still says four cases itself: that count prints, with the pounds beside it.
    assert columns(built(db_cursor, order))[0] == (order['food'], '4 cases (100 lb)', '4 cases (100 lb)')
    # No count of cases on the line at all: pounds only, never "2 cases".
    db_cursor.execute('UPDATE sales_order_lines SET ordered_quantity=NULL, ordered_unit=NULL WHERE id=%s', (order['line']['id'],))
    assert columns(built(db_cursor, order))[0] == (order['food'], '100 lb', '4 cases (100 lb)')
    printed = text(slip(client, order, key))
    assert '100 lb 4 cases (100 lb)' in printed and '2 cases' not in printed
    ship(client, order, shipping, key, 50)
    result = built(db_cursor, order)
    assert columns(result)[0] == (order['food'], '100 lb', '50 lb')
    assert pallets(result) == [(1, TODAY, '2 cases')] and pallets(result, 'pallets_left') == [(1, TODAY, '2 cases')]


def test_forty_shipped_lots_of_one_product_print_over_the_pages(client, db_cursor, on, shipping, key):
    order = make_order(client, db_cursor, shipping, key)
    add(client, order, 4)
    ship(client, order, shipping, key, 50)
    # The same shipment took from 39 more lots, each with a supplier reference (rows written straight into the test database).
    db_cursor.execute('SELECT transaction_id FROM sales_order_shipments WHERE sales_order_line_id=%s', (order['line']['id'],))
    shipment = db_cursor.fetchone()['transaction_id']
    codes = [shipping['lot_code']]
    for n in range(39):
        codes.append(f"B13-{shipping['suffix'].upper()}-{n:02d}")
        db_cursor.execute('INSERT INTO lots(product_id, lot_code, supplier_lot_code) VALUES (%s,%s,%s) RETURNING id',
                          (order['food'], codes[-1], f'SUP-{n:02d}'))
        db_cursor.execute('INSERT INTO transaction_lines(transaction_id, product_id, lot_id, quantity_lb) VALUES (%s,%s,%s,-1)',
                          (shipment, order['food'], db_cursor.fetchone()['id']))
    response = slip(client, order, key)                                       # 200, not a layout error
    printed = text(response)
    assert len(pypdf.PdfReader(io.BytesIO(response.content)).pages) > 1
    assert all(lot in printed for lot in codes) and printed.count('(Supplier: SUP-') == 39
    # The product and its two quantities are printed once, on the first of its rows.
    assert printed.count('4 cases (100 lb)') == 1 and '3.56 cases (89 lb)' in printed


def test_a_case_that_left_from_a_line_removed_later_stays_in_the_shipped_block(client, db_cursor, on, shipping, key):
    order = make_order(client, db_cursor, shipping, key, cases=5)
    old = (main.get_plant_now().date() - timedelta(days=5)).isoformat()
    first = add(client, order, 3, label_date=old).json()                      # pallet 1: 3 cases, a label date that turns out wrong
    add(client, order, 2, pallet_number=2)                                    # pallet 2: 2 cases
    ship(client, order, shipping, key, 25)                                    # one case of pallet 1 left
    assert remove(client, order, first['pallets'][0]['lines'][0]['id']).status_code == 201
    add(client, order, 2, pallet_number=1, label_date=None, no_label_date=True)   # its 2 remaining cases, entered again
    result = built(db_cursor, order)
    assert result['after_shipment'] is True and columns(result)[0] == (order['food'], '5 cases (125 lb)', '1 case (25 lb)')
    # On the floor: the two cases entered again and pallet 2. The removed remainder is nowhere.
    assert pallets(result) == [(1, 'No date on label', '2 cases'), (2, TODAY, '2 cases')]
    # The case that left is still in the shipped block, without the label date that was removed as wrong.
    assert pallets(result, 'pallets_left') == [(1, packing_list.REMOVED_LABEL, '1 case')]
    printed = text(slip(client, order, key))
    assert '5 cases (125 lb) 1 case (25 lb)' in printed and old not in printed
    left = printed.index('PALLETS THAT LEFT WITH A SHIPMENT')
    assert printed.index('PALLETS STILL ON THE FLOOR, NOT SHIPPED YET') < left
    assert 'Entry removed, label not verified 1 case' in printed[left:] and '2 cases' not in printed[left:]
    # The shipment is voided: nothing left, the removed line is only a removed line again.
    db_cursor.execute('SELECT transaction_id FROM sales_order_shipments WHERE sales_order_line_id=%s', (order['line']['id'],))
    void = client.post(f"/void/{db_cursor.fetchone()['transaction_id']}", json={'reason': 'TEST wrong truck'}, headers=headers(key))
    assert void.status_code == 200, void.text
    result = built(db_cursor, order)
    assert result['after_shipment'] is False and result['pallets_left'] == []
    assert columns(result)[0] == (order['food'], '5 cases (125 lb)', '4 cases (100 lb)')
    assert pallets(result) == [(1, 'No date on label', '2 cases'), (2, TODAY, '2 cases')]
    printed = text(slip(client, order, key))
    assert 'PALLETS THAT LEFT WITH A SHIPMENT' not in printed and 'Entry removed' not in printed and old not in printed
    assert '5 cases (125 lb) 4 cases (100 lb)' in printed


def test_a_slip_with_only_a_shipped_case_of_a_removed_line_is_still_the_pallet_slip(client, db_cursor, on, shipping, key):
    order = make_order(client, db_cursor, shipping, key)
    first = add(client, order, 3).json()
    ship(client, order, shipping, key, 25)                                    # one case left
    assert remove(client, order, first['pallets'][0]['lines'][0]['id']).status_code == 201   # no other pallet line
    result = built(db_cursor, order)
    assert result is not None and result['pallets'] == [] and columns(result)[0] == (order['food'], '4 cases (100 lb)', '1 case (25 lb)')
    assert pallets(result, 'pallets_left') == [(1, packing_list.REMOVED_LABEL, '1 case')]
    printed = text(slip(client, order, key))
    assert 'ORDERED SHIPPED' in printed and 'PALLETS THAT LEFT WITH A SHIPMENT' in printed and 'Entry removed, label not verified 1 case' in printed
