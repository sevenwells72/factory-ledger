"""Enough stock beside each open order, and the "to make" list (stock_check.py; cards B51, B52)."""
from datetime import timedelta
from uuid import uuid4

import pytest

import stock_check

import main
from tests.test_actor_attribution import actors, client  # noqa: F401
from tests.test_health_v3 import _add_line, _seed_customer, _seed_order
from tests.test_kosher_oats_guard import _lot, _product, world  # noqa: F401
from tests.test_lot_holds import held_world  # noqa: F401
from tests.test_yashan_season import _off_season, seasons_world  # noqa: F401
from tests.test_write_tickets import headers

pytestmark = pytest.mark.db


def day(n):
    return main._factory_today() + timedelta(days=n)


@pytest.fixture
def shop(db_cursor):
    """A 10 lb batch of 6 lb oats and 4 lb honey (and water, not counted), packed in two 5 lb cases."""
    cur, token = db_cursor, uuid4().hex[:8].upper()
    customer, name, seed = _seed_customer(cur)
    p = {'oats': _product(cur, 'rolled', 'ingredient', token), 'honey': _product(cur, 'honey', 'ingredient', token),
         'water': _product(cur, 'water', 'ingredient', token), 'batch': _product(cur, 'b1', 'batch', token)}
    for key, lb, out in (('oats', 6, False), ('honey', 4, False), ('water', 1, True)):
        cur.execute('''INSERT INTO batch_formulas(product_id,ingredient_product_id,quantity_lb,exclude_from_inventory)
                       VALUES (%s,%s,%s,%s)''', (p['batch']['id'], p[key]['id'], lb, out))
    for key in ('bar', 'bag'):
        p[key] = _product(cur, key, 'finished', token, parent_batch_product_id=p['batch']['id'])
    p['chips'] = _product(cur, 'chips', 'finished', token)
    return {'cur': cur, 'customer': customer, 'name': name, 'seed': seed, 'token': token, **p}


def stock(shop, key, lb, code='A'):
    return _lot(shop['cur'], shop[key]['id'], f"SC-{key}-{code}-{shop['token']}".upper(), lb, 1)


def order(shop, key, lb, wanted):
    order_id, number = _seed_order(shop['cur'], shop['customer'], shop['seed'], ship_date=wanted, floor_ready=False)
    return order_id, _add_line(shop['cur'], order_id, shop[key]['id'], lb)


def listed(client, shop):
    response = client.get('/sales/orders', params={'customer': shop['name']}, headers=headers())
    assert response.status_code == 200, response.text
    return {row['order_id']: row for row in response.json()['orders']}


def to_make(client, shop=None, key=None):
    response = client.get('/production/to-make', headers=headers(key))
    assert response.status_code == 200, response.text
    items = response.json()['items']
    if shop is None:
        return items
    names = {v['id']: k for k, v in shop.items() if isinstance(v, dict)}
    return {names[i['product_id']]: i for i in items if i['product_id'] in names}


def test_the_order_wanted_first_gets_the_stock_and_the_list_adds_up_the_rest(client, shop):
    stock(shop, 'bar', 100)
    late, _ = order(shop, 'bar', 80, day(9))
    soon, _ = order(shop, 'bar', 70, day(2))
    undated, _ = order(shop, 'bar', 5, None)
    rows = listed(client, shop)
    assert rows[soon]['shortage_lb'] == 0 and rows[late]['shortage_lb'] == 50 and rows[undated]['shortage_lb'] == 5
    assert [line['shortage_lb'] for line in rows[late]['pallet_lines']] == [50]
    item = to_make(client, shop)['bar']
    assert (item['short_lb'], item['short_cases'], item['owed_lb'], item['on_hand_lb']) == (55, 11, 155, 100)
    assert item['first_date'] == day(9).isoformat()
    assert [(o['order_id'], o['short_lb']) for o in item['orders']] == [(late, 50), (undated, 5)]


def ready(shop, order_id, on=True):
    shop['cur'].execute("""INSERT INTO sales_order_flags(so_number,ready,ready_at,ready_by)
                           SELECT order_number,%s,now(),'Arturo' FROM sales_orders WHERE id=%s
                           ON CONFLICT (so_number) DO UPDATE SET ready=EXCLUDED.ready""", (on, order_id))


def test_cases_of_a_ready_order_are_not_free_stock_for_an_earlier_order(client, shop):
    """Card 06.2 (owner, 2026-12-03): from Ready on, the pallet's cases no longer count for other orders."""
    stock(shop, 'bar', 100)
    soon, _ = order(shop, 'bar', 70, day(1))
    late, _ = order(shop, 'bar', 80, day(9))
    assert [listed(client, shop)[o]['shortage_lb'] for o in (soon, late)] == [0, 50]
    ready(shop, late)
    assert [listed(client, shop)[o]['shortage_lb'] for o in (soon, late)] == [50, 0]
    item = to_make(client, shop)['bar']
    assert (item['short_lb'], item['first_date']) == (50, day(1).isoformat())
    assert [(o['order_id'], o['short_lb']) for o in item['orders']] == [(soon, 50)]
    ready(shop, late, on=False)        # off the pallet again: the date decides
    assert [listed(client, shop)[o]['shortage_lb'] for o in (soon, late)] == [0, 50]


def test_two_ready_orders_go_by_date_and_an_undated_ready_order_keeps_its_pallet(client, shop):
    stock(shop, 'bar', 100)
    plain, _ = order(shop, 'bar', 30, day(1))
    undated, _ = order(shop, 'bar', 40, None)
    dated, _ = order(shop, 'bar', 50, day(8))
    ready(shop, undated)
    ready(shop, dated)
    assert [listed(client, shop)[o]['shortage_lb'] for o in (dated, undated, plain)] == [0, 0, 20]


def test_a_cancelled_ready_order_holds_nothing_back(client, shop):
    stock(shop, 'bar', 100)
    plain, _ = order(shop, 'bar', 100, day(1))
    gone, _ = order(shop, 'bar', 60, day(5))
    ready(shop, gone)
    assert listed(client, shop)[plain]['shortage_lb'] == 60
    shop['cur'].execute("UPDATE sales_orders SET state='cancelled',state_reason='customer_cancelled' WHERE id=%s", (gone,))
    assert listed(client, shop)[plain]['shortage_lb'] == 0


def test_nothing_short_and_closed_or_cancelled_orders_are_not_listed(client, shop):
    stock(shop, 'bar', 100)
    order(shop, 'bar', 100, day(2))
    cur = shop['cur']
    for state, reason in (('closed', 'short_closed'), ('cancelled', 'customer_cancelled')):
        order_id, _ = _seed_order(cur, shop['customer'], shop['seed'], ship_date=day(1), state=state, reason=reason)
        _add_line(cur, order_id, shop['bar']['id'], 500)
    open_id, _ = _seed_order(cur, shop['customer'], shop['seed'], ship_date=day(1))
    _add_line(cur, open_id, shop['bar']['id'], 500, status='cancelled')
    assert 'bar' not in to_make(client, shop)


def test_the_part_that_shipped_no_longer_counts(client, shop):
    order_id, line_id = order(shop, 'bar', 50, day(3))
    lot = stock(shop, 'bar', 20)
    cur = shop['cur']
    cur.execute("INSERT INTO transactions(type,notes) VALUES ('ship','SC') RETURNING id")
    txn = cur.fetchone()['id']
    cur.execute('INSERT INTO transaction_lines(transaction_id,product_id,lot_id,quantity_lb) VALUES (%s,%s,%s,-20)',
                (txn, shop['bar']['id'], lot['id']))
    cur.execute('''INSERT INTO sales_order_shipments(sales_order_line_id,transaction_id,quantity_lb)
                   VALUES (%s,%s,20)''', (line_id, txn))
    item = to_make(client, shop)['bar']
    assert (item['short_lb'], item['owed_lb'], item['on_hand_lb']) == (30, 30, 0)


def test_ingredients_enough_in_whole_batches_after_the_batch_already_made(client, shop):
    stock(shop, 'batch', 4)
    stock(shop, 'oats', 12)
    stock(shop, 'honey', 8)
    order(shop, 'bar', 20, day(3))
    item = to_make(client, shop)['bar']
    assert (item['ingredients'], item['how'], item['batches'], item['missing']) == ('enough', 'make', 2, [])
    assert item['source']['free_lb'] == 4


def test_two_products_never_count_the_same_ingredient_twice(client, shop):
    stock(shop, 'oats', 100)
    stock(shop, 'honey', 5)
    order(shop, 'bag', 12, day(8))
    order(shop, 'bar', 8, day(2))
    items = to_make(client, shop)
    assert list(items) == ['bar', 'bag']                                   # wanted first, listed first
    assert (items['bar']['batches'], items['bar']['ingredients']) == (1, 'enough')
    # The bar's batch leaves 2 lb over, which the bags use; 10 lb more is one batch, with 1 lb honey left of 4.
    assert (items['bag']['batches'], items['bag']['ingredients']) == (1, 'short')
    [missing] = items['bag']['missing']
    assert (missing['product_id'], missing['needed_lb'], missing['short_lb']) == (shop['honey']['id'], 4, 3)
    assert missing['next_delivery'] is None


def test_next_expected_delivery_is_the_earliest_dated_open_order_still_expecting(client, shop):
    cur = shop['cur']
    order(shop, 'bar', 10, day(2))
    order(shop, 'chips', 10, day(2))
    stock(shop, 'honey', 4)
    cur.execute("INSERT INTO suppliers(name) VALUES (%s) RETURNING id", ('Mill ' + shop['token'],))
    supplier = cur.fetchone()['id']
    for key, qty, when, status in (('oats', 500, None, 'open'), ('oats', 300, day(9), 'open'), ('oats', 200, day(4), 'open'),
                                   ('oats', 100, day(1), 'cancelled'), ('chips', 40, None, 'open')):
        cur.execute('''INSERT INTO expected_receipts(product_id,supplier_id,expected_qty,expected_date,reference_number,status)
                       VALUES (%s,%s,%s,%s,%s,%s)''', (shop[key]['id'], supplier, qty, when, f'PO-{qty}', status))
    items = to_make(client, shop)
    [missing] = items['bar']['missing']
    assert missing['next_delivery'] == {'expected_date': day(4).isoformat(), 'expected_lb': 200,
                                        'supplier': 'Mill ' + shop['token'], 'reference_number': 'PO-200', 'oats_kind': None}
    assert (items['chips']['how'], items['chips']['ingredients']) == ('buy', 'buy')
    assert items['chips']['next_delivery']['expected_date'] is None and items['chips']['next_delivery']['expected_lb'] == 40


def test_an_ingredient_sold_on_its_own_is_not_free_for_the_batch(client, shop):
    stock(shop, 'oats', 10)
    stock(shop, 'honey', 100)
    order(shop, 'oats', 7, day(30))
    order(shop, 'bar', 10, day(2))
    [missing] = to_make(client, shop)['bar']['missing']
    assert (missing['product_id'], missing['short_lb']) == (shop['oats']['id'], 3)


def test_a_repacked_item_checks_the_item_it_is_packed_from(client, shop):
    cur = shop['cur']
    shop['small'] = _product(cur, 'small', 'finished', shop['token'], parent_batch_product_id=shop['chips']['id'])
    stock(shop, 'chips', 6)
    order(shop, 'small', 10, day(2))
    item = to_make(client, shop)['small']
    assert (item['how'], item['ingredients'], item['batches']) == ('repack', 'short', None)
    assert [(m['product_id'], m['short_lb']) for m in item['missing']] == [(shop['chips']['id'], 4)]


def test_no_recipe_says_so(client, shop):
    cur = shop['cur']
    shop['odd_batch'] = _product(cur, 'odd', 'batch', shop['token'])
    shop['odd'] = _product(cur, 'odd fg', 'finished', shop['token'], parent_batch_product_id=shop['odd_batch']['id'])
    order(shop, 'odd', 10, day(2))
    item = to_make(client, shop)['odd']
    assert (item['ingredients'], item['batches'], item['missing']) == ('unknown', None, [])


def test_a_batch_inside_a_batch_is_followed_to_its_ingredients(client, shop):
    cur = shop['cur']
    shop['mix'] = _product(cur, 'mix', 'batch', shop['token'])
    cur.execute('INSERT INTO batch_formulas(product_id,ingredient_product_id,quantity_lb) VALUES (%s,%s,10)',
                (shop['mix']['id'], shop['batch']['id']))
    shop['mixed'] = _product(cur, 'mixed', 'finished', shop['token'], parent_batch_product_id=shop['mix']['id'])
    stock(shop, 'honey', 100)
    order(shop, 'mixed', 20, day(2))
    item = to_make(client, shop)['mixed']
    assert (item['batches'], item['ingredients']) == (2, 'short')
    assert [(m['product_id'], m['short_lb']) for m in item['missing']] == [(shop['oats']['id'], 12)]


def _hold(cur, lot_id):
    cur.execute("INSERT INTO transactions(type,notes) VALUES ('make','SC hold') RETURNING id")
    cur.execute("INSERT INTO lot_holds(lot_id,reason_code,transaction_id) VALUES (%s,'KOSHER_OATS_NOT_YASHAN',%s)",
                (lot_id, cur.fetchone()['id']))


def test_a_batch_on_hold_is_not_enough_until_it_is_released(client, shop, held_world, actors):
    cur = shop['cur']
    held = stock(shop, 'bar', 60, 'HELD')
    stock(shop, 'bar', 10)
    order_id, _ = order(shop, 'bar', 50, day(2))
    assert listed(client, shop)[order_id]['shortage_lb'] == 0
    _hold(cur, held['id'])
    assert listed(client, shop)[order_id]['shortage_lb'] == 40
    item = to_make(client, shop)['bar']
    assert (item['short_lb'], item['on_hand_lb'], item['held_lb']) == (40, 10, 60)
    cur.execute('''UPDATE lot_holds SET released_at=clock_timestamp(), release_note='Test release',
                   released_by_actor_id=%s WHERE lot_id=%s''', (actors['owner']['id'], held['id']))
    assert listed(client, shop)[order_id]['shortage_lb'] == 0


def test_yashan_batches_count_only_yashan_oats_in_season(client, seasons_world, actors, db_cursor):
    """Sunshine batch: 5 lb oats and 5 lb sugar. 100 lb Yashan and 100 lb regular oats in stock."""
    customer, name, seed = _seed_customer(db_cursor)
    order_id, _ = _seed_order(db_cursor, customer, seed, ship_date=day(2))
    _add_line(db_cursor, order_id, seasons_world['setton']['id'], 100 + 250)          # 100 lb batch in stock, 25 batches
    item = next(i for i in to_make(client) if i['product_id'] == seasons_world['setton']['id'])
    assert (item['batches'], item['ingredients']) == (25, 'short')
    assert [(m['product_id'], m['short_lb']) for m in item['missing']] == [(seasons_world['oats']['id'], 25)]
    _off_season(client, actors)
    item = next(i for i in to_make(client) if i['product_id'] == seasons_world['setton']['id'])
    assert item['ingredients'] == 'enough'


@pytest.mark.parametrize('role', ['floor', 'office', 'owner'])
def test_named_people_can_read_it(client, actors, role):
    key = actors[role]['key']
    to_make(client, key=key)
    assert client.get('/production/to-make?stock=true', headers=headers(key)).status_code == 200


def test_it_needs_a_key(client):
    for path in ('/production/to-make', '/production/to-make?stock=true'):
        assert client.get(path, headers={'X-API-Key': 'wrong'}).status_code in (401, 403)


def test_what_is_left_of_a_batch_still_to_make_is_not_called_made_and_keeps_its_shortage(client, shop):
    # Nothing in stock: the bar (8 lb) needs one 10 lb batch; the bag (2 lb) fits in what is left of it.
    order(shop, 'bar', 8, day(2))
    order(shop, 'bag', 2, day(8))
    items = to_make(client, shop)
    assert (items['bar']['batches'], items['bar']['ingredients'], items['bar']['leftover_lb']) == (1, 'short', 0)
    bag = items['bag']
    assert (bag['batches'], bag['leftover_lb'], bag['ingredients'], bag['source']['free_lb']) == (0, 2, 'short', 0)
    assert bag['missing'] == items['bar']['missing'] and bag['missing']


def test_a_batch_counts_as_many_pounds_as_make_books(client, shop):
    shop['cur'].execute('UPDATE products SET yield_multiplier=0.8 WHERE id=%s', (shop['batch']['id'],))
    stock(shop, 'oats', 100)
    stock(shop, 'honey', 100)
    order(shop, 'bar', 10, day(2))
    assert to_make(client, shop)['bar']['batches'] == 2


def test_missing_oat_bran_becomes_extra_oats_as_make_does(client, shop):
    cur = shop['cur']
    cur.execute("UPDATE products SET odoo_code='11032' WHERE id=%s", (shop['oats']['id'],))
    cur.execute("UPDATE products SET odoo_code='11031' WHERE id=%s", (shop['honey']['id'],))
    stock(shop, 'oats', 9)
    stock(shop, 'honey', 1)
    order(shop, 'bar', 10, day(2))
    item = to_make(client, shop)['bar']
    assert (item['ingredients'], item['batches']) == ('enough', 1)
    order(shop, 'bar', 10, day(3))
    [missing] = to_make(client, shop)['bar']['missing']
    assert (missing['product_id'], missing['short_lb']) == (shop['oats']['id'], 10)


def test_yashan_batches_show_a_delivery_that_can_help():
    rows = {7: [{'oats_kind': 'regular', 'n': 1}, {'oats_kind': None, 'n': 2}, {'oats_kind': 'yoshon', 'n': 3}], 8: [{'oats_kind': 'regular', 'n': 4}]}
    assert stock_check._next(rows, 7)['n'] == 1 and stock_check._next(rows, 7, 'extra_kosher')['n'] == 3
    assert stock_check._next(rows, 8, 'extra_kosher') is None and stock_check._next(rows, 9) is None


def test_a_batch_used_twice_inside_one_product_shows_its_shortage_once(client, shop):
    # The outer batch takes 4 lb of the batch itself and 5 lb of a mix that is half the same batch:
    # one 10 lb batch covers both, so it lacks one batch's oats (6 lb), not two.
    cur, token = shop['cur'], shop['token']
    mix, outer = _product(cur, 'mix', 'batch', token), _product(cur, 'outer', 'batch', token)
    cur.execute('UPDATE products SET default_batch_lb=10 WHERE id=ANY(%s)', ([mix['id'], outer['id']],))
    for batch, item, lb in ((mix, shop['batch'], 5), (mix, shop['honey'], 5), (outer, shop['batch'], 4), (outer, mix, 6)):
        cur.execute('INSERT INTO batch_formulas(product_id,ingredient_product_id,quantity_lb,exclude_from_inventory) VALUES (%s,%s,%s,false)',
                    (batch['id'], item['id'], lb))
    bar = _product(cur, 'outerbar', 'finished', token, parent_batch_product_id=outer['id'])
    stock(shop, 'honey', 100)
    order_id, _ = _seed_order(cur, shop['customer'], shop['seed'], ship_date=day(2))
    _add_line(cur, order_id, bar['id'], 10)
    item = next(i for i in to_make(client) if i['product_id'] == bar['id'])
    assert [(m['product_id'], m['short_lb']) for m in item['missing']] == [(shop['oats']['id'], 6)]


@pytest.mark.parametrize('granola,other_lb,short', [(True, 100, None), (True, 1, 3), (False, 100, 4)])
def test_the_other_coconut_counts_for_granola_only(client, shop, granola, other_lb, short):
    cur = shop['cur']
    cur.execute("UPDATE products SET odoo_code='11013' WHERE id=%s", (shop['honey']['id'],))
    cur.execute("UPDATE products SET odoo_code='11014' WHERE id=%s", (shop['water']['id'],))
    cur.execute('DELETE FROM batch_formulas WHERE product_id=%s AND ingredient_product_id=%s', (shop['batch']['id'], shop['water']['id']))
    if granola:
        cur.execute("UPDATE products SET name='Granola '||name WHERE id=%s", (shop['batch']['id'],))
    stock(shop, 'oats', 100)
    stock(shop, 'water', other_lb)
    order(shop, 'bar', 10, day(2))
    item = to_make(client, shop)['bar']
    assert [(m['product_id'], m['short_lb']) for m in item['missing']] == ([(shop['honey']['id'], short)] if short else [])


def test_the_coconut_split_comes_after_a_mix_inside_the_granola_took_its_share(client, shop):
    cur, token = shop['cur'], shop['token']
    cur.execute("UPDATE products SET odoo_code='11013' WHERE id=%s", (shop['honey']['id'],))
    cur.execute("UPDATE products SET odoo_code='11014' WHERE id=%s", (shop['water']['id'],))
    outer = _product(cur, 'Granola outer', 'batch', token)
    cur.execute('UPDATE products SET default_batch_lb=14 WHERE id=%s', (outer['id'],))
    for item, lb in ((shop['honey'], 4), (shop['batch'], 10)):          # the mix takes 4 lb of the same coconut
        cur.execute('INSERT INTO batch_formulas(product_id,ingredient_product_id,quantity_lb,exclude_from_inventory) VALUES (%s,%s,%s,false)',
                    (outer['id'], item['id'], lb))
    bar = _product(cur, 'outerbar', 'finished', token, parent_batch_product_id=outer['id'])
    stock(shop, 'oats', 6)
    stock(shop, 'honey', 4)
    stock(shop, 'water', 4)
    order_id, _ = _seed_order(cur, shop['customer'], shop['seed'], ship_date=day(2))
    _add_line(cur, order_id, bar['id'], 14)
    item = next(i for i in to_make(client) if i['product_id'] == bar['id'])
    assert (item['ingredients'], item['missing']) == ('enough', [])


def test_stock_uses_the_same_shortages_and_includes_unconfigured_stock(client, shop):
    stock(shop, 'batch', 20)
    stock(shop, 'bar', 10)
    stock(shop, 'chips', 80)
    stock(shop, 'oats', 400)
    order(shop, 'bar', 45, day(2))
    order(shop, 'bag', 30, day(3))
    response = client.get('/production/to-make?stock=true', headers=headers())
    assert response.status_code == 200, response.text
    result = response.json()
    assert result['today'] == main._factory_today().isoformat()
    assert 'overdue' not in result  # One source: the sales board.
    assert result['items'] == to_make(client)
    catalog = {row['product_id']: row for row in result['catalog']}
    assert {shop[k]['id'] for k in ('bar', 'batch', 'chips', 'oats')} <= catalog.keys()
    assert catalog[shop['bar']['id']]['packable_lb'] == 20
    assert catalog[shop['bag']['id']]['packable_lb'] == 0
    assert catalog[shop['chips']['id']]['lots'][0]['lb'] == 80
    assert all(row['kind'] in ('finished', 'ingredient', 'batch') for row in catalog.values())


def test_stock_use_counts_only_effective_make_and_pack_inputs(client, shop):
    from tests.test_void_semantics import _insert_txn

    lot = stock(shop, 'oats', 150)
    pid = shop['oats']['id']
    for kind, amount in [('make', 15), ('pack', 9), ('adjust', 4), ('make', 22)]:
        tx = _insert_txn(shop['cur'], kind, [(pid, lot['id'], -amount)])
    main.void_transaction(tx, main.VoidRequest(reason='test stock use'), True)
    result = client.get('/production/to-make?stock=true', headers=headers()).json()
    item = next(row for row in result['catalog'] if row['product_id'] == pid)
    assert item['used_lb'] == 24
    assert item['on_hand_lb'] == 122


@pytest.mark.parametrize('repack', [False, True])
def test_stock_shows_every_outstanding_delivery_without_changing_the_next_one(client, shop, repack):
    cur = shop['cur']
    if repack:
        shop['small'] = _product(cur, 'small', 'finished', shop['token'], parent_batch_product_id=shop['chips']['id'])
    order(shop, 'small' if repack else 'chips', 10, day(2))
    supplier_name = 'Mill ' + shop['token']
    cur.execute("INSERT INTO suppliers(name) VALUES (%s) RETURNING id", (supplier_name,))
    supplier = cur.fetchone()['id']
    for key, ref, qty, when, status in (
            ('chips', '0004', 1, day(-5), 'cancelled'), ('chips', '0005', 2, day(-4), 'closed'),
            ('chips', '0006', 3.4567, day(-1), 'open'), ('chips', '0007', 2.0001, day(4), 'open'),
            ('chips', '0008', 2, None, 'open'), ('oats', '0009', 4.5678, None, 'open')):
        cur.execute("""INSERT INTO expected_receipts(product_id,supplier_id,expected_qty,expected_date,reference_number,status)
                       VALUES (%s,%s,%s,%s,%s,%s)""", (shop[key]['id'], supplier, qty, when, ref, status))
    result = client.get('/production/to-make?stock=true', headers=headers()).json()
    assert result['items'] == to_make(client)
    [item] = result['items']
    source = item['missing'][0] if repack else item
    assert source['next_delivery'] == {'reference_number': '0006', 'expected_date': day(-1).isoformat(),
                                       'expected_lb': 3.46, 'supplier': supplier_name, 'oats_kind': None}
    catalog = {p['product_id']: p['deliveries'] for p in result['catalog']}
    assert [(d['reference_number'], d['expected_date'], d['outstanding_lb']) for d in catalog[shop['chips']['id']]] == [
        ('0006', day(-1).isoformat(), 3.4567), ('0007', day(4).isoformat(), 2.0001), ('0008', None, 2)]
    [oats] = catalog[shop['oats']['id']]
    assert (oats['expected_lb'], oats['outstanding_lb'], oats['supplier']) == (4.57, 4.5678, supplier_name)
    assert catalog[shop['honey']['id']] == []


def test_stock_includes_every_open_order_for_a_packaging_shortage(client, shop):
    cur = shop['cur']
    sleeve = shop['sleeve'] = _product(cur, 'foilsleeve', 'packaging', shop['token'])
    order(shop, 'sleeve', 87, day(3))
    cur.execute("INSERT INTO suppliers(name) VALUES (%s) RETURNING id", ('Luma Wrap ' + shop['token'],))
    supplier = cur.fetchone()['id']
    for ref, quantity, when in [('FX-R7', 7.875, day(6)), ('FX-V4', 18.25, None)]:
        cur.execute("""INSERT INTO expected_receipts(product_id,supplier_id,expected_qty,expected_date,reference_number,status)
                       VALUES (%s,%s,%s,%s,%s,'open')""", (sleeve['id'], supplier, quantity, when, ref))
    [ordinary] = to_make(client)
    result = client.get('/production/to-make?stock=true', headers=headers()).json()
    assert sleeve['id'] not in {p['product_id'] for p in result['catalog']}
    [row] = result['items']
    incoming = row.pop('deliveries')
    assert row == ordinary
    assert [(d['reference_number'], d['outstanding_lb']) for d in incoming] == [('FX-R7', 7.875), ('FX-V4', 18.25)]
    assert ordinary['next_delivery']['reference_number'] == 'FX-R7'
