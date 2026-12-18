"""B24: marks belong to customers and products, never to a typed brand or a lot tier."""
from pathlib import Path

import pytest

import kosher_oats
from tests.test_actor_attribution import actors, client
from tests.test_health_v3 import _add_line, _seed_customer, _seed_order
from tests.test_kosher_oats_guard import (world, _product, make_body, oats_lots, prepare,
                                         confirmed_commit, pack_body, codes)
from tests.test_lot_holds import _hold_commit
from tests.test_stock_check import day, to_make
from tests.test_yashan_season import HOLDS, _off_season, seasons_world

pytestmark = pytest.mark.db
MIG = Path(__file__).parents[1] / 'migrations'
UP = (MIG / '126_yoshon_marks.sql').read_text()
DOWN = (MIG / 'down/126_yoshon_marks_down.sql').read_text()


@pytest.fixture
def marked(db_cursor, seasons_world):
    db_cursor.execute(HOLDS.read_text())
    db_cursor.execute("""INSERT INTO customers(name) VALUES ('Sunshine Granola'), ('Setton Farms'),
                       ('Sunshine'), ('Sunshine Bakery') RETURNING name,id""")
    customers = {r['name']: r['id'] for r in db_cursor.fetchall()}
    db_cursor.execute("INSERT INTO migration_markers(name,applied_at) VALUES ('103_yoshon_receiving',now()-interval '1 day') ON CONFLICT DO NOTHING")
    db_cursor.execute(UP)
    return seasons_world, customers


def test_seed_is_exact_and_rerunnable(db_cursor, seasons_world):
    w = seasons_world
    db_cursor.execute(HOLDS.read_text())
    db_cursor.execute((MIG/'103_yoshon_receiving.sql').read_text())
    extra = _product(db_cursor, 'extra', 'batch', w['token'], kosher_tier='extra_kosher')
    db_cursor.execute(UP)
    db_cursor.execute(UP)
    db_cursor.execute("SELECT id FROM products WHERE needs_yoshon")
    assert {r['id'] for r in db_cursor.fetchall()} == {extra['id'], w['sunshine']['id'], w['setton']['id']}
    db_cursor.execute(DOWN)
    db_cursor.execute(DOWN)
    assert kosher_oats.required_tier(db_cursor, w['sunshine'], w['oats']['id']) == 'extra_kosher'
    db_cursor.execute(UP)
    db_cursor.execute("UPDATE products SET needs_yoshon=false WHERE id=%s", (w['sunshine']['id'],))
    db_cursor.execute(UP)
    assert kosher_oats.required_tier(db_cursor, w['sunshine'], w['oats']['id']) == 'extra_kosher'


@pytest.mark.parametrize('sku,customer,required', [
    ('regular', 'Sunshine Granola', True), ('regular', 'Sunshine', True),
    ('regular', 'Setton Farms', True), ('sunshine', 'Sunshine Bakery', True),
    ('sunshine', 'Setton Farms', True), ('regular', 'Sunshine Bakery', False)])
def test_make_uses_either_mark(client, db_cursor, marked, actors, sku, customer, required):
    w, customers = marked
    db_cursor.execute("UPDATE products SET brand='Renamed' WHERE id=%s", (w[sku]['id'],))
    key = actors['floor']['key']
    body = make_body(w[sku], make_customer_id=customers[customer], formula_entry=True)
    draft = prepare(client, '/make/prepare', body, key)
    assert draft['draft']['make_customer']['name'] == customer
    assert oats_lots(draft, w) == {w['ek' if required else 'reg']['id']}
    _off_season(client, actors)
    body['ingredient_lots'] = [{'ingredient_product_id': w['oats']['id'], 'lot_id': w['reg']['id']}]
    assert not prepare(client, '/make/prepare', body, key)['draft'].get('kosher_hold')


def test_customer_alone_holds_the_actual_batch_and_alerts(client, db_cursor, marked, actors):
    w, customers = marked
    key = actors['floor']['key']
    body = make_body(w['regular'], make_customer_id=customers['Setton Farms'],
                     ingredient_lots=[{'ingredient_product_id': w['oats']['id'], 'lot_id': w['reg']['id']}])
    draft = prepare(client, '/make/prepare', body, key)
    assert draft['draft']['kosher_hold']['violations'][0]['lot_id'] == w['reg']['id']
    posted = _hold_commit(client, draft, key)
    assert posted.status_code == 200, posted.text
    assert posted.json()['lot_hold']['on_hold']
    db_cursor.execute("SELECT kind FROM adjustment_alerts WHERE transaction_id=%s", (posted.json()['transaction_id'],))
    assert db_cursor.fetchone()['kind'] == 'kosher_oats_hold'


def test_changed_or_invalid_customer_rejected(client, db_cursor, marked, actors):
    w, customers = marked
    key = actors['floor']['key']
    body = make_body(w['regular'], make_customer_id=customers['Sunshine Bakery'])
    draft = prepare(client, '/make/prepare', body, key)
    db_cursor.execute('UPDATE customers SET needs_yoshon=true WHERE id=%s', (body['make_customer_id'],))
    assert confirmed_commit(client, draft, key).status_code == 409
    db_cursor.execute('UPDATE customers SET active=false WHERE id=%s', (body['make_customer_id'],))
    assert codes(prepare(client, '/make/prepare', body, key, confirm=False)) == ['CUSTOMER_NOT_FOUND']


def test_pack_follows_target_and_source_marks_after_rename(client, db_cursor, marked, actors):
    w, _ = marked
    db_cursor.execute("UPDATE products SET brand=NULL WHERE id=%s", (w['setton']['id'],))
    payload = pack_body(w, 'regular', 'setton')
    assert codes(prepare(client, '/pack/prepare', payload, actors['floor']['key'])) == ['KOSHER_PACK_SOURCE_REQUIRED']
    db_cursor.execute("UPDATE products SET needs_yoshon=true WHERE id=%s", (w['regular']['id'],))
    assert not codes(prepare(client, '/pack/prepare', payload, actors['floor']['key']))


def test_to_make_splits_one_product_between_customers(client, db_cursor, marked, actors):
    w, customers = marked
    for who, lb in [('Setton Farms', 350), ('Sunshine Bakery', 100)]:
        token = _seed_customer(db_cursor)[2]
        order, _ = _seed_order(db_cursor, customers[who], token, ship_date=day(2))
        _add_line(db_cursor, order, w['cns']['id'], lb)
    item, = to_make(client)
    # 100 batch lb already made. 25 batches need Yoshon, 10 may use regular.
    assert item['batches'] == 35
    assert [(m['yoshon_only'], m['short_lb']) for m in item['missing']] == [(True, 25)]
    _off_season(client, actors)
    assert to_make(client)[0]['ingredients'] == 'enough'


def test_regular_stock_is_not_available_to_a_marked_customer(client, db_cursor, marked, actors):
    import kosher_tiers
    import main
    w, customers = marked
    key = actors['floor']['key']
    draft = prepare(client, '/make/prepare', make_body(w['regular']), key)
    made = confirmed_commit(client, draft, key).json()
    assert not made.get('lot_hold')
    pid = w['regular']['id']
    lots = [{'lot_id': made['lot_id']}]
    customer = customers['Sunshine Granola']
    assert kosher_tiers.sale_lots(db_cursor, pid, lots, customer_id=customer) == []
    assert kosher_tiers.sale_lots(db_cursor, pid, lots, customer_id=customers['Sunshine Bakery']) == lots
    order, _ = _seed_order(db_cursor, customer, w['token'], ship_date=day(2))
    line = _add_line(db_cursor, order, pid, 110)
    assert kosher_tiers.sale_lots(db_cursor, pid, lots, line_id=line) == []
    _, lines = main._load_sales_order_readiness(db_cursor, [{'id':order}])
    assert lines[line]['readiness']['shortage_lb'] == 10
    _off_season(client, actors)
    assert kosher_tiers.sale_lots(db_cursor, pid, lots, customer_id=customer) == lots
    body = make_body(w['regular'], make_customer_id=customer)
    assert oats_lots(prepare(client, '/make/prepare', body, key), w) == {w['reg']['id']}


def test_owner_release_still_allows_a_marked_order(client, db_cursor, marked, actors):
    from tests.test_lot_holds import _make_held, _release
    import kosher_tiers
    w, customers = marked
    _, made = _make_held(client, w, actors)
    lots = [{'lot_id': made['lot_id']}]
    customer = customers['Sunshine Granola']
    assert not kosher_tiers.sale_lots(db_cursor, w['sunshine']['id'], lots, customer_id=customer)
    _release(client, db_cursor, made, actors)
    assert kosher_tiers.sale_lots(db_cursor, w['sunshine']['id'], lots, customer_id=customer) == lots


def test_wrong_lot_check_keeps_the_customer_for_a_stock_product(client, db_cursor, marked, actors):
    import wrong_lot_holds
    w, customers = marked
    key = actors['floor']['key']
    body = make_body(w['regular'], make_customer_id=customers['Setton Farms'])
    draft = prepare(client, '/make/prepare', body, key)
    made = confirmed_commit(client, draft, key).json()
    decision = wrong_lot_holds.decide(db_cursor, {
        'product_id': w['oats']['id'], 'recorded_lot_id': w['ek']['id'],
        'used_lot_id': w['reg']['id'], 'entry_id': made['transaction_id']})
    assert decision['certainty'] == 'certain'
    assert [r['lot_id'] for r in decision['lots']] == [made['lot_id']]


def test_reservations_do_not_steal_yoshon_stock_or_credit_an_ineligible_lot(client, db_cursor, marked, actors):
    from fastapi import HTTPException
    import main
    from tests.test_sales_order_readiness import _allocate
    w, customers = marked
    pid = w['regular']['id']
    key = actors['floor']['key']
    draft = prepare(client, '/make/prepare', make_body(w['regular']), key)
    lot = confirmed_commit(client, draft, key).json()['lot_id']
    order, _ = _seed_order(db_cursor, customers['Setton Farms'], w['token'], ship_date=day(2))
    line = _add_line(db_cursor, order, pid, 105)
    with pytest.raises(HTTPException) as error:
        main._validate_allocation_addition(db_cursor, {'product_id': pid, 'line_id': line,
                                           'quantity_lb': 105}, 5, lot_id=lot)
    assert error.value.detail['error_code'] == 'YOSHON_REQUIRED'
    assert 'avena regular' in error.value.detail['message_es']
    other, _ = _seed_order(db_cursor, customers['Sunshine Bakery'], w['token'], ship_date=day(1))
    ordinary = _add_line(db_cursor, other, pid, 5)
    _allocate(db_cursor, other, ordinary, pid, 5, lot_id=lot)
    _allocate(db_cursor, order, line, pid, 5, lot_id=lot)  # an older, incompatible reservation
    _, lines = main._load_sales_order_readiness(db_cursor, [{'id': order}])
    assert lines[line]['readiness']['shortage_lb'] == 5


def test_correction_of_a_stock_make_follows_the_actual_oats(client, db_cursor, marked, actors):
    import main
    from tests.test_wrong_lot import DESTINATIONS, NOTICES, MIGRATION, post
    for migration in (DESTINATIONS, NOTICES, MIGRATION):
        db_cursor.execute(migration.read_text())
    w, _ = marked
    key = actors['floor']['key']
    oats, original, actual = w['oats']['id'], w['ek']['id'], w['reg']['id']
    body = make_body(w['regular'], ingredient_lots=[{'ingredient_product_id': oats, 'lot_id': original}])
    made = confirmed_commit(client, prepare(client, '/make/prepare', body, key), key).json()
    assert made['lot_id'] not in kosher_oats.regular_output_ids(db_cursor)
    correction, _ = post(db_cursor, 'adjust', main.get_plant_now(), [((oats, original), 5), ((oats, actual), -5)])
    db_cursor.execute("""INSERT INTO wrong_lot_corrections
        (transaction_id, product_id, recorded_lot_id, used_lot_id, quantity_lb, entry_transaction_id)
        VALUES (%s,%s,%s,%s,5,%s)""", (correction, oats, original, actual, made['transaction_id']))
    assert made['lot_id'] in kosher_oats.regular_output_ids(db_cursor)


def test_only_the_missing_marked_pounds_require_yoshon(client, db_cursor, marked, actors):
    w, customers = marked
    for who, lb in [('Setton Farms', 300), ('Sunshine Bakery', 210)]:
        order, _ = _seed_order(db_cursor, customers[who], w['token'], ship_date=day(2))
        _add_line(db_cursor, order, w['cns']['id'], lb)
    item, = to_make(client)
    assert [(m['yoshon_only'], m['short_lb']) for m in item['missing']] == [(False, 5)]


def test_sku_reservation_cannot_turn_regular_stock_into_yoshon(client, db_cursor, marked, actors):
    from fastapi import HTTPException
    import main
    from tests.test_sales_order_readiness import _allocate
    w, customers = marked
    pid = w['regular']['id']
    key = actors['floor']['key']
    made = confirmed_commit(client, prepare(client, '/make/prepare', make_body(w['regular']), key), key)
    assert made.status_code == 200
    order, _ = _seed_order(db_cursor, customers['Setton Farms'], w['token'], ship_date=day(2))
    line = _add_line(db_cursor, order, pid, 110)
    with pytest.raises(HTTPException) as error:
        main._validate_allocation_addition(db_cursor, {'product_id': pid, 'line_id': line,
                                           'quantity_lb': 110, 'sku': 'oats'}, 110)
    assert error.value.detail['error_code'] == 'YOSHON_REQUIRED'
    _allocate(db_cursor, order, line, pid, 110)
    _, lines = main._load_sales_order_readiness(db_cursor, [{'id': order}])
    assert lines[line]['readiness']['shortage_lb'] == 10


def test_new_brand_and_later_tier_are_protected(db_cursor, marked):
    w, _ = marked
    p = _product(db_cursor, 'new', 'batch', w['token'], brand='Setton')
    assert kosher_oats.uses_kosher_oats(p)
    db_cursor.execute("UPDATE products SET brand=NULL,kosher_tier='extra_kosher' WHERE id=%s RETURNING *", (p['id'],))
    assert kosher_oats.uses_kosher_oats(db_cursor.fetchone())


def test_no_historical_default_restriction(client, db_cursor, marked, actors):
    w, _ = marked
    key = actors['floor']['key']
    made = confirmed_commit(client, prepare(client, '/make/prepare', make_body(w['regular']), key), key).json()
    assert made['lot_id'] in kosher_oats.regular_output_ids(db_cursor)
    for marker in ('103_yoshon_receiving','126_yoshon_marks'):
        db_cursor.execute('SAVEPOINT cutoff')
        db_cursor.execute('UPDATE migration_markers SET applied_at=clock_timestamp() WHERE name=%s', (marker,))
        assert made['lot_id'] not in kosher_oats.regular_output_ids(db_cursor)
        db_cursor.execute('ROLLBACK TO cutoff')


def test_ship_explains_regular_oats(client, db_cursor, marked, actors):
    import main
    from fastapi import HTTPException
    w, customers = marked
    key = actors['floor']['key']
    confirmed_commit(client, prepare(client, '/make/prepare', make_body(w['regular']), key), key)
    order, _ = _seed_order(db_cursor, customers['Setton Farms'], w['token'], ship_date=day(1))
    line = _add_line(db_cursor, order, w['regular']['id'], 110)
    with pytest.raises(HTTPException) as err:
        main._sales_order_ship_plan(db_cursor, w['regular']['id'], line, 110, require_full=True)
    assert 'regular oats' in err.value.detail['message']
    assert 'avena regular' in err.value.detail['message_es']


def test_rehearsal_lists_compare_products(db_cursor, marked):
    w, _ = marked
    db_cursor.execute(UP)
    rows = db_cursor.fetchall()
    assert all(r['previously_covered'] and r['needs_yoshon'] for r in rows)
    assert {r['name'] for r in rows} == {w['sunshine']['name'], w['setton']['name']}


def test_one_walk_per_request(monkeypatch):
    walks = []
    monkeypatch.setattr(kosher_oats, '_regular_outputs', lambda cur: walks.append(cur) or [])
    for _ in range(2):
        token = kosher_oats.request_outputs.set({})
        try:
            for _ in range(20):
                kosher_oats.regular_output_ids(None)
        finally:
            kosher_oats.request_outputs.reset(token)
    assert len(walks) == 2


def test_timed_stock_walk(db_cursor, marked):
    """Reproducible synthetic load. No customer or production data."""
    import time
    w, _ = marked
    db_cursor.execute("""WITH made AS (
        INSERT INTO transactions(type,timestamp) SELECT 'make',now() FROM generate_series(1,10000)
        RETURNING id)
        INSERT INTO transaction_lines(transaction_id,product_id,lot_id,quantity_lb)
        SELECT id, p,l,q FROM made CROSS JOIN (VALUES (%s,%s,-1),(%s,%s,1)) AS v(p,l,q)""",
        (w['oats']['id'], w['reg']['id'], w['regular']['id'], w['reg_batch_lot']['id']))
    db_cursor.execute("ANALYZE transactions, transaction_lines")
    token = kosher_oats.request_outputs.set({})
    try:
        start = time.perf_counter()
        ids = kosher_oats.regular_output_ids(db_cursor)
        after = time.perf_counter()
        assert w['reg_batch_lot']['id'] in ids
        for _ in range(99):
            assert kosher_oats.regular_output_ids(db_cursor) is ids
        print('10,000 Makes, first walk and 99 cache hits in seconds', after-start, time.perf_counter()-after)
    finally:
        kosher_oats.request_outputs.reset(token)
