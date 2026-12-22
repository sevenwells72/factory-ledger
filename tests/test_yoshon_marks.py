"""B24: marks belong to customers and products, never to a typed brand or a lot tier."""
from pathlib import Path

import pytest

import kosher_oats
from tests.test_actor_attribution import actors, client
from tests.test_health_v3 import _add_line, _seed_customer, _seed_order
from tests.test_kosher_oats_guard import (world, _product, make_body, oats_lots, prepare,
                                         confirmed_commit, pack_body, codes)
from tests.test_trusted_browsers import migrated, people
from tests.test_write_tickets import headers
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
    body = make_body(w['regular'])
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


def test_wrong_lot_check_uses_marked_product(client, db_cursor, marked, actors):
    import wrong_lot_holds
    w, customers = marked
    key = actors['floor']['key']
    db_cursor.execute('UPDATE products SET needs_yoshon=true WHERE id=%s', (w['regular']['id'],))
    body = make_body(w['regular'])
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
    # Owner, 2026-12-18 (issue 433): a Regular oats lot counts whatever its date,
    # so the receiving marker's date no longer matters.
    db_cursor.execute('SAVEPOINT cutoff')
    db_cursor.execute("UPDATE migration_markers SET applied_at=clock_timestamp() WHERE name='103_yoshon_receiving'")
    assert made['lot_id'] in kosher_oats.regular_output_ids(db_cursor)
    db_cursor.execute('ROLLBACK TO cutoff')
    # Batches made before the release (migration 126) are still not judged.
    db_cursor.execute('SAVEPOINT cutoff')
    db_cursor.execute("UPDATE migration_markers SET applied_at=clock_timestamp() WHERE name='126_yoshon_marks'")
    assert made['lot_id'] not in kosher_oats.regular_output_ids(db_cursor)
    db_cursor.execute('ROLLBACK TO cutoff')


def test_regular_oats_lot_received_before_the_receiving_change_counts(client, db_cursor, marked, actors):
    """Issue 433, choice 2: an old Regular oats lot still makes a batch a marked customer cannot get."""
    import kosher_tiers
    w, customers = marked
    key = actors['floor']['key']
    # The oats lot now predates the receiving change (lot dates themselves cannot be edited).
    db_cursor.execute("UPDATE migration_markers SET applied_at=clock_timestamp() WHERE name='103_yoshon_receiving'")
    made = confirmed_commit(client, prepare(client, '/make/prepare', make_body(w['regular']), key), key).json()
    assert made['lot_id'] in kosher_oats.regular_output_ids(db_cursor)
    lots = [{'lot_id': made['lot_id']}]
    assert kosher_tiers.sale_lots(db_cursor, w['regular']['id'], lots, customer_id=customers['Sunshine Granola']) == []
    assert kosher_tiers.sale_lots(db_cursor, w['regular']['id'], lots, customer_id=customers['Sunshine Bakery']) == lots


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


@pytest.mark.parametrize('kind', ['product', 'customer'])
def test_only_michael_can_set_and_remove_marks(client, db_cursor, marked, actors, people, kind):
    w, customers = marked
    target = w['regular']['id'] if kind == 'product' else customers['Sunshine Bakery']
    path = f'/kosher/yoshon-marks/{kind}/{target}'
    owner = headers(actors['owner']['key'])
    change = {'previous': False, 'needs_yoshon': True}
    for role in ['floor', 'office']:
        assert client.post(path, headers=headers(actors[role]['key']), json=change).status_code == 403
    db_cursor.execute("UPDATE actors SET role='owner' WHERE id=%s", (actors['office']['id'],))
    import main
    main._reset_actor_cache()
    assert client.post(path, headers=headers(actors['office']['key']), json=change).status_code == 403
    assert client.get(path, headers=owner).json()['needs_yoshon'] is False
    saved = client.post(path, headers=owner, json=change)
    assert saved.status_code == 200 and saved.json()['needs_yoshon'], saved.text
    assert client.post(path, headers=owner, json=change).status_code == 409
    draft = prepare(client, '/make/prepare', make_body(w['regular'], formula_entry=True), actors['floor']['key'])
    assert oats_lots(draft, w) == {w['ek' if kind == 'product' else 'reg']['id']}
    assert 'make_customer' not in draft['draft']
    cleared = client.post(path, headers=owner, json={'previous': True, 'needs_yoshon': False})
    assert not cleared.json()['needs_yoshon']
    db_cursor.execute('SELECT actor_id,needs_yoshon FROM yoshon_mark_changes ORDER BY id')
    assert [(r['actor_id'], r['needs_yoshon']) for r in db_cursor.fetchall()] == [(people['michael'], True), (people['michael'], False)]


def test_removing_mark_preserves_brand_requirement(client, marked, actors, people):
    w, _ = marked
    path = '/kosher/yoshon-marks/product/' + str(w['sunshine']['id'])
    response = client.post(path, headers=headers(actors['owner']['key']), json={'previous': True, 'needs_yoshon': False})
    assert response.json()['protected_by_rule'] and not response.json()['needs_yoshon']


def test_marked_reservations_use_eligible_lots_first(db_cursor, marked, monkeypatch):
    import main
    from fastapi import HTTPException
    from tests.test_kosher_oats_guard import _lot
    from tests.test_sales_order_readiness import _allocate
    w, customers = marked
    pid = _product(db_cursor, 'split', 'finished', w['token'])['id']
    regular = _lot(db_cursor, pid, 'REG-' + w['token'], 10, 2)
    eligible = _lot(db_cursor, pid, 'OK-' + w['token'], 10, 1)
    monkeypatch.setattr(kosher_oats, 'regular_output_ids', lambda cur: [regular['id']])
    first, _ = _seed_order(db_cursor, customers['Setton Farms'], w['token'], ship_date=day(1))
    _allocate(db_cursor, first, _add_line(db_cursor, first, pid, 10), pid, 10)
    second, _ = _seed_order(db_cursor, customers['Sunshine Granola'], w['token'], ship_date=day(2))
    line = _add_line(db_cursor, second, pid, 10)
    for lot in [None, eligible['id']]:
        with pytest.raises(HTTPException):
            main._validate_allocation_addition(db_cursor, {'line_id':line, 'quantity_lb':10, 'product_id':pid,
                                                           'sku':'split'}, 10, lot_id=lot)
    with pytest.raises(HTTPException):
        main._sales_order_ship_plan(db_cursor, pid, line, 10, require_full=True)


def test_repack_for_marked_customer_excludes_regular_output(client, db_cursor, marked, monkeypatch):
    from tests.test_kosher_oats_guard import _lot
    w, customers = marked
    parent = _product(db_cursor, 'source', 'finished', w['token'])['id']
    small = _product(db_cursor, 'small', 'finished', w['token'], parent_batch_product_id=parent)
    regular = _lot(db_cursor, parent, 'SOURCE-' + w['token'], 15, 1)
    monkeypatch.setattr(kosher_oats, 'regular_output_ids', lambda cur: [regular['id']])
    for customer in ('Setton Farms', 'Sunshine Bakery'):
        order, _ = _seed_order(db_cursor, customers[customer], w['token'], ship_date=day(2))
        _add_line(db_cursor, order, small['id'], 5)
    item, = to_make(client)
    assert item['how'] == 'repack' and item['missing'][0]['short_lb'] == 5


def test_ordinary_pin_and_fifo_respect_marked_reservation(db_cursor, marked, monkeypatch):
    import main
    from fastapi import HTTPException
    from tests.test_kosher_oats_guard import _lot
    from tests.test_sales_order_readiness import _allocate
    w, customers = marked
    pid = _product(db_cursor, 'mixed', 'finished', w['token'])['id']
    eligible = _lot(db_cursor, pid, 'OK-' + w['token'], 10, 2)
    regular = _lot(db_cursor, pid, 'REG-' + w['token'], 10, 1)
    monkeypatch.setattr(kosher_oats, 'regular_output_ids', lambda cur: [regular['id']])
    first, _ = _seed_order(db_cursor, customers['Setton Farms'], w['token'], ship_date=day(1))
    marked_line = _add_line(db_cursor, first, pid, 10)
    _allocate(db_cursor, first, marked_line, pid, 10)
    other, _ = _seed_order(db_cursor, customers['Sunshine Bakery'], w['token'], ship_date=day(2))
    ordinary = _add_line(db_cursor, other, pid, 10)
    row = {'line_id':ordinary, 'quantity_lb':10, 'product_id':pid, 'sku':'mixed'}
    with pytest.raises(HTTPException):
        main._validate_allocation_addition(db_cursor, row, 10, lot_id=eligible['id'])
    main._validate_allocation_addition(db_cursor, row, 10, lot_id=regular['id'])
    _allocate(db_cursor, other, ordinary, pid, 10)
    main._sales_order_ship_plan(db_cursor, pid, marked_line, 10, require_full=True)
    assert next(l for l in main.available_lots_for_product(db_cursor, pid, ordinary)
                if l['lot_id'] == eligible['id'])['takeable'] == 0


def test_found_regular_oats_follow_make_pack_and_order(client, db_cursor, marked, actors):
    from tests.test_kosher_oats_guard import _empty
    from tests.test_write_tickets import commit
    from fastapi import HTTPException
    import main
    import kosher_tiers
    w, customers = marked
    actor = actors['floor']['key']
    season = client.put('/kosher/yashan-seasons', headers=headers(actors['owner']['key']),
                        json={'seasons': [{'starts_on': '2025-09-25'}], 'note': 'In season throughout this test'})
    assert season.status_code == 200 and season.json()['in_season']
    for source in ('reg', 'ek'):
        _empty(db_cursor, w[source]['id'], w['oats']['id'])
    payload = {'product_id': w['oats']['id'], 'quantity': 20, 'reason_code': 'physical_count',
               'occurred_at': main.get_plant_now().isoformat()}
    ticket = prepare(client, '/inventory/found/prepare', payload, actor)
    assert ticket['draft']['kosher_tier'] == 'regular'
    found = commit(client, ticket, actor, acknowledged_warnings=[x['code'] for x in ticket['warnings']])
    assert found.status_code == 200
    make = prepare(client, '/make/prepare', make_body(w['regular']), actor)
    assert oats_lots(make, w) == {found.json()['lot_id']}
    made = confirmed_commit(client, make, actor).json()
    pack = pack_body(w, 'regular', 'cns', cases=1, source_lot_ids=[made['lot_id']])
    packed = confirmed_commit(client, prepare(client, '/pack/prepare', pack, actor), actor).json()
    output = packed['lot_id']
    assert {made['lot_id'], output} <= set(kosher_oats.regular_output_ids(db_cursor))
    pid, lots = w['cns']['id'], [{'lot_id': output}]
    restricted = customers['Setton Farms']
    assert not kosher_tiers.sale_lots(db_cursor, pid, lots, customer_id=restricted)
    assert kosher_tiers.sale_lots(db_cursor, pid, lots, customer_id=customers['Sunshine Bakery']) == lots
    order, _ = _seed_order(db_cursor, restricted, w['token'], ship_date=day(1))
    line = _add_line(db_cursor, order, pid, 1)
    with pytest.raises(HTTPException) as err:
        main._validate_allocation_addition(db_cursor, {'product_id':pid, 'line_id':line, 'quantity_lb':1},
                                           1, lot_id=output)
    assert err.value.detail['error_code'] == 'YOSHON_REQUIRED'
    with pytest.raises(HTTPException) as err:
        main._sales_order_ship_plan(db_cursor, pid, line, 1, require_full=True)
    assert 'regular oats' in err.value.detail['message']
    with pytest.raises(HTTPException) as manual:
        main._sales_order_ship_plan(db_cursor, pid, line, 1, require_full=True,
                                    lot_allocations=[{'lot_id': output, 'quantity_lb': 1}])
    assert manual.value.detail['error_code'] == 'YOSHON_REQUIRED'
    _off_season(client, actors)
    assert kosher_tiers.sale_lots(db_cursor, pid, lots, customer_id=restricted) == lots
