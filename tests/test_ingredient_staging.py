"""Ingredient staging against the disposable local ledger."""
from pathlib import Path
from uuid import uuid4

import pytest
from tests.test_trusted_browsers import migrated, people
import main
import ingredient_staging as stage
from tests.test_actor_attribution import client, actors
from tests.test_write_tickets import commit, headers
from tests.test_write_tickets_part2 import items, body, prepare

pytestmark = pytest.mark.db


@pytest.fixture
def floor(db_cursor, actors, people):
    for migration in ('096_adjust_destinations', '116_stock_counts'):
        db_cursor.execute(Path('migrations', migration+'.sql').read_text())
    db_cursor.execute(Path('migrations/160_ingredient_staging.sql').read_text())
    return actors['floor']['key']


def movement(items, pounds, kind='stage'):
    return dict(lot_id=items['ingredient']['lot_id'], pounds=pounds, kind=kind, request_id=str(uuid4()))


def post(client, key, data, status=200):
    result = client.post('/ingredient-staging', json=data, headers=headers(key))
    assert result.status_code == status, result.text
    return result.json()




@pytest.mark.parametrize('name', ['Luz', 'Miriam'])
def test_make_access_does_not_grant_staging(client, floor, items, name):
    result = client.post('/ingredient-staging', headers={'X-FL-Person': name}, json=movement(items, 1))
    assert result.status_code == 403, result.text


def test_only_designated_floor_backup(client, db_cursor, floor, items, actors, monkeypatch):
    from hashlib import sha256
    key = uuid4().hex
    db_cursor.execute("""INSERT INTO actors(name,role,key_hash,active)
        VALUES (%s,'floor',%s,true) RETURNING id""", ('Backup ' + key[:8], sha256(key.encode()).hexdigest()))
    backup = db_cursor.fetchone()['id']
    main._reset_actor_cache()
    monkeypatch.delenv('STAGING_BACKUP_ACTOR_ID', raising=False)
    post(client, key, movement(items, 1), 403)
    assert not client.get('/ingredient-staging?availability_only=1', headers=headers(key)).json()['can_stage']
    monkeypatch.setenv('STAGING_BACKUP_ACTOR_ID', str(backup))
    post(client, key, movement(items, 1))
    assert client.get('/ingredient-staging?availability_only=1', headers=headers(key)).json()['can_stage']
    monkeypatch.setenv('STAGING_BACKUP_ACTOR_ID', str(actors['office']['id']))
    post(client, actors['office']['key'], movement(items, 1), 403)


def test_batch_substitute_is_not_a_staging_difference(db_cursor, floor, items):
    stage.consume(db_cursor, -1, [(items['batch']['lot_id'], items['batch']['id'], -10)])
    assert not stage.differences(db_cursor)


def test_save_over_book_once_and_show_zero_stock(client, floor, items, db_cursor):
    lot = items['ingredient']['lot_id']
    post(client, floor, movement(items, 25))
    data = movement(items, 76)
    saved = client.post('/ingredient-staging', json=data, headers={'X-FL-Person': 'Arturo'})
    assert saved.status_code == 200, saved.text
    assert saved.json()['over_book_lb'] == 1
    assert post(client, floor, data) == saved.json() | {'replayed': True}
    assert main.lot_on_hand(db_cursor, lot) == 100
    warning, = stage.differences(db_cursor)
    assert (warning['expected_lb'], warning['actual_lb']) == (100, 101)
    db_cursor.execute('INSERT INTO lots(product_id,lot_code) VALUES (%s,%s) RETURNING id',
                      (items['ingredient']['id'], uuid4().hex.upper()))
    empty = db_cursor.fetchone()['id']
    listed = client.get('/ingredient-staging', headers=headers(floor)).json()
    assert any(r['id'] == empty and r['book_lb'] == 0 for r in listed['lots'])
    assert post(client, floor, movement(items, 7) | {'lot_id': empty})['over_book_lb'] == 7


def test_make_excess_visible_once_until_void(client, floor, items, db_cursor, actors):
    post(client, floor, movement(items, 3))
    ticket = prepare(client, 'make', body('make', items), floor)
    done = commit(client, ticket, floor).json()
    assert commit(client, ticket, floor).json()['replayed']
    warning, = client.get('/ingredient-staging', headers=headers(floor)).json()['differences']
    assert warning['transaction_id'] == done['transaction_id']
    assert (warning['expected_lb'], warning['actual_lb'], warning['difference_lb']) == (3, 10, 7)
    assert main.lot_on_hand(db_cursor, items['ingredient']['lot_id']) == 90
    void = client.post(f'/void/{done["transaction_id"]}', json={'reason': 'Wrong batch recorded'},
                       headers=headers(actors['owner']['key']))
    assert void.status_code == 200
    assert not stage.differences(db_cursor)
    assert stage.layers(db_cursor)[0]['remaining'] == 3


def test_carry_return_and_replay(client, floor, items, db_cursor):
    lot = items['ingredient']['lot_id']
    post(client, floor, movement(items, 5))
    post(client, floor, movement(items, 20))
    req = movement(items, 9, 'return')
    assert not post(client, floor, req)['replayed']
    assert post(client, floor, req)['replayed']
    post(client, floor, req | {'pounds': 8}, 409)
    extra = movement(items, 17, 'return')
    assert post(client, floor, extra)['excess_return_lb'] == 1
    assert post(client, floor, extra)['replayed']
    assert post(client, floor, movement(items, 2, 'return'))['excess_return_lb'] == 2
    assert [r['kind'] for r in stage.differences(db_cursor)] == ['return', 'return']
    assert main.lot_on_hand(db_cursor, lot) == 100
    listed = client.get('/ingredient-staging', headers=headers(floor)).json()
    assert next(r for r in listed['lots'] if r['id'] == lot)['staged_lb'] == 0


def test_make_draws_once(client, floor, items, db_cursor, actors):
    post(client, floor, movement(items, 18))
    ticket = prepare(client, 'make', body('make', items), floor)
    done = commit(client, ticket, floor).json()
    assert commit(client, ticket, floor).json()['replayed']
    assert [r['remaining'] for r in stage.layers(db_cursor)] == [8]
    assert main.lot_on_hand(db_cursor, items['ingredient']['lot_id']) == 90
    void = client.post(f'/void/{done["transaction_id"]}', json={'reason': 'Wrong lot staged'},
                       headers=headers(actors['owner']['key']))
    assert void.status_code == 200, void.text
    assert [r['remaining'] for r in stage.layers(db_cursor)] == [18]
    assert main.lot_on_hand(db_cursor, items['ingredient']['lot_id']) == 100


def test_staging_order_beats_book_order_and_shortage_saves(client, floor, items, db_cursor):
    ing = items['ingredient']
    db_cursor.execute('INSERT INTO lots(product_id,lot_code) VALUES (%s,%s) RETURNING id',
                      (ing['id'], uuid4().hex.upper()))
    second = db_cursor.fetchone()['id']
    db_cursor.execute("INSERT INTO transactions(type) VALUES ('receive') RETURNING id")
    txn = db_cursor.fetchone()['id']
    db_cursor.execute('INSERT INTO transaction_lines(transaction_id,product_id,lot_id,quantity_lb) VALUES (%s,%s,%s,100)',
                      (txn, ing['id'], second))
    post(client, floor, movement(items, 3) | {'lot_id': second})
    post(client, floor, movement(items, 4))
    ticket = prepare(client, 'make', body('make', items), floor)
    assert [(r['lot_id'], r['quantity_lb']) for r in ticket['draft']['input_plan']] == [(second, 3), (ing['lot_id'], 7)]
    flag, = ticket['draft']['shortages']
    assert flag['short_lb'] == 3 and flag['staged_lb'] == 4 and flag['balance_after_lb'] == 93
    result = commit(client, ticket, floor)
    assert result.status_code == 200, result.text
    assert not stage.layers(db_cursor)
    db_cursor.execute("SELECT short_lb FROM shortage_flags WHERE transaction_id=%s", (result.json()['transaction_id'],))
    assert db_cursor.fetchone()['short_lb'] == 3


from tests.test_oat_bran_auto_substitute import sunshine, stock, payload, ticket_prepare, BRAN


def test_staged_bran_shortage_does_not_force_substitution(client, actors, sunshine, floor, db_cursor):
    bran = stock(db_cursor, BRAN, 100)
    post(client, floor, movement({'ingredient': bran}, 5))
    ticket = ticket_prepare(client, actors, payload())
    result = commit(client, ticket, floor)
    assert result.status_code == 200, result.text
    assert result.json()['shortages'][0]['short_lb'] == 23


def test_legacy_make_flags_excess(client, floor, items, db_cursor):
    post(client, floor, movement(items, 3))
    data = body('make', items)
    data.pop('product_id')
    result = client.post('/make/commit', json=data | {'product_name': items['batch']['name']}, headers=headers())
    assert result.status_code == 200, result.text
    assert result.json()['shortages'][0]['short_lb'] == 7


from tests.test_kosher_oats_guard import world, make_body, oats_lots


@pytest.mark.parametrize('order', [[('reg', 25), ('ek', 2)], [('ek', 2), ('reg', 25)]])
def test_keep_yoshon_shortage_in_its_section(client, world, floor, order):
    for name, qty in order:
        post(client, floor, movement({'ingredient': {'lot_id': world[name]['id']}}, qty))
    rows = client.get('/ingredient-staging', headers=headers(floor)).json()['lots']
    sections = {r['id']: r['oats_section'] for r in rows}
    assert sections[world['reg']['id']] == 'Regular'
    assert sections[world['ek']['id']] == 'Yoshon'
    ticket = prepare(client, 'make', make_body(world['sunshine']), floor)
    assert oats_lots(ticket, world) == {world['ek']['id']}
    assert ticket['draft']['shortages'][0]['short_lb'] == 3
    regular = prepare(client, 'make', make_body(world['regular']), floor)
    assert oats_lots(regular, world) == {world['reg']['id']}


def test_regular_only_staged_requires_actual_choice(client, world, floor, db_cursor):
    from tests.test_kosher_oats_guard import _empty
    db_cursor.execute(Path('migrations/105_lot_holds.sql').read_text())
    _empty(db_cursor, world['ek']['id'], world['oats']['id'])
    post(client, floor, movement({'ingredient': {'lot_id': world['reg']['id']}}, 25))
    data = make_body(world['sunshine'], formula_entry=True)
    result = client.post('/make/prepare', json=data, headers=headers(floor))
    assert result.status_code == 200, result.text
    rows = result.json()['draft']['formula_entry']['ingredients']
    oats = next(r for r in rows if r['product_id'] == world['oats']['id'])
    assert oats['bags'][0]['lot_id'] == world['ek']['id']
    assert oats['bags'][0]['choose_actual']


from tests.test_formula_entry import granola, body as recipe, confirmed, record, card


def test_outside_recipe_needs_explicit_confirmation(client, actors, floor, granola, db_cursor):
    syrup = granola['syrup_bag']['id']
    post(client, floor, movement({'ingredient': {'lot_id': syrup}}, 40))
    draft = confirmed(client, actors, recipe(granola))
    assert card(draft, granola['honey'])['other_staged_lots'][0]['lot_id'] == syrup
    assert draft['draft']['substitutions'] == []
    swap = dict(ingredient_product_id=granola['honey'], substitute_product_id=granola['syrup'],
                lot_id=syrup, reason_code='substituted', note='Confirmed from staging')
    from tests.test_formula_entry import bag
    other = bag(db_cursor, granola["syrup"], 50, 1)
    altered = recipe(granola, substitutions=[swap], ingredient_lines=[dict(
        ingredient_product_id=granola["syrup"], bags=[dict(lot_id=other["id"], quantity_lb=40)])])
    refused = client.post("/make/prepare", headers=headers(floor), json=altered)
    assert "SUBSTITUTE_LOT_CHANGED" in refused.text, refused.text[:400]
    changed = confirmed(client, actors, recipe(granola, substitutions=[swap]))
    assert card(changed, granola['syrup'])['substituted_for'] == granola['honey']
    assert record(client, actors, changed).status_code == 200
    assert not stage.layers(db_cursor)


from datetime import timedelta


def test_weekly_differences_and_backdate(client, floor, items, db_cursor, people, actors):
    db_cursor.execute(Path('migrations/161_staging_counts.sql').read_text())
    now = main.get_plant_now()
    post(client, floor, movement(items, 9))
    post(client, floor, movement(items, 6) | {'happened_at': (now-timedelta(days=2)).isoformat()})
    ticket = prepare(client, 'make', body('make', items) | {'occurred_at': (now-timedelta(days=1)).isoformat()}, floor)
    assert ticket['draft']['shortages'][0]['short_lb'] == 4
    assert commit(client, ticket, floor).status_code == 200
    assert [r['remaining'] for r in stage.layers(db_cursor)] == [9]
    path = '/ingredient-staging/count'
    warning, = client.get('/ingredient-staging', headers=headers(floor)).json()['differences']
    assert warning['difference_lb'] == 4
    for actual in [None, 0, 22]:
        changes = [] if actual is None else [dict(lot_id=items['ingredient']['lot_id'], counted_lb=actual, reason='Recount')]
        data = dict(request_id=str(uuid4()), differences=changes, snapshot=stage.snapshot(stage.layers(db_cursor)))
        stale = data | {'snapshot': 'old'}
        assert client.post(path, headers=headers(floor), json=stale).status_code == 409
        assert client.post(path, headers=headers(actors['office']['key']), json=data).status_code == 403
        result = client.post(path, headers=headers(floor), json=data)
        assert result.status_code == 200, result.text
        assert client.post(path, headers=headers(floor), json=data).json()['replayed']
        assert client.get('/ingredient-staging', headers=headers(floor)).json()['differences'] == []
        assert sum(r['remaining'] for r in stage.layers(db_cursor)) == (9 if actual is None else actual)
    assert main.lot_on_hand(db_cursor, items['ingredient']['lot_id']) == 107
    import stock_counts
    rows = stock_counts.listing(db_cursor, 'open')
    assert sorted(r['difference_lb'] for r in rows if r['lot_id'] == items['ingredient']['lot_id']) == [-5,22]
from tests.test_coconut_choice import coco


def test_coconut_trace_keeps_labels_separate(client, floor, actors, db_cursor, coco, people):
    for migration in ('161_staging_counts', '162_staged_coconut'):
        db_cursor.execute(Path('migrations', migration + '.sql').read_text())
    item = {'ingredient': {'lot_id': coco['mac']['id']}}
    post(client, floor, movement(item, 15), 422)
    for label, lb in [('A-009', 15), ('b-02', 50)]:
        post(client, floor, movement(item, lb) | {'bag_label': label})
    post(client, floor, movement(item, 10) | {'bag_label': ' ALSO '})
    back = movement(item, 5, 'return') | {'bag_label': 'b-02'}
    post(client, floor, back)
    assert post(client, floor, back)['replayed']
    ticket = confirmed(client, actors, recipe(coco, coconut_product_id=coco['macaroon']))
    done = record(client, actors, ticket).json()
    labels = stage.batch_labels(db_cursor, [done['transaction_id']])
    assert [(r['bag_label'], r['quantity_lb']) for r in labels] == [('A-009', 15), ('b-02', 25)]
    assert [r['remaining'] for r in stage.layers(db_cursor)] == [20,10]
    assert 'assumed' in labels[0]['attribution']
    recall = client.get('/trace/supplier-lot/ALSO', headers=headers())
    assert recall.status_code == 200, recall.text
    assert {r['transaction_id'] for r in recall.json()['possible_staged_batches']} == {done['transaction_id']}
    assert recall.json()['total_exposure_summary']['total_in_production_lb'] == 0
    assert not stage.recall_batches(db_cursor,'NOT-STAGED',None)
    from tests.test_trace_batch_input_tree import post as trace_post
    db_cursor.execute('SAVEPOINT staged_recall')
    trace_post(db_cursor, 'ship', '2026-12-20 15:00',
               [((coco['batch'], done['lot_id']), -1)], customer_name='Staged buyer')
    trace_post(db_cursor, 'ship', '2026-12-20 15:00',
               [((coco['macaroon'], coco['mac']['id']), -1)], customer_name='Unrelated raw buyer')
    result = client.get('/trace/supplier-lot/ALSO', headers=headers()).json()
    assert result['total_exposure_summary']['total_shipped_to_customers_lb'] == 0
    assert [s['customer_name'] for s in result['customer_exposure']['shipments']] == ['Staged buyer']
    assert result['customer_exposure']['review_required']
    db_cursor.execute('ROLLBACK TO SAVEPOINT staged_recall')
    report = client.get('/dashboard/api/lot-report/' + done['lot_code'],
                        params={'direction': 'backward', 'product_id': coco['batch']}, headers=headers())
    assert report.status_code == 200, report.text
    assert report.json()['staged_coconut'] == labels
    post(client, floor, movement(item, 10) | {'bag_label': 'C'})
    counted = dict(request_id=str(uuid4()), snapshot=stage.snapshot(stage.layers(db_cursor)), differences=[
        dict(lot_id=coco['mac']['id'], counted_lb=4, reason='Open bag', bag_label='C')])
    response = client.post('/ingredient-staging/count', json=counted, headers=headers(floor))
    assert response.status_code == 200, response.text
    assert [(r['bag_label'], r['remaining']) for r in stage.layers(db_cursor)] == [('b-02', 20), (' ALSO ', 10), ('C', 4)]


def test_staging_migrations_repeat_and_preserve_history(client, floor, db_cursor, items):
    migrations = ['160_ingredient_staging', '161_staging_counts', '162_staged_coconut',
                  '163_coconut_containers', '164_coconut_bag_checks']
    for _ in range(2):
        for name in migrations:
            db_cursor.execute(Path('migrations', name + '.sql').read_text())
    for name in reversed(migrations):
        for _ in range(2):
            db_cursor.execute(Path('migrations/down', name + '_down.sql').read_text())
    assert not stage.active(db_cursor)
    for table in ('ingredient_staging', 'staging_faults', 'staging_counts', 'staging_exposure', 'coconut_containers', 'coconut_bag_checks'):
        db_cursor.execute('SELECT to_regclass(%s) AS relation', (table,))
        assert db_cursor.fetchone()['relation'] is None
    for name in migrations:
        db_cursor.execute(Path('migrations', name + '.sql').read_text())
    post(client, floor, movement(items, 5))
    for name in reversed(migrations):
        db_cursor.execute(Path('migrations/down', name + '_down.sql').read_text())
    assert not stage.active(db_cursor)
    assert stage.layers(db_cursor)[0]['remaining'] == 5
    for name in migrations:
        db_cursor.execute(Path('migrations', name + '.sql').read_text())
    assert stage.active(db_cursor)
    assert stage.layers(db_cursor)[0]['remaining'] == 5


def test_michael_and_bag_identifiers(client, floor, items, db_cursor):
    lot = items['ingredient']['lot_id']
    db_cursor.execute("""UPDATE lots SET supplier_lot_code='S-01',received_at='2026-12-01 12:00Z'
                          WHERE id=%s""", (lot,))
    db_cursor.execute("INSERT INTO lot_supplier_codes(lot_id,supplier_lot_code) VALUES (%s,'S-02')", (lot,))
    response = client.post('/ingredient-staging', headers={'X-FL-Person':'Michael'}, json=movement(items, 2))
    assert response.status_code == 200, response.text
    rows = client.get('/ingredient-staging', headers=headers(floor)).json()['lots']
    row = next(r for r in rows if r['id'] == lot)
    assert row['supplier_lots'] == ['S-01', 'S-02']
    db_cursor.execute("""SELECT min(t.business_date) AS day FROM transactions t JOIN transaction_lines l
                         ON t.id=l.transaction_id WHERE t.type='receive' AND l.lot_id=%s""",(lot,))
    day = db_cursor.fetchone()['day']
    assert row['delivery_date'] == (day.isoformat() if day else '2026-12-01')


def test_nothing_staged_is_only_a_draft_note(client, floor, items, db_cursor):
    post(client, floor, movement(items, 5))
    post(client, floor, movement(items, 5, 'return'))
    ticket = prepare(client, 'make', body('make', items), floor)
    assert ticket['draft']['unstaged_lots']
    assert not ticket['draft']['shortages']
    done = commit(client, ticket, floor)
    assert done.status_code == 200, done.text
    assert not stage.differences(db_cursor)
    db_cursor.execute('SELECT 1 FROM shortage_flags WHERE transaction_id=%s', (done.json()['transaction_id'],))
    assert not db_cursor.fetchone()


@pytest.mark.parametrize('delta,highlight', [(24,False),(25,True),(501,True)])
def test_weekly_correction_posts_and_highlights(client, floor, items, db_cursor, delta, highlight):
    import weekly_view
    db_cursor.execute(Path('migrations/161_staging_counts.sql').read_text())
    lot = items['ingredient']['lot_id']
    data = dict(request_id=str(uuid4()), snapshot=stage.snapshot(stage.layers(db_cursor)),
                differences=[dict(lot_id=lot,counted_lb=delta,reason='Unrecorded bags')])
    for _ in range(2):
        saved = client.post('/ingredient-staging/count',headers=headers(floor),json=data)
        assert saved.status_code == 200, saved.text
    assert main.lot_on_hand(db_cursor, lot) == 100 + delta
    assert weekly_view.staging_highlight(delta, 100) == highlight
    assert not weekly_view.staging_highlight(25,250)


@pytest.mark.parametrize('actual',[7,12])
def test_void_weekly_delta_restores_staging(client, floor, actors, items, db_cursor, actual):
    db_cursor.execute(Path('migrations/161_staging_counts.sql').read_text())
    post(client, floor, movement(items, 10))
    lot = items['ingredient']['lot_id']
    data = dict(request_id=str(uuid4()), snapshot=stage.snapshot(stage.layers(db_cursor)),
                differences=[dict(lot_id=lot,counted_lb=actual,reason='Open bags recounted')])
    assert client.post('/ingredient-staging/count',headers=headers(floor),json=data).status_code == 200
    db_cursor.execute('SELECT transaction_id FROM staging_corrections WHERE lot_id=%s',(lot,))
    txn = db_cursor.fetchone()['transaction_id']
    assert client.post(f'/void/{txn}',json={'reason':'Counted wrong section'},
                       headers=headers(actors['owner']['key'])).status_code == 200
    assert sum(r['remaining'] for r in stage.layers(db_cursor)) == 10
    assert main.lot_on_hand(db_cursor,lot) == 100


def test_return_after_make_date_keeps_historical_label(client, floor, items, db_cursor):
    for name in ('161_staging_counts','162_staged_coconut'):
        db_cursor.execute(Path('migrations',name+'.sql').read_text())
    lot = items['ingredient']['lot_id']
    db_cursor.execute("UPDATE products SET name='Coconut '||name WHERE id=%s",(items['ingredient']['id'],))
    now = main.get_plant_now()
    placed = movement(items, 10) | {'happened_at':(now-timedelta(days=2)).isoformat(),'bag_label':'LATE'}
    post(client,floor,placed)
    post(client,floor,movement(items,10,'return') | {'bag_label':'LATE'})
    assert not stage.layers(db_cursor,lot_id=lot)
    ticket = prepare(client,'make',body('make',items) | {'occurred_at':(now-timedelta(days=1)).isoformat()},floor)
    txn = commit(client,ticket,floor).json()['transaction_id']
    assert stage.recall_batches(db_cursor,'LATE',None)[0]['transaction_id'] == txn
    exposure, = stage.batch_labels(db_cursor,[txn])
    assert exposure['possible_labels'] == ['LATE'] and exposure['quantity_lb'] is None


@pytest.mark.parametrize('staged', [0, 3, 10, 18, 110])
def test_whole_staging_lane_make_and_void(client, actors, people, db_cursor, items, staged):
    key = actors['floor']['key']
    auth = headers(key)
    for route in ('/ingredient-staging', '/coconut-containers'):
        assert client.get(route+'?availability_only=1', headers=auth).json() == {'available': False}
    for name in ('096_adjust_destinations', '116_stock_counts'):
        db_cursor.execute(Path('migrations', name+'.sql').read_text())
    before = prepare(client, 'make', body('make', items), key)
    for name in ('160_ingredient_staging', '161_staging_counts', '162_staged_coconut',
                 '163_coconut_containers', '164_coconut_bag_checks'):
        db_cursor.execute(Path('migrations', name+'.sql').read_text())
    if staged:
        post(client, key, movement(items, staged))
    lot = items['ingredient']['lot_id']
    book = main.lot_on_hand(db_cursor, lot)
    assert book == 100
    def remaining():
        return sum(row['remaining'] for row in stage.layers(db_cursor) if row['lot_id'] == lot)
    assert remaining() == staged
    ticket = prepare(client, 'make', body('make', items), key)
    assert not ticket['blockers']
    if not staged:
        assert not before['draft'].get('unstaged_lots')
        assert ticket['draft']['unstaged_lots']
        for field in ('input_plan', 'shortages', 'total_output_lb'):
            assert ticket['draft'][field] == before['draft'][field]
    result = commit(client, ticket, key)
    assert result.status_code == 200, result.text
    assert remaining() == max(0, staged-10)
    assert main.lot_on_hand(db_cursor, lot) == book-10
    txn = result.json()['transaction_id']
    void = client.post(f'/void/{txn}', json={'reason':'Wrong batch recorded'},
                       headers=headers(actors['owner']['key']))
    assert void.status_code == 200, void.text
    assert remaining() == staged
    assert main.lot_on_hand(db_cursor, lot) == book


@pytest.mark.parametrize('legacy', [False, True])
def test_shortage_with_another_product_staged_later(client, floor, items, db_cursor, legacy):
    from tests.test_formula_entry import product, bag
    other = bag(db_cursor, product(db_cursor, 'Other ingredient', 'ingredient'), 100, 1)
    post(client, floor, movement(items, 4))
    post(client, floor, movement(items, 5) | {'lot_id': other['id']})
    data = body('make', items)
    if legacy:
        data.pop('product_id')
        response = client.post('/make/commit', headers=headers(), json=data | {'product_name': items['batch']['name']})
    else:
        ticket = prepare(client, 'make', data, floor)
        assert [(r['lot_id'], r['quantity_lb']) for r in ticket['draft']['input_plan']] == [(items['ingredient']['lot_id'], 10)]
        response = commit(client, ticket, floor)
    assert response.status_code == 200, response.text
    assert response.json()['shortages'][0]['short_lb'] == 6


@pytest.mark.parametrize('pounds', ['0', '0.00004'])
def test_zero_rounded_make_draw_is_skipped(client, floor, items, db_cursor, pounds):
    from decimal import Decimal
    post(client, floor, movement(items, 18))
    db_cursor.execute("INSERT INTO transactions(type) VALUES ('make') RETURNING id")
    txn = db_cursor.fetchone()['id']
    stage.consume(db_cursor, txn, [(items['ingredient']['lot_id'], 'input', -Decimal(pounds))])
    db_cursor.execute('SELECT count(*) AS n FROM ingredient_staging WHERE transaction_id=%s', (txn,))
    assert db_cursor.fetchone()['n'] == 0
    assert stage.layers(db_cursor)[0]['remaining'] == 18
    assert not stage.differences(db_cursor)


@pytest.mark.parametrize('enabled', [False, True])
def test_formula_bag_precision_follows_staging_marker(client, floor, items, db_cursor, enabled):
    db_cursor.execute('UPDATE batch_formulas SET quantity_lb=33.3333 WHERE product_id=%s', (items['batch']['id'],))
    if not enabled:
        db_cursor.execute("DELETE FROM migration_markers WHERE name='160_ingredient_staging'")
    ticket = prepare(client, 'make', body('make', items) | {'formula_entry': True}, floor)
    bag, = ticket['draft']['formula_entry']['ingredients'][0]['bags']
    assert bag['quantity_lb'] == (33.3333 if enabled else 33.33)


@pytest.mark.parametrize('enabled', [False, True])
def test_ordinary_substitution_keeps_main_behavior(client, floor, actors, granola, db_cursor, enabled):
    from tests.test_formula_entry import bag
    if not enabled:
        db_cursor.execute("DELETE FROM migration_markers WHERE name='160_ingredient_staging'")
    other = bag(db_cursor, granola['syrup'], 50, 1)
    swap = dict(ingredient_product_id=granola['honey'], substitute_product_id=granola['syrup'],
                lot_id=granola['syrup_bag']['id'], reason_code='substituted', note='Bag used on floor')
    data = recipe(granola, substitutions=[swap], ingredient_lines=[dict(
        ingredient_product_id=granola['syrup'], bags=[dict(lot_id=other['id'], quantity_lb=40)])])
    ticket = confirmed(client, actors, data)
    assert record(client, actors, ticket).status_code == 200


@pytest.mark.parametrize('name,allowed', [('Arturo', True), ('Michael', True), ('Luz', False), ('Miriam', False)])
def test_staging_listing_reports_record_permission(client, floor, name, allowed):
    for suffix in ('', '?availability_only=1'):
        response = client.get('/ingredient-staging'+suffix, headers={'X-FL-Person': name})
        assert response.status_code == 200, response.text
        assert response.json()['available'] is True
        assert response.json()['can_stage'] is allowed


def test_make_saves_after_staging_undo_with_history(client, floor, items, db_cursor):
    post(client, floor, movement(items, 4))
    db_cursor.execute(Path('migrations/down/160_ingredient_staging_down.sql').read_text())
    assert client.get('/ingredient-staging?availability_only=1', headers=headers(floor)).json() == {'available': False}
    ticket = prepare(client, 'make', body('make', items), floor)
    assert not ticket['draft'].get('unstaged_lots')
    done = commit(client, ticket, floor)
    assert done.status_code == 200, done.text
    assert stage.layers(db_cursor)[0]['remaining'] == 4
    assert main.lot_on_hand(db_cursor, items['ingredient']['lot_id']) == 90


def staging_count(client, floor, items, db_cursor, actual, label=None):
    snapshot = client.get('/ingredient-staging', headers=headers(floor)).json()['snapshot']
    data = dict(request_id=str(uuid4()), snapshot=snapshot,
                differences=[dict(lot_id=items['ingredient']['lot_id'], bag_label=label,
                                  counted_lb=actual, reason='Open bags recounted')])
    response = client.post('/ingredient-staging/count', headers=headers(floor), json=data)
    assert response.status_code == 200, response.text
    assert client.post('/ingredient-staging/count', headers=headers(floor), json=data).json()['replayed']
    return response.json()['id']


def faulty_make(client, floor, items, legacy=False):
    data = body('make', items)
    if legacy:
        data.pop('product_id')
        return client.post('/make/commit', headers=headers(),
                           json=data | {'product_name': items['batch']['name']})
    return commit(client, prepare(client, 'make', data, floor), floor)


def break_staging_draw(monkeypatch, *, database_error=True, lot=None):
    original = stage.draw
    def fail(cur, *args, **kwargs):
        original(cur, *args, **kwargs)  # Fail after a partial use/exposure write.
        if lot is not None and args[0] != lot:
            return
        if database_error:
            cur.execute('SELECT 1/0')
        raise RuntimeError('staging draw failed')
    monkeypatch.setattr(stage, 'draw', fail)


@pytest.mark.parametrize('legacy', [False, True])
@pytest.mark.parametrize('database_error', [False, True])
def test_make_survives_staging_fault(client, floor, items, db_cursor, monkeypatch,
                                    actors, legacy, database_error):
    from decimal import Decimal
    for name in ('161_staging_counts', '162_staged_coconut'):
        db_cursor.execute(Path('migrations', name+'.sql').read_text())
    db_cursor.execute("UPDATE products SET name='Coconut '||name WHERE id=%s", (items['ingredient']['id'],))
    post(client, floor, movement(items, 18) | {'bag_label': 'EXACT bag Label'})
    # Include a second ingredient, even though its draw is never reached.
    from tests.test_formula_entry import product, bag
    other = bag(db_cursor, product(db_cursor, 'Other ingredient', 'ingredient'), 100, 1)
    db_cursor.execute('SELECT product_id FROM lots WHERE id=%s', (other['id'],))
    other_product = db_cursor.fetchone()['product_id']
    db_cursor.execute('INSERT INTO batch_formulas(product_id,ingredient_product_id,quantity_lb) VALUES (%s,%s,5)',
                      (items['batch']['id'], other_product))
    break_staging_draw(monkeypatch, database_error=database_error, lot=items['ingredient']['lot_id'])
    done = faulty_make(client, floor, items, legacy)
    assert done.status_code == 200, done.text
    txn = done.json()['transaction_id']
    assert main.lot_on_hand(db_cursor, items['ingredient']['lot_id']) == 90
    assert main.lot_on_hand(db_cursor, other['id']) == 95
    db_cursor.execute('SELECT ingredient_lot_id,quantity_lb FROM ingredient_lot_consumption WHERE transaction_id=%s', (txn,))
    expected = {items['ingredient']['lot_id']: Decimal('10'), other['id']: Decimal('5')}
    assert {r['ingredient_lot_id']: r['quantity_lb'] for r in db_cursor.fetchall()} == expected
    db_cursor.execute('SELECT lot_id,quantity_lb FROM transaction_lines WHERE transaction_id=%s', (txn,))
    ledger = {r['lot_id']: r['quantity_lb'] for r in db_cursor.fetchall()}
    assert ledger == {**{lot: -lb for lot, lb in expected.items()}, done.json()['lot_id']: Decimal('10')}
    db_cursor.execute('SELECT l.lot_id,l.quantity_lb FROM trace_event_lots l JOIN trace_events e ON e.id=l.trace_event_id WHERE e.transaction_id=%s', (txn,))
    assert {r['lot_id']: r['quantity_lb'] for r in db_cursor.fetchall()} == ledger
    db_cursor.execute('SELECT * FROM staging_faults WHERE transaction_id=%s', (txn,))
    fault, = db_cursor.fetchall()
    assert {r['lot_id']: Decimal(r['pounds']) for r in fault['inputs']} == expected
    assert fault['possible_labels'] == {str(items['ingredient']['lot_id']): ['EXACT bag Label'], str(other['id']): []}
    assert ('division by zero' if database_error else 'staging draw failed') in fault['error']
    db_cursor.execute('SELECT occurred_at FROM transactions WHERE id=%s', (txn,))
    assert fault['make_at'] == db_cursor.fetchone()['occurred_at']
    for table in ('ingredient_staging', 'staging_exposure', 'staging_differences'):
        db_cursor.execute(f'SELECT 1 FROM {table} WHERE transaction_id=%s', (txn,))
        assert not db_cursor.fetchone()
    assert stage.layers(db_cursor)[0]['remaining'] == 18
    listed = client.get('/ingredient-staging', headers=headers(floor)).json()['faults']
    assert [r['transaction_id'] for r in listed] == [txn]
    void = client.post(f'/void/{txn}', json={'reason': 'Wrong batch recorded'},
                       headers=headers(actors['owner']['key']))
    assert void.status_code == 200, void.text
    assert not client.get('/ingredient-staging', headers=headers(floor)).json()['faults']
    db_cursor.execute('SELECT count(*) AS n FROM staging_faults WHERE transaction_id=%s', (txn,))
    assert db_cursor.fetchone()['n'] == 1


def test_staging_fault_keeps_null_when_labels_cannot_be_read(client, floor, items, db_cursor, monkeypatch):
    for name in ('161_staging_counts', '162_staged_coconut'):
        db_cursor.execute(Path('migrations', name+'.sql').read_text())
    ticket = prepare(client, 'make', body('make', items), floor)
    def fail_labels(cur, *args, **kwargs):
        cur.execute('SELECT 1/0')
    def fail_draw(cur, *args, **kwargs):
        patch.setattr(stage, 'layers', fail_labels)
        raise RuntimeError('staging draw failed')
    with monkeypatch.context() as patch:
        patch.setattr(stage, 'draw', fail_draw)
        done = commit(client, ticket, floor)
    assert done.status_code == 200, done.text
    assert main.lot_on_hand(db_cursor, items['ingredient']['lot_id']) == 90
    db_cursor.execute('SELECT possible_labels IS NULL AS unknown,inputs FROM staging_faults WHERE transaction_id=%s',
                      (done.json()['transaction_id'],))
    fault, = db_cursor.fetchall()
    assert fault['unknown']
    assert fault['inputs'][0]['lot_id'] == items['ingredient']['lot_id']


@pytest.mark.parametrize('legacy', [False, True])
def test_make_survives_fault_insert_failure(client, floor, items, db_cursor, monkeypatch, legacy):
    post(client, floor, movement(items, 18))
    break_staging_draw(monkeypatch)
    db_cursor.execute("""CREATE FUNCTION pg_temp.reject_staging_fault() RETURNS trigger LANGUAGE plpgsql AS $$
        BEGIN RAISE EXCEPTION 'fault insert failed'; END $$;
        CREATE TRIGGER reject_staging_fault BEFORE INSERT ON staging_faults
        FOR EACH ROW EXECUTE FUNCTION pg_temp.reject_staging_fault()""")
    done = faulty_make(client, floor, items, legacy)
    assert done.status_code == 200, done.text
    assert main.lot_on_hand(db_cursor, items['ingredient']['lot_id']) == 90
    db_cursor.execute('SELECT 1 FROM staging_faults')
    assert not db_cursor.fetchone()
    assert stage.layers(db_cursor)[0]['remaining'] == 18


def test_staging_fault_make_is_undrawn_for_weekly_count(client, floor, items, db_cursor, monkeypatch):
    db_cursor.execute(Path('migrations/161_staging_counts.sql').read_text())
    post(client, floor, movement(items, 18))
    with monkeypatch.context() as patch:
        break_staging_draw(patch)
        done = faulty_make(client, floor, items)
    assert done.status_code == 200, done.text
    txn = done.json()['transaction_id']
    lot = items['ingredient']['lot_id']
    assert stage.undrawn_makes(db_cursor, stage.layers(db_cursor), lot) == [
        {'transaction_id': txn, 'undrawn_lb': 10}]
    staging_count(client, floor, items, db_cursor, 8)
    assert main.lot_on_hand(db_cursor, lot) == 90
    assert sum(r['remaining'] for r in stage.layers(db_cursor)) == 8
    db_cursor.execute('SELECT 1 FROM staging_corrections WHERE lot_id=%s', (lot,))
    assert not db_cursor.fetchone()
    # A weekly count does not claim that the failed staging record was repaired.
    assert client.get('/ingredient-staging', headers=headers(floor)).json()['faults'][0]['transaction_id'] == txn


def test_160_undo_reapply_preserves_fault_only_history(client, floor, items, db_cursor, monkeypatch):
    break_staging_draw(monkeypatch)
    done = faulty_make(client, floor, items)
    assert done.status_code == 200, done.text
    db_cursor.execute('SELECT * FROM staging_faults')
    original, = db_cursor.fetchall()
    assert original['possible_labels'] is None
    db_cursor.execute("SELECT relrowsecurity FROM pg_class WHERE oid='staging_faults'::regclass")
    assert db_cursor.fetchone()['relrowsecurity']
    db_cursor.execute("""SELECT 1 FROM pg_class c CROSS JOIN LATERAL aclexplode(c.relacl) a
        LEFT JOIN pg_roles r ON r.oid=a.grantee
        WHERE c.oid='staging_faults'::regclass
          AND (a.grantee=0 OR r.rolname IN ('anon','authenticated'))""")
    assert not db_cursor.fetchone()
    for _ in range(2):
        db_cursor.execute(Path('migrations/down/160_ingredient_staging_down.sql').read_text())
        assert not stage.active(db_cursor)
        db_cursor.execute('SELECT * FROM staging_faults')
        assert db_cursor.fetchall() == [original]
    for _ in range(2):
        db_cursor.execute(Path('migrations/160_ingredient_staging.sql').read_text())
        assert stage.active(db_cursor)
        db_cursor.execute('SELECT * FROM staging_faults')
        assert db_cursor.fetchall() == [original]


@pytest.mark.parametrize('make_first', [False, True])
def test_weekly_count_explains_backdated_undrawn_make(client, floor, items, db_cursor, make_first):
    db_cursor.execute(Path('migrations/161_staging_counts.sql').read_text())
    data = body('make', items) | {'occurred_at': (main.get_plant_now()-timedelta(hours=3)).isoformat()}
    def make():
        done = commit(client, prepare(client, 'make', data, floor), floor)
        assert done.status_code == 200, done.text
    if make_first:
        make()
    post(client, floor, movement(items, 18))
    if not make_first:
        make()
    lot = items['ingredient']['lot_id']
    assert main.lot_on_hand(db_cursor, lot) == 90
    assert stage.layers(db_cursor)[0]['remaining'] == 18
    staging_count(client, floor, items, db_cursor, 8)
    assert main.lot_on_hand(db_cursor, lot) == 90
    assert sum(r['remaining'] for r in stage.layers(db_cursor)) == 8
    db_cursor.execute('SELECT 1 FROM staging_corrections WHERE lot_id=%s', (lot,))
    assert not db_cursor.fetchone()
    # The same Make cannot explain a second discrepancy.
    staging_count(client, floor, items, db_cursor, 6)
    assert main.lot_on_hand(db_cursor, lot) == 88


def test_explained_count_void_restores_staging_and_stock(client, floor, actors, items, db_cursor):
    db_cursor.execute(Path('migrations/161_staging_counts.sql').read_text())
    post(client, floor, movement(items, 18))
    data = body('make', items) | {'occurred_at': (main.get_plant_now()-timedelta(hours=3)).isoformat()}
    done = commit(client, prepare(client, 'make', data, floor), floor)
    assert done.status_code == 200, done.text
    lot = items['ingredient']['lot_id']
    count = staging_count(client, floor, items, db_cursor, 6)
    assert main.lot_on_hand(db_cursor, lot) == 88
    assert sum(r['remaining'] for r in stage.layers(db_cursor)) == 6
    db_cursor.execute('SELECT transaction_id FROM staging_corrections WHERE count_id=%s', (count,))
    correction = db_cursor.fetchone()['transaction_id']
    response = client.post(f'/void/{correction}', json={'reason': 'Wrong bags counted'}, headers=headers(actors['owner']['key']))
    assert response.status_code == 200, response.text
    assert main.lot_on_hand(db_cursor, lot) == 90
    assert sum(r['remaining'] for r in stage.layers(db_cursor)) == 18
    staging_count(client, floor, items, db_cursor, 8)
    assert main.lot_on_hand(db_cursor, lot) == 90


def test_staging_count_keeps_whole_lot_book_balances(client, floor, items, db_cursor):
    db_cursor.execute(Path('migrations/161_staging_counts.sql').read_text())
    post(client, floor, movement(items, 28))
    assert commit(client, prepare(client, 'make', body('make', items), floor), floor).status_code == 200
    staging_count(client, floor, items, db_cursor, 8)
    lot = items['ingredient']['lot_id']
    db_cursor.execute('SELECT expected_lb,counted_lb,reason FROM stock_counts WHERE lot_id=%s', (lot,))
    row, = db_cursor.fetchall()
    assert (row['expected_lb'], row['counted_lb']) == (90, 80)
    assert row['reason'].startswith('Staging count')


def test_count_explanation_follows_make_void_and_reentry(client, floor, actors, items, db_cursor):
    db_cursor.execute(Path('migrations/161_staging_counts.sql').read_text())
    post(client, floor, movement(items, 18))
    data = body('make', items) | {'occurred_at': (main.get_plant_now()-timedelta(hours=3)).isoformat()}
    first = commit(client, prepare(client, 'make', data, floor), floor).json()['transaction_id']
    staging_count(client, floor, items, db_cursor, 8)
    response = client.post(f'/void/{first}', json={'reason': 'Wrong run recorded'}, headers=headers(actors['owner']['key']))
    assert response.status_code == 200, response.text
    assert sum(r['remaining'] for r in stage.layers(db_cursor)) == 18
    assert main.lot_on_hand(db_cursor, items['ingredient']['lot_id']) == 100
    staging_count(client, floor, items, db_cursor, 18)
    assert commit(client, prepare(client, 'make', data, floor), floor).status_code == 200
    staging_count(client, floor, items, db_cursor, 8)
    assert sum(r['remaining'] for r in stage.layers(db_cursor)) == 8
    assert main.lot_on_hand(db_cursor, items['ingredient']['lot_id']) == 90


def test_prior_days_make_does_not_explain_new_placement(client, floor, items, db_cursor):
    db_cursor.execute(Path('migrations/161_staging_counts.sql').read_text())
    earlier = main.get_plant_now()-timedelta(days=2)
    db_cursor.execute("INSERT INTO transactions(type,timestamp,occurred_at) VALUES ('make',%s,%s) RETURNING id", (earlier,earlier))
    txn = db_cursor.fetchone()['id']
    lot = items['ingredient']['lot_id']
    db_cursor.execute('INSERT INTO transaction_lines(transaction_id,product_id,lot_id,quantity_lb) VALUES (%s,%s,%s,-10)',
                      (txn,items['ingredient']['id'],lot))
    post(client, floor, movement(items, 18))
    staging_count(client, floor, items, db_cursor, 8)
    assert main.lot_on_hand(db_cursor, lot) == 80


def test_count_explanation_does_not_invent_coconut_batch_label(client, floor, items, db_cursor):
    for name in ('161_staging_counts', '162_staged_coconut'):
        db_cursor.execute(Path('migrations', name+'.sql').read_text())
    db_cursor.execute("UPDATE products SET name='Coconut '||name WHERE id=%s", (items['ingredient']['id'],))
    post(client, floor, movement(items, 18) | {'bag_label': 'READ-ON-BAG'})
    data = body('make', items) | {'occurred_at': (main.get_plant_now()-timedelta(hours=3)).isoformat()}
    done = commit(client, prepare(client, 'make', data, floor), floor)
    assert done.status_code == 200, done.text
    txn = done.json()['transaction_id']
    assert not stage.batch_labels(db_cursor, [txn])
    staging_count(client, floor, items, db_cursor, 8, label='READ-ON-BAG')
    assert not stage.batch_labels(db_cursor, [txn])
    assert main.lot_on_hand(db_cursor, items['ingredient']['lot_id']) == 90


def set_ingredient_book(cur, items, pounds):
    lot = items['ingredient']['lot_id']
    cur.execute("INSERT INTO transactions(type,notes) VALUES ('adjust','Fixture balance') RETURNING id")
    txn = cur.fetchone()['id']
    cur.execute("""INSERT INTO transaction_lines(transaction_id,product_id,lot_id,quantity_lb)
                   SELECT %s,product_id,id,%s FROM lots WHERE id=%s""", (txn, pounds-100, lot))


def test_overbook_staging_count_keeps_observation_for_whole_lot_review(client, floor, items, db_cursor):
    db_cursor.execute(Path('migrations/161_staging_counts.sql').read_text())
    lot = items['ingredient']['lot_id']
    set_ingredient_book(db_cursor, items, 5)
    assert post(client, floor, movement(items, 20))['over_book_lb'] == 15
    data = dict(request_id=str(uuid4()), snapshot=stage.snapshot(stage.layers(db_cursor)),
                differences=[dict(lot_id=lot, counted_lb=0, reason='Nothing in staging')])
    for replayed in (False, True):
        response = client.post('/ingredient-staging/count', headers=headers(floor), json=data)
        assert response.status_code == 200
        saved = response.json()
        assert saved['replayed'] is replayed
        assert main.lot_on_hand(db_cursor, lot) == 5
        assert not stage.layers(db_cursor, lot_id=lot)
        assert saved['pending_lot_ids'] == [lot]
        db_cursor.execute('SELECT 1 FROM staging_corrections WHERE count_id=%s', (saved['id'],))
        assert not db_cursor.fetchone()
        listing = client.get('/stock-counts', headers=headers(floor)).json()
        review, = listing['staging_reviews']
        assert (review['count_id'], review['lot_id']) == (saved['id'], lot)
        assert (review['book_lb'], review['staged_lb'], review['observed_lb'], review['delta_lb']) == (5, 20, 0, -20)
        assert review['reason'] == 'Nothing in staging'
        assert not listing['counts']


def test_whole_lot_count_resolves_once_and_void_reopens_review(client, floor, actors, items, db_cursor):
    from tests.test_stock_counts import count, same

    db_cursor.execute(Path('migrations/161_staging_counts.sql').read_text())
    lot = items['ingredient']['lot_id']
    set_ingredient_book(db_cursor, items, 5)
    post(client, floor, movement(items, 20))
    first = staging_count(client, floor, items, db_cursor, 0)

    def reviews(show='open'):
        return client.get('/stock-counts?show='+show, headers=headers(floor)).json()['staging_reviews']

    # Revising the observation cannot add back stock that was never deducted.
    second = staging_count(client, floor, items, db_cursor, 3)
    assert [r['count_id'] for r in reviews()] == [second, first]
    assert main.lot_on_hand(db_cursor, lot) == 5
    prepared, done = count(client, items, 4, floor)
    assert commit(client, prepared, floor).json()['replayed']
    assert main.lot_on_hand(db_cursor, lot) == 4
    assert not reviews()
    assert len({r['resolved_by_count'] for r in reviews('all')}) == 1
    txn = done['transaction_id']
    owner = headers(actors['owner']['key'])
    void = client.post(f'/void/{txn}', json={'reason': 'Counted the wrong shelf'}, headers=owner)
    assert void.status_code == 200
    assert [r['count_id'] for r in reviews()] == [second, first]
    assert main.lot_on_hand(db_cursor, lot) == 5
    assert sum(r['remaining'] for r in stage.layers(db_cursor)) == 3
    # A real whole-lot count can also match and resolve without an adjustment.
    matched = same(client, items, 5)
    assert matched.status_code == 201
    assert not reviews()
    assert {r['resolved_by_count'] for r in reviews('all')} == {matched.json()['count']['id']}
    assert main.lot_on_hand(db_cursor, lot) == 5


def test_pending_lot_does_not_block_normal_lot_or_its_void_and_restore(client, floor, actors, items, db_cursor):
    from tests.test_write_tickets_part2 import seed

    db_cursor.execute(Path('migrations/161_staging_counts.sql').read_text())
    other = seed(db_cursor)
    lot, normal = items['ingredient']['lot_id'], other['ingredient']['lot_id']
    for item, pounds in ((items, 5), (other, 30)):
        set_ingredient_book(db_cursor, item, pounds)
        post(client, floor, movement(item, 20))
    data = dict(request_id=str(uuid4()), snapshot=stage.snapshot(stage.layers(db_cursor)),
                differences=[dict(lot_id=l, counted_lb=0, reason='Empty shelf') for l in (lot, normal)])
    response = client.post('/ingredient-staging/count', headers=headers(floor), json=data)
    assert response.json()['pending_lot_ids'] == [lot]
    assert main.lot_on_hand(db_cursor, lot) == 5
    assert main.lot_on_hand(db_cursor, normal) == 10
    row, = client.get('/stock-counts', headers=headers(floor)).json()['counts']
    assert (row['lot_id'], row['expected_lb'], row['counted_lb']) == (normal, 30, 10)
    for event, book, staged in [('void', 30, 20), ('restore', 10, 0)]:
        response = client.post(f"/records/transactions/{row['transaction_id']}/corrections",
                               json={'event_type': event, 'reason': 'Rechecked the shelf'}, headers=headers(actors['owner']['key']))
        assert response.status_code == 200
        assert main.lot_on_hand(db_cursor, normal) == book
        assert sum(r['remaining'] for r in stage.layers(db_cursor, lot_id=normal)) == staged
        assert not stage.layers(db_cursor, lot_id=lot)
        assert main.lot_on_hand(db_cursor, lot) == 5


@pytest.mark.parametrize('added,expected_book,pending', [(4, 5, True), (5, 0, False)])
def test_net_labels_and_partial_make_before_deferring(client, floor, items, db_cursor, added, expected_book, pending):
    for name in ('161_staging_counts', '162_staged_coconut'):
        db_cursor.execute(Path('migrations', name+'.sql').read_text())
    lot = items['ingredient']['lot_id']
    db_cursor.execute("UPDATE products SET name='Coconut '||name WHERE id=%s", (items['ingredient']['id'],))
    set_ingredient_book(db_cursor, items, 15)
    post(client, floor, movement(items, 20) | {'bag_label': 'A'})
    made = body('make', items) | {'occurred_at': (main.get_plant_now()-timedelta(hours=1)).isoformat()}
    assert commit(client, prepare(client, 'make', made, floor), floor).status_code == 200
    assert main.lot_on_hand(db_cursor, lot) == 5
    data = dict(request_id=str(uuid4()), snapshot=stage.snapshot(stage.layers(db_cursor)),
                differences=[dict(lot_id=lot, bag_label='A', counted_lb=0, reason='A used up'),
                             dict(lot_id=lot, bag_label='B', counted_lb=added, reason='B still here')])
    result = client.post('/ingredient-staging/count', headers=headers(floor), json=data).json()
    assert result['pending_lot_ids'] == ([lot] if pending else [])
    assert main.lot_on_hand(db_cursor, lot) == expected_book
    assert [(r['bag_label'], r['remaining']) for r in stage.layers(db_cursor)] == [('B', added)]
    if pending:
        row, = client.get('/stock-counts', headers=headers(floor)).json()['staging_reviews']
        assert (row['staged_lb'], row['observed_lb'], row['delta_lb']) == (20, 4, -6)


@pytest.mark.parametrize('matched', [True, False])
def test_whole_lot_draft_from_before_a_staging_review_is_stale(client, floor, items, db_cursor, matched):
    from tests.test_stock_counts import body as full_count, same

    db_cursor.execute(Path('migrations/161_staging_counts.sql').read_text())
    set_ingredient_book(db_cursor, items, 5)
    post(client, floor, movement(items, 20))
    if matched:
        draft = client.post('/adjust/prepare', headers=headers(floor), json=full_count(items, 5))
        seen = draft.json()['detail']['movements']
    else:
        ticket = prepare(client, 'adjust', full_count(items, 3), floor)
    staging_count(client, floor, items, db_cursor, 0)
    result = same(client, items, 5, movements=seen) if matched else commit(client, ticket, floor)
    assert result.status_code == 409 and 'COUNT_BOOK_CHANGED' in result.text
    assert main.lot_on_hand(db_cursor, items['ingredient']['lot_id']) == 5
    assert len(client.get('/stock-counts', headers=headers(floor)).json()['staging_reviews']) == 1


def weekly_draft(client, floor, items, pounds):
    view = client.get('/ingredient-staging', headers=headers(floor)).json()
    return dict(request_id=str(uuid4()), snapshot=view['snapshot'],
                differences=[dict(lot_id=items['ingredient']['lot_id'], counted_lb=pounds,
                                  reason='Rechecked location')])


@pytest.mark.parametrize('resolution', ['match', 'adjust', 'void'])
def test_stale_weekly_form_cannot_double_count_a_recount(client, floor, items, db_cursor, actors, resolution):
    from tests.test_stock_counts import count, same

    db_cursor.execute(Path('migrations/161_staging_counts.sql').read_text())
    set_ingredient_book(db_cursor, items, 5)
    post(client, floor, movement(items, 20))
    staging_count(client, floor, items, db_cursor, 0)
    data = weekly_draft(client, floor, items, 3)
    if resolution == 'match':
        assert same(client, items, 5).status_code == 201
    else:
        _, done = count(client, items, 3, floor)
        if resolution == 'void':
            data = weekly_draft(client, floor, items, 3)
            res = client.post(f"/void/{done['transaction_id']}", headers=headers(actors['owner']['key']),
                              json={'reason': 'Wrong shelf'})
            assert res.status_code == 200
    result = client.post('/ingredient-staging/count', headers=headers(floor), json=data)
    assert result.status_code == 409
    assert main.lot_on_hand(db_cursor, items['ingredient']['lot_id']) == (3 if resolution == 'adjust' else 5)
    assert not stage.layers(db_cursor)


def test_count_below_staged_amount_waits_for_location_then_new_whole_count(client, floor, items, db_cursor):
    from tests.test_stock_counts import same

    db_cursor.execute(Path('migrations/161_staging_counts.sql').read_text())
    set_ingredient_book(db_cursor, items, 5)
    post(client, floor, movement(items, 20))
    staging_count(client, floor, items, db_cursor, 10)
    assert same(client, items, 5).status_code == 201
    assert len(client.get('/stock-counts', headers=headers(floor)).json()['staging_reviews']) == 1
    saved = client.post('/ingredient-staging/count', headers=headers(floor), json=weekly_draft(client, floor, items, 5))
    assert saved.status_code == 200
    assert main.lot_on_hand(db_cursor, items['ingredient']['lot_id']) == 5
    assert sum(r['remaining'] for r in stage.layers(db_cursor)) == 5
    assert client.get('/stock-counts', headers=headers(floor)).json()['staging_reviews']
    assert same(client, items, 5).status_code == 201
    assert not client.get('/stock-counts', headers=headers(floor)).json()['staging_reviews']


@pytest.mark.parametrize('source_pending', [True, False])
def test_merge_waits_for_whole_lot_count_on_either_lot(client, floor, actors, items, db_cursor, source_pending):
    from tests.test_stock_counts import count

    db_cursor.execute(Path('migrations/161_staging_counts.sql').read_text())
    set_ingredient_book(db_cursor, items, 5)
    post(client, floor, movement(items, 20))
    staging_count(client, floor, items, db_cursor, 0)
    lot = items['ingredient']['lot_id']
    db_cursor.execute('INSERT INTO lots(product_id,lot_code) VALUES (%s,%s) RETURNING id',
                      (items['ingredient']['id'], uuid4().hex.upper()))
    other = db_cursor.fetchone()['id']
    data = dict(source_lot_id=lot if source_pending else other, target_lot_id=other if source_pending else lot,
                reason='Two labels on the same shelf')
    owner = headers(actors['owner']['key'])
    refused = client.post('/admin/lots/merge', json=data, headers=owner)
    assert refused.status_code == 409 and 'STAGING_RECOUNT_REQUIRED' in refused.text
    assert main.lot_on_hand(db_cursor, lot) == 5
    count(client, items, 4, floor)
    assert client.post('/admin/lots/merge', json=data, headers=owner).status_code == 200
    assert main.lot_on_hand(db_cursor, data['target_lot_id']) == 4
    assert not client.get('/stock-counts', headers=headers(floor)).json()['staging_reviews']


@pytest.mark.parametrize('matched', [False, True])
def test_whole_count_invalidates_weekly_draft_even_without_pending_review(client, floor, items, db_cursor, matched):
    from tests.test_stock_counts import count, same

    db_cursor.execute(Path('migrations/161_staging_counts.sql').read_text())
    post(client, floor, movement(items, 20))
    data = weekly_draft(client, floor, items, 10)
    if matched:
        assert same(client, items, 100).status_code == 201
    else:
        count(client, items, 90, floor)
    result = client.post('/ingredient-staging/count', headers=headers(floor), json=data)
    assert main.lot_on_hand(db_cursor, items['ingredient']['lot_id']) == (100 if matched else 90)
    assert result.status_code == 409
    assert sum(r['remaining'] for r in stage.layers(db_cursor)) == 20


@pytest.mark.parametrize('via_corrections', [False, True])
@pytest.mark.parametrize('void_target', ['count', 'make'])
def test_void_cannot_reopen_staging_review_on_merged_source(client, floor, actors, items, db_cursor,
                                                           via_corrections, void_target):
    from tests.test_stock_counts import count, same

    db_cursor.execute(Path('migrations/161_staging_counts.sql').read_text())
    set_ingredient_book(db_cursor, items, 15 if void_target == 'make' else 5)
    post(client, floor, movement(items, 20))
    if void_target == 'make':
        done = commit(client, prepare(client, 'make', body('make', items), floor), floor).json()
        assert sum(r['remaining'] for r in stage.layers(db_cursor)) == 10
    staging_count(client, floor, items, db_cursor, 0)
    assert client.get('/stock-counts', headers=headers(floor)).json()['staging_reviews']
    if void_target == 'make':
        assert same(client, items, 5).status_code == 201
        expected = 5
    else:
        _, done = count(client, items, 4, floor)
        expected = 4
    txn = done['transaction_id']
    db_cursor.execute('INSERT INTO lots(product_id,lot_code) VALUES (%s,%s) RETURNING id',
                      (items['ingredient']['id'], uuid4().hex.upper()))
    survivor = db_cursor.fetchone()['id']
    merge = dict(source_lot_id=items['ingredient']['lot_id'], target_lot_id=survivor,
                 reason='Two labels on the same shelf')
    owner = headers(actors['owner']['key'])
    assert client.post('/admin/lots/merge', json=merge, headers=owner).status_code == 200
    if via_corrections:
        result = client.post(f'/records/transactions/{txn}/corrections',
                             json={'event_type': 'void', 'reason': 'Wrong quantity'}, headers=owner)
    else:
        result = client.post(f'/void/{txn}', json={'reason': 'Wrong quantity'}, headers=owner)
    assert not client.get('/stock-counts', headers=headers(floor)).json()['staging_reviews']
    assert result.status_code == 409 and 'STAGING_RECOUNT_MERGED' in result.text
    assert main.lot_on_hand(db_cursor, survivor) == expected
    assert not stage.layers(db_cursor)
    assert same(client, {'ingredient': {'lot_id': survivor}}, expected).status_code == 201
