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
    monkeypatch.setenv('STAGING_BACKUP_ACTOR_ID', str(backup))
    post(client, key, movement(items, 1))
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


def test_keep_yoshon_shortage_in_its_section(client, world, floor):
    for name, qty in [('reg', 25), ('ek', 2)]:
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
                lot_id=syrup, reason_code='substituted')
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
