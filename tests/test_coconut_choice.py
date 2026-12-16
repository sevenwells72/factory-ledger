"""Macaroon or Medium Desiccated coconut in a granola Make (card A03, Michael 2026-12-16).

Real HTTP prepare/commit against the local test database: the Make starts on the coconut of
the previous granola Make, one choice switches it, and what posts (lots, shortages, voids,
trace, weekly view, nightly check) is the coconut really used. Coconut batches never switch.
"""
from datetime import timedelta

import pytest

import coconut_choice
import main
import reconciliation
import shift_summary
import weekly_view
from tests.test_actor_attribution import actors, client  # noqa: F401
from tests.test_formula_entry import (body, bag, card, confirmed, consumed, line, prepare, product, recipe_line,
                                      record, shift_flags)
from tests.test_write_tickets import commit, headers, posted_count, ticket_row

pytestmark = pytest.mark.db


@pytest.fixture
def coco(db_cursor):
    """Two-pan granola: 80 lb oats + 20 lb Macaroon per pan. Each coconut: a small old lot and a big newer one."""
    cur = db_cursor
    ids = {}
    for code in coconut_choice.TYPES:
        cur.execute('SELECT id FROM products WHERE odoo_code=%s', (code,))
        row = cur.fetchone()
        ids[code] = row['id'] if row else product(cur, f'Coconut {code} Desiccated', 'ingredient', code=code)
    macaroon, medium = ids[coconut_choice.MACAROON_CODE], ids[coconut_choice.MEDIUM_CODE]
    # Only this test's lots count: merged lots are never offered.
    cur.execute("UPDATE lots SET status='merged' WHERE product_id=ANY(%s)", ([macaroon, medium],))
    batch, oats = product(cur, 'Granola', 'batch', 100), product(cur, 'Plain Oats', 'ingredient')
    recipe_line(cur, batch, oats, 80)
    recipe_line(cur, batch, macaroon, 20)
    return {'batch': batch, 'oats': oats, 'macaroon': macaroon, 'medium': medium,
            'oats_bag': bag(cur, oats, 5000, 10),
            'mac_old': bag(cur, macaroon, 10, 40), 'mac': bag(cur, macaroon, 1000, 20),
            'med_old': bag(cur, medium, 15, 50), 'med': bag(cur, medium, 900, 30)}


def made_with(cur, batch, *coconuts, days_ago=0.0, kind='make'):
    """A granola Make already on the books that used these (product, lot, lb)."""
    at = main.get_plant_now() - timedelta(days=days_ago)
    cur.execute('INSERT INTO lots(product_id,lot_code) SELECT %s,%s || (SELECT count(*) FROM lots) RETURNING id',
                (batch, 'COCO-OUT-'))
    out = cur.fetchone()['id']
    cur.execute("INSERT INTO transactions(type,notes,occurred_at) VALUES (%s,'coconut fixture',%s) RETURNING id", (kind, at))
    tx = cur.fetchone()['id']
    for pid, lot_id, lb in [(batch, out, 100)] + [(p, lot['id'], -lb) for p, lot, lb in coconuts]:
        cur.execute('INSERT INTO transaction_lines(transaction_id,product_id,lot_id,quantity_lb) VALUES (%s,%s,%s,%s)',
                    (tx, pid, lot_id, lb))
    return tx


def coconut_card(prepared):
    return next(i for i in prepared['draft']['formula_entry']['ingredients'] if i.get('coconut'))


def rows(cur, tx):
    cur.execute('''SELECT ingredient_product_id,substitute_product_id,lot_id,reason_code,note
                   FROM transaction_substitutions WHERE transaction_id=%s''', (tx,))
    return [dict(r) for r in cur.fetchall()]


def test_starts_on_the_coconut_of_the_previous_granola_make(client, db_cursor, actors, coco):
    made_with(db_cursor, coco['batch'], (coco['macaroon'], coco['mac'], 5), days_ago=0.02)
    item = coconut_card(prepare(client, actors, body(coco)))
    assert item['product_id'] == coco['macaroon'] and item['coconut']['from_last_make'] is True
    made_with(db_cursor, coco['batch'], (coco['medium'], coco['med'], 5), days_ago=0.01)
    prepared = prepare(client, actors, body(coco))
    item = coconut_card(prepared)
    assert item['product_id'] == coco['medium'] and item['coconut']['recipe_type'] == 'MACAROON'
    assert item['standard_lb'] == item['entered_lb'] == 40 and item['difference_pct'] == 0
    # The oldest lot of THIS coconut that covers the whole 40 lb, and its older leftover is named.
    assert [(b['lot_id'], b['quantity_lb'], b['confirmed']) for b in item['bags']] == [(coco['med']['id'], 40.0, False)]
    older = [w for w in prepared['warnings'] if w['code'] == 'OLDER_LOT_LEFTOVER']
    assert [w['refs']['lot_id'] for w in older] == [coco['med_old']['id']]
    # Both coconuts are on the card, each with its type; the chosen one first.
    assert [(c['lot_id'], c['coconut_type']) for c in item['candidates']] == [
        (coco['med_old']['id'], 'MEDIUM'), (coco['med']['id'], 'MEDIUM'),
        (coco['mac_old']['id'], 'MACAROON'), (coco['mac']['id'], 'MACAROON')]
    assert sum(1 for i in prepared['draft']['formula_entry']['ingredients'] if i.get('coconut')) == 1
    assert not [w for w in prepared['warnings'] if w['requires_ack']]       # nothing to tick, no reason to give


def test_voided_makes_other_entries_and_coconut_batches_do_not_set_the_start(client, db_cursor, actors, coco):
    made_with(db_cursor, coco['batch'], (coco['medium'], coco['med'], 5), days_ago=0.03)
    voided = made_with(db_cursor, coco['batch'], (coco['macaroon'], coco['mac'], 5), days_ago=0.02)
    sweet = product(db_cursor, 'Batch Coconut Toasted Sweetened', 'batch', 312)
    made_with(db_cursor, sweet, (coco['macaroon'], coco['mac'], 200), days_ago=0.01)
    made_with(db_cursor, coco['batch'], (coco['macaroon'], coco['mac'], 9), days_ago=0.005, kind='adjust')
    response = client.post(f'/void/{voided}', json={'reason': 'test'}, headers=headers())
    assert response.status_code == 200, response.text
    assert coconut_card(prepare(client, actors, body(coco)))['product_id'] == coco['medium']


def test_with_no_earlier_make_it_starts_on_the_recipe(client, db_cursor, actors, coco, monkeypatch):
    monkeypatch.setattr(coconut_choice, 'last_used', lambda *a: None)
    item = coconut_card(prepare(client, actors, body(coco)))
    assert item['product_id'] == coco['macaroon'] and item['coconut']['from_last_make'] is False


def test_switching_records_the_real_coconut_and_lot_pound_for_pound(client, db_cursor, actors, coco):
    made_with(db_cursor, coco['batch'], (coco['macaroon'], coco['mac'], 5))
    prepared = confirmed(client, actors, body(coco, coconut_product_id=coco['medium']))
    assert prepared['can_commit'] is True, prepared['blockers']
    before = posted_count(db_cursor, prepared)
    response = record(client, actors, prepared)
    assert response.status_code == 200, response.text
    result = response.json()
    assert posted_count(db_cursor, prepared) == before + 1
    assert consumed(db_cursor, result['transaction_id']) == {coco['oats_bag']['id']: 160.0, coco['med']['id']: 40.0}
    db_cursor.execute('SELECT ingredient_product_id,quantity_lb FROM ingredient_lot_consumption WHERE transaction_id=%s AND ingredient_lot_id=%s',
                      (result['transaction_id'], coco['med']['id']))
    assert [(r['ingredient_product_id'], float(r['quantity_lb'])) for r in db_cursor.fetchall()] == [(coco['medium'], 40.0)]
    [row] = rows(db_cursor, result['transaction_id'])
    assert (row['ingredient_product_id'], row['substitute_product_id'], row['lot_id'], row['reason_code']) == (
        coco['macaroon'], coco['medium'], coco['med']['id'], 'coconut_choice')
    assert '40 lb in place of' in row['note'] and result['coconut_choice']['differs'] is True
    assert not [e for e in result.get('shortages') or []]
    db_cursor.execute('SELECT quantity_lb FROM batch_formulas WHERE product_id=%s AND ingredient_product_id=%s', (coco['batch'], coco['macaroon']))
    assert float(db_cursor.fetchone()['quantity_lb']) == 20        # the recipe is never changed
    # The next Make starts on it.
    assert coconut_card(prepare(client, actors, body(coco)))['product_id'] == coco['medium']


def test_the_recipe_coconut_posts_without_a_swap_row(client, db_cursor, actors, coco):
    made_with(db_cursor, coco['batch'], (coco['medium'], coco['med'], 5))
    result = record(client, actors, confirmed(client, actors, body(coco, coconut_product_id=coco['macaroon']))).json()
    assert consumed(db_cursor, result['transaction_id'])[coco['mac']['id']] == 40.0
    assert rows(db_cursor, result['transaction_id']) == [] and result['coconut_choice']['differs'] is False
    assert result['ingredient_review'] == []


def test_picking_a_lot_of_the_other_coconut_is_the_same_as_switching(client, db_cursor, actors, coco):
    made_with(db_cursor, coco['batch'], (coco['macaroon'], coco['mac'], 5))
    # The worker's line still carries the card's product; the lot decides.
    prepared = confirmed(client, actors, body(coco, ingredient_lines=[line(coco['macaroon'], (coco['med'], 40))]))
    assert coconut_card(prepared)['product_id'] == coco['medium']
    result = record(client, actors, prepared).json()
    assert consumed(db_cursor, result['transaction_id'])[coco['med']['id']] == 40.0
    assert [r['substitute_product_id'] for r in rows(db_cursor, result['transaction_id'])] == [coco['medium']]


@pytest.mark.parametrize('macaroon_lb,medium_lb', [(30, 10), (10, 30)])
def test_a_batch_that_used_both_posts_both(client, db_cursor, actors, coco, macaroon_lb, medium_lb):
    made_with(db_cursor, coco['batch'], (coco['macaroon'], coco['mac'], 5))
    prepared = confirmed(client, actors, body(coco, ingredient_lines=[
        line(coco['macaroon'], (coco['mac'], macaroon_lb), (coco['med'], medium_lb))]))
    item = coconut_card(prepared)
    assert item['entered_lb'] == 40 and item['over_tolerance'] is False and len(item['bags']) == 2
    assert item['product_id'] == (coco['macaroon'] if macaroon_lb > medium_lb else coco['medium'])
    response = record(client, actors, prepared)
    assert response.status_code == 200, response.text
    result = response.json()
    used = consumed(db_cursor, result['transaction_id'])
    assert (used[coco['mac']['id']], used[coco['med']['id']]) == (macaroon_lb, medium_lb)
    [row] = rows(db_cursor, result['transaction_id'])
    assert row['substitute_product_id'] == coco['medium'] and f'{medium_lb} lb in place of' in row['note']


def test_short_stock_never_blocks_and_flags_the_coconut_really_used(client, db_cursor, actors, coco):
    prepared = confirmed(client, actors, body(coco, pans=50, coconut_product_id=coco['medium']))
    assert prepared['can_commit'] is True
    assert 'WILL_CREATE_SHORTAGE' in {w['code'] for w in prepared['warnings']}
    result = record(client, actors, prepared).json()
    [short] = result['shortages']
    assert short['product_id'] == coco['medium'] and short['short_lb'] == 1000 - 15     # oldest lot: none covers 1,000


def test_off_recipe_pounds_are_still_flagged(client, db_cursor, actors, coco):
    prepared = prepare(client, actors, body(coco, ingredient_lines=[line(coco['medium'], (coco['med'], 50))]))
    assert coconut_card(prepared)['over_tolerance'] is True
    assert [w['code'] for w in prepared['warnings'] if w['requires_ack']] == ['INGREDIENT_OFF_RECIPE']
    assert {r['kind'] for r in prepared['draft']['formula_entry']['review']} == {'off_recipe', 'coconut'}


def test_no_coconut_used_keeps_the_reason_on_the_recipe_line(client, db_cursor, actors, coco):
    data = body(coco, ingredient_lines=[line(coco['medium'])])
    assert 'MAKE_REASON_REQUIRED' in [b['code'] for b in prepare(client, actors, data)['blockers']]
    data['ingredient_lines'] = [line(coco['medium'], reason_code='out_of_stock')]
    result = record(client, actors, confirmed(client, actors, data)).json()
    [row] = rows(db_cursor, result['transaction_id'])
    assert (row['ingredient_product_id'], row['substitute_product_id'], row['reason_code']) == (coco['macaroon'], None, 'out_of_stock')


def test_someone_elses_make_in_between_never_changes_a_draft(client, db_cursor, actors, coco):
    made_with(db_cursor, coco['batch'], (coco['macaroon'], coco['mac'], 5), days_ago=0.02)
    prepared = confirmed(client, actors, body(coco))
    made_with(db_cursor, coco['batch'], (coco['medium'], coco['med'], 5))
    response = record(client, actors, prepared)
    assert response.status_code == 200, response.text
    assert consumed(db_cursor, response.json()['transaction_id'])[coco['mac']['id']] == 40.0


def test_a_tapped_oats_lot_stays_when_its_stock_changes_before_the_switch(client, db_cursor, actors, coco):
    made_with(db_cursor, coco['batch'], (coco['macaroon'], coco['mac'], 5), days_ago=0.02)
    bag(db_cursor, coco['oats'], 5000, 5)
    tapped = [{'lot_id': coco['oats_bag']['id'], 'method': 'full_code', 'value': coco['oats_bag']['code']}]
    made_with(db_cursor, coco['batch'], (coco['oats'], coco['oats_bag'], 4900))     # another Make left 100 lb
    prepared = prepare(client, actors, body(coco, coconut_product_id=coco['medium'],
                                            ingredient_lines=[line(coco['oats'], (coco['oats_bag'], 160))]), tapped)
    assert [(b['lot_id'], b['confirmed']) for b in card(prepared, coco['oats'])['bags']] == [(coco['oats_bag']['id'], True)]
    assert 'WILL_CREATE_SHORTAGE' in {w['code'] for w in prepared['warnings']}


def test_a_lot_of_any_other_product_is_refused(client, actors, coco):
    for pid, lot in ((coco['macaroon'], coco['oats_bag']), (coco['oats'], coco['med'])):
        response = client.post('/make/prepare', json=body(coco, ingredient_lines=[line(pid, (lot, 5))]), headers=headers(actors['floor']['key']))
        assert 'LOT_NOT_FOUND' in response.text
    response = client.post('/make/prepare', json=body(coco, coconut_product_id=coco['oats']), headers=headers(actors['floor']['key']))
    assert 'COCONUT_CHOICE_NOT_ALLOWED' in response.text
    response = client.post('/make/prepare', json=body(coco, ingredient_lines=[
        line(coco['macaroon'], (coco['mac'], 20)), line(coco['medium'], (coco['med'], 20))]), headers=headers(actors['floor']['key']))
    assert 'DUPLICATE_INGREDIENT_LINE' in response.text


def test_coconut_batches_have_no_choice(client, db_cursor, actors, coco):
    sweet = product(db_cursor, 'Batch Coconut Sweetened Medium', 'batch', 200)
    recipe_line(db_cursor, sweet, coco['medium'], 200)
    made_with(db_cursor, coco['batch'], (coco['macaroon'], coco['mac'], 5))
    prepared = prepare(client, actors, body({'batch': sweet}, pans=1))
    assert [i['product_id'] for i in prepared['draft']['formula_entry']['ingredients']] == [coco['medium']]
    assert 'coconut' not in prepared['draft']['formula_entry']['ingredients'][0] and 'coconut_choice' not in prepared['draft']
    response = client.post('/make/prepare', json=body({'batch': sweet}, pans=1, coconut_product_id=coco['macaroon']),
                           headers=headers(actors['floor']['key']))
    assert 'COCONUT_CHOICE_NOT_ALLOWED' in response.text


def test_every_granola_recipe_has_the_choice_and_no_coconut_batch_does(db_cursor, coco):
    """Both directions, the coconut batches, and the recipes the rule must leave alone."""
    cur = db_cursor
    made = {}
    for name, kind, coconuts in (('Batch Classic Granola #9', 'batch', ['macaroon']), ('Batch SS Granola #14', 'batch', ['medium']),
                                 ('Batch Coconut Sweetened Medium', 'batch', ['medium']), ('Batch Coconut Toasted Sweetened', 'batch', ['macaroon']),
                                 ('Batch Granola Both Coconuts', 'batch', ['macaroon', 'medium']), ('Batch Granola No Coconut', 'batch', []),
                                 ('Granola Case 10 LB', 'finished', ['macaroon'])):
        pid = product(cur, name, kind, 100)
        recipe_line(cur, pid, coco['oats'], 80)
        for coconut in coconuts:
            recipe_line(cur, pid, coco[coconut], 10)
        cur.execute('SELECT id,name,type FROM products WHERE id=%s', (pid,))
        pair = coconut_choice.identities(cur, dict(cur.fetchone()))
        made[name] = pair and (pair[0]['id'], pair[1]['id'])
    assert made == {'Batch Classic Granola #9': (coco['macaroon'], coco['medium']), 'Batch SS Granola #14': (coco['medium'], coco['macaroon']),
                    'Batch Coconut Sweetened Medium': None, 'Batch Coconut Toasted Sweetened': None,
                    'Batch Granola Both Coconuts': None, 'Batch Granola No Coconut': None, 'Granola Case 10 LB': None}


def test_a_coconut_with_no_stock_names_the_lot_a_shortage_lands_on(client, db_cursor, actors, coco):
    made_with(db_cursor, coco['batch'], (coco['macaroon'], coco['mac'], 5), days_ago=0.02)
    for lot in (coco['med_old'], coco['med']):
        made_with(db_cursor, coco['batch'], (coco['medium'], lot, float(main.lot_on_hand(db_cursor, lot['id']))), days_ago=0.03)
    options = {o['product_id']: o for o in coconut_card(prepare(client, actors, body(coco)))['coconut']['options']}
    assert options[coco['macaroon']]['short_lot_id'] is None
    short = options[coco['medium']]['short_lot_id']
    # The screen sends the worker's 42 lb on that lot; FL's own choice of 40 lb lands on the same one.
    assert [b['lot_id'] for b in coconut_card(prepare(client, actors, body(coco, coconut_product_id=coco['medium'])))['bags']] == [short]
    item = coconut_card(prepare(client, actors, body(coco, coconut_product_id=coco['medium'], ingredient_lines=[
        line(coco['medium'], ({'id': short}, 42))])))
    assert item['product_id'] == coco['medium'] and item['entered_lb'] == 42


def test_a_hand_written_substitution_stays_as_written(client, db_cursor, actors, coco):
    made_with(db_cursor, coco['batch'], (coco['macaroon'], coco['mac'], 5))
    prepared = confirmed(client, actors, body(coco, substitutions=[{'ingredient_product_id': coco['macaroon'],
        'substitute_product_id': coco['medium'], 'lot_id': coco['med']['id'], 'reason_code': 'substituted'}]))
    assert 'coconut_choice' not in prepared['draft'] and card(prepared, coco['medium'])['substituted_for'] == coco['macaroon']
    result = record(client, actors, prepared).json()
    assert [r['reason_code'] for r in rows(db_cursor, result['transaction_id'])] == ['substituted']


def test_the_assistant_draft_follows_the_same_start_and_says_which(client, db_cursor, actors, coco):
    made_with(db_cursor, coco['batch'], (coco['medium'], coco['med'], 5))
    data = {k: v for k, v in body(coco).items() if k != 'formula_entry'}
    prepared = prepare(client, actors, data)
    assert coco['medium'] in {i['product_id'] for i in prepared['draft']['input_plan']}
    assert 'as on the last granola Make' in prepared['draft']['preview_message']
    assert 'última producción' in prepared['draft']['preview_message_es']
    confirm = [{'lot_id': i['lot_id'], 'method': 'full_code', 'value': i['lot_code']} for i in prepared['draft']['input_plan']]
    result = commit(client, prepare(client, actors, data, confirm), actors['floor']['key'],
                    acknowledged_warnings=[w['code'] for w in prepared['warnings']]).json()
    assert [r['reason_code'] for r in rows(db_cursor, result['transaction_id'])] == ['coconut_choice']
    used = consumed(db_cursor, result['transaction_id'])
    # The oldest Medium lot that covers all 40 lb, not 15 lb of the older one plus 25 lb; the other ingredients are unchanged.
    assert used == {coco['oats_bag']['id']: 160.0, coco['med']['id']: 40.0}
    # The daily summary names the coconut too, although an Assistant draft has no ingredient cards.
    assert not result.get('ingredient_review')
    [flag] = shift_flags(client, actors, result['receipt_number'])
    assert flag['code'] == 'COCONUT_CHOICE' and flag['severity'] == 'info' and '40 lb in place of' in flag['message']


def test_a_draft_made_before_this_rule_still_records(client, db_cursor, actors, coco, monkeypatch):
    with monkeypatch.context() as old:
        old.setattr(coconut_choice, 'apply', lambda *a, **k: None)
        prepared = confirmed(client, actors, body(coco))
    made_with(db_cursor, coco['batch'], (coco['medium'], coco['med'], 5))
    response = record(client, actors, prepared)
    assert response.status_code == 200, response.text
    assert consumed(db_cursor, response.json()['transaction_id'])[coco['mac']['id']] == 40.0


def test_a_void_gives_the_pounds_back_to_the_coconut_really_used(client, db_cursor, actors, coco):
    prepared = confirmed(client, actors, body(coco, coconut_product_id=coco['medium']))
    result = record(client, actors, prepared).json()
    assert float(main.lot_on_hand(db_cursor, coco['med']['id'])) == 860
    response = client.post(f"/void/{result['transaction_id']}", json={'reason': 'test'}, headers=headers())
    assert response.status_code == 200, response.text
    assert float(main.lot_on_hand(db_cursor, coco['med']['id'])) == 900
    assert float(main.lot_on_hand(db_cursor, coco['mac']['id'])) == 1000


def test_the_daily_summary_and_weekly_view_list_it_without_marking_it(client, db_cursor, actors, coco):
    result = record(client, actors, confirmed(client, actors, body(coco, coconut_product_id=coco['medium']))).json()
    [flag] = shift_flags(client, actors, result['receipt_number'])
    assert flag['code'] == 'COCONUT_CHOICE' and flag['severity'] == 'info' and 'listed on the weekly view' in flag['message']
    [review] = result['ingredient_review']
    assert review['kind'] == 'coconut' and 'highlight' not in flag['message']
    now = main.get_plant_now()
    catalog = shift_summary.Catalog(db_cursor)
    [item] = [r for r in weekly_view._receipts(main, db_cursor, catalog, weekly_view.People(db_cursor),
                                               now - timedelta(hours=1), now + timedelta(hours=1))
              if r['receipt_number'] == result['receipt_number']]
    assert 'in place of' in str(item) and item['highlighted'] is False and item['reason_en'] == 'approved coconut choice'


def test_the_nightly_recipe_check_accepts_it():
    recipe = [{'ingredient_product_id': 13, 'quantity_lb': 20, 'exclude_from_inventory': False}]
    subs = [{'ingredient_product_id': 13, 'substitute_product_id': 14, 'reason_code': 'coconut_choice'}]
    assert reconciliation.expected_usage(200, 100, recipe, {14: 40.0}, subs)[1] == {13: 0.0, 14: 40.0}
    assert reconciliation.expected_usage(200, 100, recipe, {13: 30.0, 14: 10.0}, subs)[1] == {13: 30.0, 14: 10.0}


def test_payload_of_other_makes_is_unchanged(client, db_cursor, actors, coco):
    prepared = prepare(client, actors, body(coco))
    payload = ticket_row(db_cursor, prepared)['payload']
    assert 'coconut_product_id' not in payload
    assert payload['specification']['coconut_choice'] == {'recipe': coco['macaroon'], 'chosen': coconut_card(prepared)['product_id']}
