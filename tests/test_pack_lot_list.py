"""Pack from a list of baking dates / deliveries with no pounds per lot (cards 04.3/04.5, B07)."""
import pytest

import pack_lot_list
from tests.test_actor_attribution import client, actors  # noqa
from tests.test_write_tickets_part2 import items, body  # noqa
from tests.test_write_tickets import headers, commit, error  # noqa


# ---- the split rule (no database) ----

def test_split_follows_book_stock_and_adds_up():
    rows, empty = pack_lot_list.spread(100, [{'lot_id': 1, 'on_hand': 300}, {'lot_id': 2, 'on_hand': 100}])
    assert rows == [{'lot_id': 1, 'quantity_lb': 75.0}, {'lot_id': 2, 'quantity_lb': 25.0}] and empty == []


def test_rounding_remainder_goes_to_biggest_lot():
    rows, _ = pack_lot_list.spread(10, [{'lot_id': 1, 'on_hand': 100}, {'lot_id': 2, 'on_hand': 100}, {'lot_id': 3, 'on_hand': 100}])
    assert [r['quantity_lb'] for r in rows] == [3.33, 3.33, 3.34] and round(sum(r['quantity_lb'] for r in rows), 2) == 10


def test_short_lots_give_all_and_newest_takes_the_shortfall():
    rows, empty = pack_lot_list.spread(100, [{'lot_id': 7, 'on_hand': 30}, {'lot_id': 5, 'on_hand': 20}])
    assert rows == [{'lot_id': 7, 'quantity_lb': 80.0}, {'lot_id': 5, 'quantity_lb': 20.0}] and empty == []


def test_lot_with_nothing_on_books_still_gets_a_share():
    # Every listed lot stays linked to the packed lot (recall); the empty one goes short.
    rows, empty = pack_lot_list.spread(50, [{'lot_id': 1, 'on_hand': 0}, {'lot_id': 2, 'on_hand': 200}])
    assert rows == [{'lot_id': 1, 'quantity_lb': 25.0}, {'lot_id': 2, 'quantity_lb': 25.0}] and empty == [1]
    rows, empty = pack_lot_list.spread(50, [{'lot_id': 1, 'on_hand': -4}, {'lot_id': 2, 'on_hand': 0}])
    assert rows == [{'lot_id': 1, 'quantity_lb': 25.0}, {'lot_id': 2, 'quantity_lb': 25.0}] and empty == [1, 2]
    rows, _ = pack_lot_list.spread(10, [{'lot_id': i, 'on_hand': 0} for i in (1, 2, 3)])
    assert [r['quantity_lb'] for r in rows] == [3.33, 3.33, 3.34]


def test_no_listed_lot_gets_a_zero_line():
    # A crumb on the books counts as nothing; a tiny lot beside a huge one still gets 0.01 lb.
    rows, empty = pack_lot_list.spread(50, [{'lot_id': 1, 'on_hand': 0.004}, {'lot_id': 2, 'on_hand': 200}])
    assert rows == [{'lot_id': 1, 'quantity_lb': 25.0}, {'lot_id': 2, 'quantity_lb': 25.0}] and empty == [1]
    rows, _ = pack_lot_list.spread(10, [{'lot_id': 1, 'on_hand': 0.02}, {'lot_id': 2, 'on_hand': 100000}])
    assert rows == [{'lot_id': 1, 'quantity_lb': 0.01}, {'lot_id': 2, 'quantity_lb': 9.99}]


def test_newest_is_by_date_not_id():
    rows, _ = pack_lot_list.spread(100, [{'lot_id': 9, 'on_hand': 30, 'made_at': '2026-12-01'},
                                         {'lot_id': 3, 'on_hand': 20, 'made_at': '2026-12-05'}])
    assert rows == [{'lot_id': 9, 'quantity_lb': 30.0}, {'lot_id': 3, 'quantity_lb': 70.0}]


def test_every_listed_lot_keeps_a_hundredth_however_many_lots():
    # Codex review of PR 269: the old repair pushed one share negative (0.31 lb over 20 lots)
    # or to zero (0.11 lb over 7). Every share is a real, forward amount and they add up.
    for total, count in ((0.31, 20), (0.11, 7), (0.20, 20), (0.03, 3)):
        rows, _ = pack_lot_list.spread(total, [{'lot_id': i, 'on_hand': 100} for i in range(1, count + 1)])
        amounts = [r['quantity_lb'] for r in rows]
        assert len(amounts) == count and min(amounts) >= 0.01, (total, amounts)
        assert round(sum(amounts), 6) == total, (total, amounts)
    # A tiny lot beside huge ones, with a total that only just reaches 0.01 lb each.
    rows, _ = pack_lot_list.spread(0.04, [{'lot_id': 1, 'on_hand': 100000}, {'lot_id': 2, 'on_hand': 100000},
                                          {'lot_id': 3, 'on_hand': 0.02}, {'lot_id': 4, 'on_hand': 0}])
    assert [r['quantity_lb'] for r in rows] == [0.01, 0.01, 0.01, 0.01]


def test_total_too_small_for_the_listed_lots_is_refused():
    lots = [{'lot_id': 1, 'on_hand': 100}, {'lot_id': 2, 'on_hand': 100}, {'lot_id': 3, 'on_hand': 10}]
    assert pack_lot_list.too_small(0.02, 3) and not pack_lot_list.too_small(0.03, 3)
    with pytest.raises(ValueError):
        pack_lot_list.spread(0.02, lots)


def test_total_finer_than_a_hundredth_adds_up_exactly():
    # One case at 1.005 lb: the plan must add up to the Pack preview's own total (cases x case weight).
    assert pack_lot_list.spread(1.005, [{'lot_id': 1, 'on_hand': 50}])[0] == [{'lot_id': 1, 'quantity_lb': 1.005}]
    rows, _ = pack_lot_list.spread(3 * 12.345, [{'lot_id': 1, 'on_hand': 300}, {'lot_id': 2, 'on_hand': 100}])
    assert abs(sum(r['quantity_lb'] for r in rows) - 3 * 12.345) < 1e-9 and rows[1]['quantity_lb'] == 9.26


# ---- through the real Pack ticket ----



def second_lot(cur, items, lb, code='B'):
    cur.execute('INSERT INTO lots(product_id,lot_code) VALUES (%s,%s) RETURNING id,lot_code',
                (items['batch']['id'], items['batch']['lot_code'] + '-' + code))
    lot = dict(cur.fetchone())
    cur.execute("INSERT INTO transactions(type,notes) VALUES ('receive','B07 fixture') RETURNING id")
    cur.execute('INSERT INTO transaction_lines(transaction_id,product_id,lot_id,quantity_lb) VALUES (%s,%s,%s,%s)',
                (cur.fetchone()['id'], items['batch']['id'], lot['id'], lb))
    return lot


def blocked(response):
    # A refused prepare is a draft that cannot be recorded, naming why.
    assert response.status_code == 200, response.text
    data = response.json()
    assert not data['can_commit'] and len(data['blockers']) == 1
    return data['blockers'][0]['code']


def prepare(client, payload, key):
    r = client.post('/pack/prepare', json=payload, headers=headers(key))
    assert r.status_code == 200, r.text
    return r.json()


@pytest.mark.db
def test_listed_lots_pack_with_fl_split_and_both_traced(client, db_cursor, items, actors):
    key = actors['floor']['key']
    other = second_lot(db_cursor, items, 300)   # first lot has 100 on the books
    payload = body('pack', items) | {'cases': 8, 'source_lot_ids': [items['batch']['lot_id'], other['id']],
                                     'target_lot_code': 'B07-POUCH-1'}
    p = prepare(client, payload, key)
    split = p['draft']['lot_split']
    assert split['total_lb'] == 40 and split['rule'] == 'by_book_stock'
    assert [(r['lot_id'], r['quantity_lb']) for r in split['split']] == [(items['batch']['lot_id'], 10.0), (other['id'], 30.0)]
    assert 'PACK_LOT_SPLIT' in {w['code'] for w in p['warnings']}
    plan = [r for r in p['draft']['input_plan'] if r['product_id'] == items['batch']['id']]
    assert sorted((r['lot_id'], float(r['quantity_lb'])) for r in plan) == sorted([(items['batch']['lot_id'], 10.0), (other['id'], 30.0)])
    confirmations = [{'lot_id': r['lot_id'], 'method': 'full_code', 'value': r['lot_code']} for r in p['draft']['input_plan']]
    done = commit(client, p, key, lot_confirmations=confirmations)
    assert done.status_code == 200, done.text
    db_cursor.execute('''SELECT tl.lot_id, tl.quantity_lb FROM transaction_lines tl WHERE tl.transaction_id=%s
                         AND tl.product_id=%s ORDER BY tl.lot_id''', (done.json()['transaction_id'], items['batch']['id']))
    assert [(r['lot_id'], float(r['quantity_lb'])) for r in db_cursor.fetchall()] == sorted(
        [(items['batch']['lot_id'], -10.0), (other['id'], -30.0)])
    back = client.get('/trace/batch/B07-POUCH-1', headers=headers(key))
    assert back.status_code == 200, back.text
    assert {row['lot_id'] for row in back.json()['ingredients'] if row.get('lot_id')} >= {items['batch']['lot_id'], other['id']}


@pytest.mark.db
def test_short_list_still_drafts_with_shortfall_on_newest(client, db_cursor, items, actors):
    key = actors['floor']['key']
    other = second_lot(db_cursor, items, 20)
    p = prepare(client, body('pack', items) | {'cases': 30, 'source_lot_ids': [items['batch']['lot_id'], other['id']]}, key)
    plan = {r['lot_id']: float(r['quantity_lb']) for r in p['draft']['input_plan'] if r['product_id'] == items['batch']['id']}
    assert plan == {items['batch']['lot_id']: 100.0, other['id']: 50.0}


@pytest.mark.db
def test_list_and_pounds_together_or_twice_refused(client, db_cursor, items, actors):
    key = actors['floor']['key']
    lot_id = items['batch']['lot_id']
    both = body('pack', items) | {'source_lot_ids': [lot_id], 'lot_allocations': [{'lot_id': lot_id, 'quantity_lb': 10}]}
    assert blocked(client.post('/pack/prepare', json=both, headers=headers(key))) == 'PACK_LOTS_AMBIGUOUS'
    twice = body('pack', items) | {'source_lot_ids': [lot_id, lot_id]}
    assert blocked(client.post('/pack/prepare', json=twice, headers=headers(key))) == 'DUPLICATE_LOT_SELECTION'


@pytest.mark.db
def test_lot_of_another_product_refused(client, db_cursor, items, actors):
    key = actors['floor']['key']
    wrong = body('pack', items) | {'source_lot_ids': [items['ingredient']['lot_id']]}
    assert blocked(client.post('/pack/prepare', json=wrong, headers=headers(key))) == 'LOT_NOT_FOUND'


@pytest.mark.db
def test_typed_pounds_still_work_unchanged(client, db_cursor, items, actors):
    key = actors['floor']['key']
    p = prepare(client, body('pack', items) | {'lot_allocations': [{'lot_id': items['batch']['lot_id'], 'quantity_lb': 10}]}, key)
    assert 'lot_split' not in p['draft'] and 'PACK_LOT_SPLIT' not in {w['code'] for w in p['warnings']}


@pytest.mark.db
def test_lot_with_nothing_on_books_is_linked_and_flagged_short(client, db_cursor, items, actors):
    # Review of PR 269: a listed lot showing 0 lb must still be tied to the packed lot (recall).
    key = actors['floor']['key']
    empty = second_lot(db_cursor, items, 0, code='E')
    payload = body('pack', items) | {'cases': 8, 'source_lot_ids': [items['batch']['lot_id'], empty['id']],
                                     'target_lot_code': 'B07-POUCH-E'}
    p = prepare(client, payload, key)
    split = p['draft']['lot_split']
    assert split['estimate'] is True and split['no_stock_lot_codes'] == [empty['lot_code']]
    assert [(r['lot_id'], r['quantity_lb']) for r in split['split']] == [(items['batch']['lot_id'], 20.0), (empty['id'], 20.0)]
    assert 'WILL_CREATE_SHORTAGE' in {w['code'] for w in p['warnings']}
    confirmations = [{'lot_id': r['lot_id'], 'method': 'full_code', 'value': r['lot_code']} for r in p['draft']['input_plan']]
    done = commit(client, p, key, lot_confirmations=confirmations)
    assert done.status_code == 200, done.text
    txn = done.json()['transaction_id']
    db_cursor.execute('SELECT lot_id, quantity_lb FROM transaction_lines WHERE transaction_id=%s AND product_id=%s ORDER BY lot_id',
                      (txn, items['batch']['id']))
    assert [(r['lot_id'], float(r['quantity_lb'])) for r in db_cursor.fetchall()] == sorted(
        [(items['batch']['lot_id'], -20.0), (empty['id'], -20.0)])
    db_cursor.execute("SELECT lot_id FROM exceptions WHERE transaction_id=%s AND kind='SHORTAGE'", (txn,))
    assert [r['lot_id'] for r in db_cursor.fetchall()] == [empty['id']]
    back = client.get('/trace/batch/B07-POUCH-E', headers=headers(key))
    assert {row['lot_id'] for row in back.json()['ingredients'] if row.get('lot_id')} >= {items['batch']['lot_id'], empty['id']}


@pytest.mark.db
def test_total_too_small_for_the_list_is_refused_in_plain_words(client, db_cursor, items, actors):
    # Codex review of PR 269: 0.02 lb over three lots left one lot a 0.00 line, which lost its hold and its recall link.
    key = actors['floor']['key']
    lots = [items['batch']['lot_id'], second_lot(db_cursor, items, 100)['id'], second_lot(db_cursor, items, 10, code='C')['id']]
    response = client.post('/pack/prepare', headers=headers(key),
                           json=body('pack', items) | {'cases': 1, 'case_weight_lb': 0.02, 'source_lot_ids': lots})
    data = response.json()
    assert blocked(response) == 'PACK_TOTAL_TOO_SMALL'
    assert 'at least 0.01 lb' in data['blockers'][0]['message'] and 'lot_split' not in (data.get('draft') or {})
    # One hundredth more and every listed lot takes a real share.
    p = prepare(client, body('pack', items) | {'cases': 1, 'case_weight_lb': 0.03, 'source_lot_ids': lots}, key)
    assert [r['quantity_lb'] for r in p['draft']['lot_split']['split']] == [0.01, 0.01, 0.01]


@pytest.mark.db
def test_odd_case_weight_prepares_and_records_the_exact_total(client, db_cursor, items, actors):
    # Codex review of PR 269: the split rounded 1.005 lb to 1.00 and prepare then failed with INPUT_PLAN_CHANGED forever.
    key = actors['floor']['key']
    other = second_lot(db_cursor, items, 300)
    payload = body('pack', items) | {'cases': 1, 'case_weight_lb': 1.005, 'target_lot_code': 'B07-ODD-1',
                                     'source_lot_ids': [items['batch']['lot_id'], other['id']]}
    p = prepare(client, payload, key)
    assert p['can_commit'] or {b['code'] for b in p['blockers']} == {'LOT_NOT_CONFIRMED'}, p['blockers']
    plan = [r for r in p['draft']['input_plan'] if r['product_id'] == items['batch']['id']]
    assert abs(sum(float(r['quantity_lb']) for r in plan) - 1.005) < 1e-9 and min(float(r['quantity_lb']) for r in plan) >= 0.01
    confirmations = [{'lot_id': r['lot_id'], 'method': 'full_code', 'value': r['lot_code']} for r in p['draft']['input_plan']]
    done = commit(client, p, key, lot_confirmations=confirmations)
    assert done.status_code == 200, done.text
    db_cursor.execute('SELECT sum(quantity_lb) AS used, max(quantity_lb) AS least FROM transaction_lines WHERE transaction_id=%s AND product_id=%s',
                      (done.json()['transaction_id'], items['batch']['id']))
    row = db_cursor.fetchone()
    assert float(row['used']) == -1.005 and float(row['least']) < 0
