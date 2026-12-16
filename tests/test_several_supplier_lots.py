"""Several supplier lots on one delivery (card B21) and finding a delivery by its
paperwork number (card B38). LOCAL test database only."""
import pytest

import formula_entry
import supplier_codes
from tests.test_actor_attribution import client, actors  # noqa: F401  (fixtures)
from tests.test_receive_po_matching import on, order, prepare, receive, codes, storage, delivery  # noqa: F401
from tests.test_trusted_browsers import migrated, people  # noqa: F401
from tests.test_write_tickets import headers

pytestmark = pytest.mark.db


def several(payload, *numbers, **extra):
    body = {k: v for k, v in payload.items() if k != 'supplier_lot_code'}
    return body | {'supplier_lot_entries': [{'supplier_lot_code': n} for n in numbers]} | extra


def listed(db_cursor, lot_id):
    db_cursor.execute('SELECT supplier_lot_code FROM lot_supplier_codes WHERE lot_id=%s ORDER BY id', (lot_id,))
    return [r['supplier_lot_code'] for r in db_cursor.fetchall()]


def lot_row(db_cursor, lot_id):
    db_cursor.execute("""SELECT l.supplier_lot_code, l.lot_type, l.identity_status,
                                (SELECT sum(quantity_lb) FROM transaction_lines t WHERE t.lot_id=l.id) AS lb,
                                (SELECT count(*) FROM transaction_lines t WHERE t.lot_id=l.id) AS deliveries
                         FROM lots l WHERE l.id=%s""", (lot_id,))
    return db_cursor.fetchone()


def find(client, number, key):
    r = client.get('/receive/by-paperwork', params={'number': number}, headers=headers(key))
    assert r.status_code == 200, r.text
    return r.json()['deliveries']


def test_one_delivery_keeps_every_supplier_lot_on_one_cns_lot(client, db_cursor, delivery, actors):
    prepared, saved = receive(client, several(delivery, 'A-100', 'B-200', 'C-300'), actors['floor']['key'])
    assert prepared['draft']['supplier_lots'] == 'A-100, B-200, C-300'
    assert 'A-100, B-200, C-300' in saved['receipt_text'] and saved['supplier_lots'] == 'A-100, B-200, C-300'
    db_cursor.execute('SELECT * FROM lots WHERE id=%s', (saved['lot_id'],))
    lot = db_cursor.fetchone()
    # Pooled: no single number is ever named as the lot's own, and it counts as identified.
    assert lot['supplier_lot_code'] is None and lot['lot_type'] == 'commingled'
    assert lot['identity_status'] in (None, 'identified')
    assert supplier_codes.by_lot(db_cursor, [lot['id']]) == {lot['id']: ['A-100', 'B-200', 'C-300']}
    db_cursor.execute("SELECT count(*) AS n FROM exceptions WHERE kind='UNIDENTIFIED_LOT' AND lot_id=%s", (lot['id'],))
    assert db_cursor.fetchone()['n'] == 0
    # Each number finds the lot in the recall search.
    for number in ('A-100', 'b-200', 'C-300'):
        r = client.get(f'/trace/supplier-lot/{number}', headers=headers(actors['floor']['key']))
        assert r.status_code == 200 and lot['lot_code'] in r.text


def test_a_number_typed_twice_counts_once_and_a_long_list_is_accepted(client, db_cursor, delivery, actors):
    key = actors['floor']['key']
    _, twice = receive(client, several(delivery, 'A-100', ' a-100 ', 'B-200'), key)
    assert listed(db_cursor, twice['lot_id']) == ['A-100', 'B-200'] and twice['supplier_lots'] == 'A-100, B-200'
    many = [f'L{i}' for i in range(25)]
    _, saved = receive(client, several(delivery, *many, lot_code=twice['lot_code'] + '-M', bol_reference='TRUCK-M'), key)
    assert listed(db_cursor, saved['lot_id']) == many
    # A blank number still needs the number or "No supplier lot number found" (the older rule).
    blank = client.post('/receive/prepare', json=several(delivery, 'A-100', ' '), headers=headers(key))
    assert blank.status_code == 422 and blank.json()['detail']['error_code'] == 'SUPPLIER_LOT_REQUIRED'


def test_a_repeated_number_keeps_its_pounds_and_notes():
    one = {'supplier_lot_code': 'A', 'supplier_id': 1, 'quantity_lb': 50, 'notes': 'first pallet'}
    assert supplier_codes.once([one, {'supplier_lot_code': ' a', 'supplier_id': 1, 'quantity_lb': 25, 'notes': 'second'},
                                {'supplier_lot_code': 'A', 'supplier_id': 2}]) == [
        one | {'quantity_lb': 75, 'notes': 'first pallet; second'}, {'supplier_lot_code': 'A', 'supplier_id': 2}]
    assert len(supplier_codes.once([{'supplier_lot_code': 'N/A'}, {'supplier_lot_code': 'N/A'}])) == 2
    assert supplier_codes.once(None) == []


def test_the_make_list_names_every_number_and_one_number_stays_as_it_was(db_cursor):
    assert formula_entry.supplier_lot({'lot_type': 'commingled', 'supplier_lot_code': None}, ['A', 'B']) == {
        'kind': 'pooled', 'code': None, 'codes': ['A', 'B']}
    assert formula_entry.supplier_lot({'lot_type': 'commingled', 'supplier_lot_code': None}) == {'kind': 'pooled', 'code': None}
    assert formula_entry.supplier_lot({'lot_type': 'single_supplier', 'supplier_lot_code': 'A'}) == {'kind': 'supplier', 'code': 'A'}
    assert supplier_codes.listed([{'supplier_lot_code': ' A '}, {'supplier_lot_code': 'a'}, {'supplier_lot_code': 'N/A'}]) == 'A'
    assert supplier_codes.listed(None) is None


def test_the_data_check_accepts_a_lot_with_several_numbers(client, db_cursor, delivery, actors):
    _, saved = receive(client, several(delivery, 'A-100', 'B-200'), actors['floor']['key'])
    r = client.get('/audit/integrity', headers=headers(actors['owner']['key']))
    assert r.status_code == 200, r.text
    (check,) = [c for c in r.json()['checks'] if c['name'] == 'lots_missing_supplier_lot_code']
    assert saved['lot_id'] not in [d['lot_id'] for d in check['details']]


def test_find_a_delivery_by_bol_po_or_linked_order(client, db_cursor, on, delivery, actors):
    key = actors['floor']['key']
    _, first = receive(client, several(delivery, 'A-100', 'B-200', bol_reference='BOL 77-1234'), key)
    er = order(db_cursor, delivery, reference='PO-5566')
    _, second = receive(client, delivery | {'bol_reference': 'TRUCK9', 'lot_code': delivery['lot_code'] + '-2', 'supplier_lot_code': 'Z-9', 'po_number': 'po 5566'}, key)
    (found,) = find(client, '771234', key)
    assert found['transaction_id'] == first['transaction_id'] and found['supplier_lots'] == ['A-100', 'B-200']
    assert found['bol_reference'] == 'BOL 77-1234' and found['quantity_lb'] > 0 and found['received_on']
    (found,) = find(client, 'PO 5566', key)
    assert found['transaction_id'] == second['transaction_id'] and found['supplier_lots'] == ['Z-9'] and er
    assert find(client, 'NOTHING77', key) == []
    short = client.get('/receive/by-paperwork', params={'number': '-1-2'}, headers=headers(key))
    assert short.status_code == 422 and short.json()['detail']['error_code'] == 'PAPERWORK_NUMBER_TOO_SHORT'


def test_find_works_before_111_and_leaves_out_voided_deliveries(client, db_cursor, delivery, actors):
    key = actors['floor']['key']
    _, saved = receive(client, delivery | {'bol_reference': 'ZED-4321'}, key)
    assert [d['transaction_id'] for d in find(client, 'zed4321', key)] == [saved['transaction_id']]
    voided = client.post(f"/void/{saved['transaction_id']}", json={'reason': 'TEST entry'}, headers=headers(actors['owner']['key']))
    assert voided.status_code == 200, voided.text
    assert find(client, 'zed4321', key) == []


def test_the_same_supplier_lots_arrive_on_one_lot_any_number_of_times(client, db_cursor, delivery, actors):
    key = actors['floor']['key']
    _, saved = receive(client, several(delivery, 'A-100', 'B-200'), key)
    before = lot_row(db_cursor, saved['lot_id'])
    for n in range(2, 6):
        numbers = ('b-200', 'A-100') if n % 2 else ('A-100', 'B-200')
        prepared, again = receive(client, several(delivery, *numbers, lot_code=saved['lot_code'], bol_reference=f'TRUCK-{n}'), key)
        assert prepared['blockers'] == [] and again['lot_id'] == saved['lot_id']
        assert again['supplier_lots'] == ', '.join(numbers)       # the receipt names this delivery's numbers
    after = lot_row(db_cursor, saved['lot_id'])
    assert after['deliveries'] == 5 and after['lb'] == 5 * before['lb']
    assert listed(db_cursor, saved['lot_id']) == ['A-100', 'B-200'] and after['supplier_lot_code'] is None


def test_other_supplier_lots_on_the_same_lot_are_added_to_its_list(client, db_cursor, delivery, actors):
    key = actors['floor']['key']
    _, saved = receive(client, several(delivery, 'A-100', 'B-200'), key)
    again = {'lot_code': saved['lot_code']}
    receive(client, several(delivery, 'A-100', 'C-300', bol_reference='TRUCK-2', **again), key)
    assert listed(db_cursor, saved['lot_id']) == ['A-100', 'B-200', 'C-300']
    # One number on a lot with a list joins the list and never becomes the pooled lot's own number.
    for bol, number in (('TRUCK-3', 'B-200'), ('TRUCK-4', 'D-400')):
        _, one = receive(client, delivery | again | {'supplier_lot_code': number, 'bol_reference': bol}, key)
        assert number in one['receipt_text']
    lot = lot_row(db_cursor, saved['lot_id'])
    assert listed(db_cursor, saved['lot_id']) == ['A-100', 'B-200', 'C-300', 'D-400']
    assert lot['supplier_lot_code'] is None and lot['lot_type'] == 'commingled' and lot['deliveries'] == 4
    for number in ('A-100', 'B-200', 'C-300', 'D-400'):
        assert saved['lot_code'] in client.get(f'/trace/supplier-lot/{number}', headers=headers(key)).text


def test_a_list_on_a_lot_with_one_number_pools_it_and_keeps_that_number(client, db_cursor, delivery, actors):
    key = actors['floor']['key']
    _, one = receive(client, delivery | {'supplier_lot_code': 'S-1'}, key)
    again = {'lot_code': one['lot_code']}
    # Its own number again, also as a list of one, changes nothing.
    receive(client, several(delivery, 's-1', bol_reference='TRUCK-2', **again), key)
    lot = lot_row(db_cursor, one['lot_id'])
    assert lot['supplier_lot_code'] == 'S-1' and lot['lot_type'] == 'single_supplier' and listed(db_cursor, one['lot_id']) == []
    receive(client, several(delivery, 'S-2', 'S-3', bol_reference='TRUCK-3', **again), key)
    lot = lot_row(db_cursor, one['lot_id'])
    assert lot['supplier_lot_code'] is None and lot['lot_type'] == 'commingled' and lot['deliveries'] == 3
    assert listed(db_cursor, one['lot_id']) == ['S-1', 'S-2', 'S-3']
    assert one['lot_code'] in client.get('/trace/supplier-lot/S-1', headers=headers(key)).text


@pytest.mark.parametrize('word', ['MULTIPLE', 'N/A - FOUND INVENTORY'])
def test_a_word_on_an_older_pooled_lot_never_becomes_a_supplier_lot(client, db_cursor, delivery, actors, word):
    key = actors['floor']['key']
    _, saved = receive(client, several(delivery, 'A-100', 'B-200'), key)
    db_cursor.execute('UPDATE lots SET supplier_lot_code=%s WHERE id=%s', (word, saved['lot_id']))
    for n, number in enumerate(('A-100', 'C-300')):
        receive(client, delivery | {'supplier_lot_code': number, 'lot_code': saved['lot_code'], 'bol_reference': f'TRUCK-{n}'}, key)
    lot = lot_row(db_cursor, saved['lot_id'])
    assert listed(db_cursor, saved['lot_id']) == ['A-100', 'B-200', 'C-300']
    assert lot['supplier_lot_code'] == word and lot['lot_type'] == 'commingled'


def test_a_lot_that_waits_for_its_number_is_never_pooled(client, db_cursor, delivery, actors):
    key = actors['floor']['key']
    none = {k: v for k, v in delivery.items() if k != 'supplier_lot_code'} | {'no_supplier_lot': True}
    _, saved = receive(client, none, key)
    again = {'lot_code': saved['lot_code'], 'bol_reference': 'TRUCK-2'}
    for body in (several(none, 'A-100', 'N/A', **again), several(none, 'N/A', 'N/A', **again),
                 several(delivery, 'A-100', 'B-200', **again)):
        assert codes(prepare(client, body, key)['blockers']) == ['LOT_IDENTITY_REQUIRES_CORRECTION']
    assert prepare(client, none | again, key)['blockers'] == []      # another one without a number, as before
    lot = lot_row(db_cursor, saved['lot_id'])
    assert lot['identity_status'] == 'unidentified' and lot['lot_type'] == 'single_supplier' and listed(db_cursor, saved['lot_id']) == []


def test_two_different_single_numbers_keep_the_older_rule(client, delivery, actors):
    key = actors['floor']['key']
    _, one = receive(client, delivery | {'supplier_lot_code': 'S-1'}, key)
    other = prepare(client, delivery | {'supplier_lot_code': 'S-2', 'lot_code': one['lot_code'], 'bol_reference': 'T2'}, key)
    assert codes(other['blockers']) == ['LOT_IDENTITY_MISMATCH']


def test_the_duplicate_warning_compares_every_number(client, delivery, actors):
    key = actors['floor']['key']
    receive(client, several(delivery, 'A-100', 'B-200'), key)
    body = several(delivery, 'X-1', 'B-200', lot_code=delivery.get('lot_code', 'SSL') + '-D') | {'cases': delivery['cases'] + 1}
    [warning] = [w for w in prepare(client, body, key)['warnings'] if w['code'] == 'POSSIBLE_DUPLICATE']
    assert 'supplier lot A-100, B-200' in warning['message'] and 'supplier lot X-1, B-200' in warning['message']
    other = several(delivery, 'X-1', 'X-2', lot_code=delivery.get('lot_code', 'SSL') + '-E') | {'cases': delivery['cases'] + 1}
    assert 'POSSIBLE_DUPLICATE' not in codes(prepare(client, other, key)['warnings'])


def test_a_single_number_beside_a_list_joins_the_list(client, db_cursor, delivery, actors):
    body = several(delivery, 'B-200', 'C-300') | {'supplier_lot_code': 'A-100'}
    prepared, saved = receive(client, body, actors['floor']['key'])
    assert prepared['draft']['supplier_lots'] == 'A-100, B-200, C-300'
    db_cursor.execute('SELECT supplier_lot_code FROM lots WHERE id=%s', (saved['lot_id'],))
    assert db_cursor.fetchone()['supplier_lot_code'] is None
    assert supplier_codes.by_lot(db_cursor, [saved['lot_id']]) == {saved['lot_id']: ['A-100', 'B-200', 'C-300']}
    assert supplier_codes.gather('N/A', [{'supplier_lot_code': 'B'}]) == (None, [{'supplier_lot_code': 'B'}])
    assert supplier_codes.gather('A', None) == ('A', None)


def test_the_older_receive_route_adds_the_numbers_the_same_way(client, db_cursor, delivery, actors):
    key = actors['floor']['key']
    _, saved = receive(client, several(delivery, 'A-100', 'B-200'), key)
    db_cursor.execute("""SELECT p.name, l.lot_code, s.name AS supplier FROM lots l JOIN products p ON p.id=l.product_id
                         JOIN suppliers s ON s.id=l.supplier_id WHERE l.id=%s""", (saved['lot_id'],))
    row = db_cursor.fetchone()
    body = {'mode': 'commit', 'product_name': row['name'], 'lot_code': row['lot_code'], 'shipper_name': row['supplier'],
            'cases': 1, 'case_size_lb': 50, 'bol_reference': 'TRUCK-9',
            'supplier_lot_entries': [{'supplier_lot_code': 'A-100'}, {'supplier_lot_code': 'C-300'}]}
    for n in range(3):
        r = client.post('/receive', json=body | {'bol_reference': f'TRUCK-9{n}'}, headers=headers(key))
        assert r.status_code == 200 and r.json()['lot_id'] == saved['lot_id'], r.text
    assert listed(db_cursor, saved['lot_id']) == ['A-100', 'B-200', 'C-300']


def test_the_same_number_from_another_supplier_is_kept_beside_the_shippers():
    other = {'supplier_lot_code': 'A-100', 'supplier_id': 2}
    assert supplier_codes.gather('A-100', [other], 1) == (None, [{'supplier_lot_code': 'A-100'}, other])
    assert supplier_codes.gather('A-100', [{'supplier_lot_code': 'a-100'}], 1) == (None, [{'supplier_lot_code': 'a-100'}])
    named = {'supplier_lot_code': 'A-100', 'supplier_name': 'Other Mill'}
    assert supplier_codes.gather('A-100', [named], shipper_name='First Mill') == (None, [{'supplier_lot_code': 'A-100'}, named])
    assert supplier_codes.gather('A-100', [named], shipper_name='other  mill') == (None, [named])


def test_the_same_number_from_two_suppliers_is_two_supplier_lots(client, db_cursor, delivery, actors):
    key, other = actors['floor']['key'], []
    for name in ('Second Mill SSL', 'Third Mill SSL'):
        db_cursor.execute('INSERT INTO suppliers(name) VALUES (%s) RETURNING id', (name,))
        other.append(db_cursor.fetchone()['id'])

    def both(supplier_id, **extra):
        return several(delivery, **extra) | {'supplier_lot_entries': [{'supplier_lot_code': 'X-1'},
                                                                     {'supplier_lot_code': 'X-1', 'supplier_id': supplier_id}]}
    _, saved = receive(client, both(other[0]), key)
    for n, supplier_id in enumerate((other[0], other[1], other[0], other[1])):
        receive(client, both(supplier_id, lot_code=saved['lot_code'], bol_reference=f'TRUCK-{n}'), key)
    db_cursor.execute('SELECT supplier_id FROM lot_supplier_codes WHERE lot_id=%s ORDER BY id', (saved['lot_id'],))
    assert [r['supplier_id'] for r in db_cursor.fetchall()] == [delivery['supplier_id'], *other]
