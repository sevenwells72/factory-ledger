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


def test_a_number_twice_or_blank_is_refused(client, delivery, actors):
    key = actors['floor']['key']
    twice = prepare(client, several(delivery, 'A-100', ' a-100 '), key)
    assert codes(twice['blockers']) == ['DUPLICATE_SUPPLIER_LOT'] and twice['blockers'][0]['message_es']
    blank = client.post('/receive/prepare', json=several(delivery, 'A-100', ' '), headers=headers(key))
    assert blank.status_code == 422 and blank.json()['detail']['error_code'] == 'SUPPLIER_LOT_REQUIRED'
    many = prepare(client, several(delivery, *[f'L{i}' for i in range(21)]), key)
    assert codes(many['blockers']) == ['TOO_MANY_SUPPLIER_LOTS']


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


def test_a_corrected_list_never_joins_the_old_lot(client, db_cursor, delivery, actors):
    key = actors['floor']['key']
    _, saved = receive(client, several(delivery, 'A-100', 'B-200'), key)
    again = {'lot_code': saved['lot_code'], 'bol_reference': 'TRUCK-2'}
    for body in (several(delivery, 'A-100', 'C-300', **again), delivery | again | {'supplier_lot_code': 'A-100'},
                 several(delivery, 'A-100', **again)):
        assert 'LOT_IDENTITY_MISMATCH' in codes(prepare(client, body, key)['blockers'])
    same = prepare(client, several(delivery, 'b-200', 'A-100', **again), key)
    assert 'LOT_IDENTITY_MISMATCH' not in codes(same['blockers'])
    # And a list never joins a lot that already has one number of its own.
    single = delivery | {'supplier_lot_code': 'S-1', 'lot_code': saved['lot_code'] + '-S', 'bol_reference': 'TRUCK-3'}
    _, one = receive(client, single, key)
    mixed = prepare(client, several(delivery, 'S-1', 'S-2', lot_code=one['lot_code'], bol_reference='TRUCK-4'), key)
    assert 'LOT_IDENTITY_MISMATCH' in codes(mixed['blockers'])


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


def test_the_older_receive_route_never_joins_a_corrected_list_to_the_old_lot(client, db_cursor, delivery, actors):
    key = actors['floor']['key']
    _, saved = receive(client, several(delivery, 'A-100', 'B-200'), key)
    db_cursor.execute("""SELECT p.name, l.lot_code, s.name AS supplier FROM lots l JOIN products p ON p.id=l.product_id
                         JOIN suppliers s ON s.id=l.supplier_id WHERE l.id=%s""", (saved['lot_id'],))
    row = db_cursor.fetchone()
    body = {'mode': 'commit', 'product_name': row['name'], 'lot_code': row['lot_code'], 'shipper_name': row['supplier'],
            'cases': 1, 'case_size_lb': 50, 'bol_reference': 'TRUCK-9',
            'supplier_lot_entries': [{'supplier_lot_code': 'A-100'}, {'supplier_lot_code': 'C-300'}]}
    r = client.post('/receive', json=body, headers=headers(key))
    assert r.status_code == 409 and r.json()['detail']['error_code'] == 'LOT_IDENTITY_MISMATCH', r.text
    assert supplier_codes.by_lot(db_cursor, [saved['lot_id']]) == {saved['lot_id']: ['A-100', 'B-200']}


def test_the_same_number_from_another_supplier_is_kept_beside_the_shippers():
    other = {'supplier_lot_code': 'A-100', 'supplier_id': 2}
    assert supplier_codes.gather('A-100', [other], 1) == (None, [{'supplier_lot_code': 'A-100'}, other])
    assert supplier_codes.gather('A-100', [{'supplier_lot_code': 'a-100'}], 1) == (None, [{'supplier_lot_code': 'a-100'}])
    named = {'supplier_lot_code': 'A-100', 'supplier_name': 'Other Mill'}
    assert supplier_codes.gather('A-100', [named], shipper_name='First Mill') == (None, [{'supplier_lot_code': 'A-100'}, named])
    assert supplier_codes.gather('A-100', [named], shipper_name='other  mill') == (None, [named])


def test_the_same_numbers_from_other_suppliers_are_another_list(client, db_cursor, delivery, actors):
    key, other = actors['floor']['key'], []
    for name in ('Second Mill SSL', 'Third Mill SSL'):
        db_cursor.execute('INSERT INTO suppliers(name) VALUES (%s) RETURNING id', (name,))
        other.append(db_cursor.fetchone()['id'])

    def both(supplier_id, **extra):
        return several(delivery, **extra) | {'supplier_lot_entries': [{'supplier_lot_code': 'X-1'},
                                                                     {'supplier_lot_code': 'X-1', 'supplier_id': supplier_id}]}
    _, saved = receive(client, both(other[0]), key)
    again = {'lot_code': saved['lot_code'], 'bol_reference': 'TRUCK-2'}
    assert 'LOT_IDENTITY_MISMATCH' in codes(prepare(client, both(other[1], **again), key)['blockers'])
    assert 'LOT_IDENTITY_MISMATCH' not in codes(prepare(client, both(other[0], **again), key)['blockers'])


def test_an_older_number_without_a_supplier_stands_for_one_supplier_only():
    who, pair = supplier_codes._who, supplier_codes._one_to_one
    old, a, b = who('X', None, None), who('X', 1, 'Acme'), who('x', 2, 'Best')
    assert pair([old], [a]) and pair([a], [old]) and pair([old, a], [a, b]) and pair([a, b], [b, a])
    assert not pair([old], [a, b]) and not pair([a, b], [old]) and not pair([a], [b]) and not pair([a, a], [a, b])
