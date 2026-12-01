"""Yoshon receiving (migration 103) against the LOCAL test database only.

Owner, 2026-12-01: receiving Oats needs an explicit Regular / Yoshon choice (no
default); Yoshon creates the lot extra_kosher directly; floor and office see
"Yoshon" for extra-kosher oats, while the stored tier stays extra_kosher.
"""
from pathlib import Path

import psycopg2
import pytest

import kosher_tiers
import main
from tests.test_actor_attribution import client, actors  # noqa: F401  (fixtures)
from tests.test_write_tickets import commit, error, headers, seed

pytestmark = pytest.mark.db
ROOT = Path(__file__).parents[1]


def _apply(cur, *names):
    for name in names:
        cur.execute((ROOT / 'migrations' / name).read_text())


@pytest.fixture
def oats(db_cursor):
    _apply(db_cursor, '101_kosher_oats_guard.sql', '103_yoshon_receiving.sql')
    data = seed(db_cursor)
    db_cursor.execute('UPDATE products SET kosher_controlled=true WHERE id=%s', (data['product_id'],))
    return data


def prepare(client, payload, key=None):
    response = client.post('/receive/prepare', json=payload, headers=headers(key))
    assert response.status_code == 200, response.text
    return response.json()


def codes(prepared):
    return [b['code'] for b in prepared['blockers']]


def lot_tier(cur, lot_id):
    cur.execute('SELECT kosher_tier FROM lots WHERE id=%s', (lot_id,))
    return cur.fetchone()['kosher_tier']


def test_oats_receipt_needs_a_choice_no_default(client, oats, actors):
    prepared = prepare(client, oats, actors['floor']['key'])
    assert codes(prepared) == ['RECEIVE_OATS_KIND_REQUIRED'] and prepared['can_commit'] is False
    blocker = prepared['blockers'][0]
    assert [c['value'] for c in blocker['choices']] == ['regular', 'yoshon']
    assert '10KGFLOA50' in blocker['message'] and blocker['message_es']
    response = commit(client, prepared, actors['floor']['key'])
    assert response.status_code == 409, response.text


def test_yoshon_receipt_creates_extra_kosher_lot_labelled_yoshon(client, db_cursor, oats, actors):
    prepared = prepare(client, oats | {'oats_kind': 'yoshon'}, actors['floor']['key'])
    assert prepared['can_commit'], prepared['blockers']
    assert prepared['draft']['kosher_tier'] == 'extra_kosher' and prepared['draft']['kosher_label'] == 'Yoshon'
    response = commit(client, prepared, actors['floor']['key'])
    assert response.status_code == 200, response.text
    body = response.json()
    assert body['kosher_tier'] == 'extra_kosher' and body['kosher_label'] == 'Yoshon'
    assert lot_tier(db_cursor, body['lot_id']) == 'extra_kosher'
    db_cursor.execute('SELECT kosher_tier,entered_by_actor_id FROM transactions WHERE id=%s', (body['transaction_id'],))
    txn = db_cursor.fetchone()
    assert txn['kosher_tier'] == 'extra_kosher' and txn['entered_by_actor_id'] == actors['floor']['id']
    receipt = client.get('/receipts/' + body['receipt_number'], headers=headers()).json()
    assert receipt['kosher_label'] == 'Yoshon'


def test_regular_receipt_creates_regular_lot(client, db_cursor, oats, actors):
    prepared = prepare(client, oats | {'oats_kind': 'regular'}, actors['floor']['key'])
    assert prepared['can_commit'] and prepared['draft']['kosher_label'] == 'Regular'
    response = commit(client, prepared, actors['floor']['key'])
    assert response.status_code == 200, response.text
    assert lot_tier(db_cursor, response.json()['lot_id']) == 'regular'


def test_choice_refused_for_other_ingredients(client, db_cursor, actors):
    _apply(db_cursor, '101_kosher_oats_guard.sql', '103_yoshon_receiving.sql')
    other = seed(db_cursor)
    prepared = prepare(client, other | {'oats_kind': 'yoshon'}, actors['floor']['key'])
    assert codes(prepared) == ['RECEIVE_OATS_KIND_NOT_APPLICABLE']
    plain = prepare(client, other, actors['floor']['key'])
    assert plain['can_commit'], plain['blockers']


def test_yoshon_delivery_onto_existing_regular_lot_refused(client, db_cursor, oats, actors):
    first = prepare(client, oats | {'oats_kind': 'regular'}, actors['floor']['key'])
    assert commit(client, first, actors['floor']['key']).status_code == 200
    again = prepare(client, oats | {'oats_kind': 'yoshon', 'bol_reference': oats['bol_reference'] + '-2'},
                    actors['floor']['key'])
    assert 'LOT_KOSHER_TIER_MISMATCH' in codes(again)
    assert 'is Regular; this delivery is Yoshon' in next(b for b in again['blockers']
                                                       if b['code'] == 'LOT_KOSHER_TIER_MISMATCH')['message']


def test_legacy_receive_route_also_needs_the_choice(client, db_cursor, oats):
    db_cursor.execute('SELECT name FROM products WHERE id=%s', (oats['product_id'],))
    name = db_cursor.fetchone()['name']
    db_cursor.execute('SELECT name FROM suppliers WHERE id=%s', (oats['supplier_id'],))
    supplier = db_cursor.fetchone()['name']
    body = {'mode': 'commit', 'product_name': name, 'cases': 2, 'case_size_lb': 25, 'shipper_name': supplier,
            'bol_reference': oats['bol_reference'], 'lot_code': oats['lot_code'],
            'supplier_lot_code': oats['supplier_lot_code']}
    error(client.post('/receive', json=body, headers=headers()), 409, 'RECEIVE_OATS_KIND_REQUIRED')
    response = client.post('/receive', json=body | {'oats_kind': 'yoshon'}, headers=headers())
    assert response.status_code == 200, response.text
    assert lot_tier(db_cursor, response.json()['lot_id']) == 'extra_kosher'


def test_without_103_marker_receiving_is_unchanged(client, db_cursor, oats, actors):
    db_cursor.execute("DELETE FROM migration_markers WHERE name='103_yoshon_receiving'")
    prepared = prepare(client, oats, actors['floor']['key'])
    assert prepared['can_commit'], prepared['blockers']
    assert prepared['draft']['kosher_tier'] == 'regular'


def test_trigger_keeps_extra_only_for_controlled_ingredients(db_cursor, oats):
    other = seed(db_cursor)
    for pid, expected in ((oats['product_id'], 'extra_kosher'), (other['product_id'], 'regular')):
        db_cursor.execute("INSERT INTO lots(product_id,lot_code,kosher_tier) VALUES (%s,%s,'extra_kosher') RETURNING kosher_tier",
                          (pid, 'TRIG-' + str(pid)))
        assert db_cursor.fetchone()['kosher_tier'] == expected


def test_trigger_down_restores_101(db_cursor, oats):
    _apply(db_cursor, 'down/103_yoshon_receiving_down.sql')
    db_cursor.execute("INSERT INTO lots(product_id,lot_code,kosher_tier) VALUES (%s,'TRIG-DOWN','extra_kosher') RETURNING kosher_tier",
                      (oats['product_id'],))
    assert db_cursor.fetchone()['kosher_tier'] == 'regular'


def test_103_refuses_without_101(db_cursor):
    db_cursor.execute("DELETE FROM migration_markers WHERE name='101_kosher_oats_guard'")
    db_cursor.execute('SAVEPOINT m103')
    with pytest.raises(psycopg2.Error, match='needs migration 101'):
        _apply(db_cursor, '103_yoshon_receiving.sql')
    db_cursor.execute('ROLLBACK TO SAVEPOINT m103')


def test_labels():
    assert kosher_tiers.label('extra_kosher', True) == 'Yoshon'
    assert kosher_tiers.label('extra_kosher', False) == 'EXTRA-KOSHER (SS)'
    assert kosher_tiers.fields({'kosher_tier': 'extra_kosher', 'type': 'ingredient'})['kosher_label'] == 'Yoshon'
    assert kosher_tiers.fields({'kosher_tier': 'extra_kosher', 'type': 'batch'})['kosher_label'] == 'EXTRA-KOSHER (SS)'
    assert kosher_tiers.fields({'kosher_tier': 'regular', 'type': 'ingredient'})['kosher_label'] == 'Regular'
