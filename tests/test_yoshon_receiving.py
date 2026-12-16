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
import shift_summary as ss
from tests import stock_rule_helpers
from tests.test_shift_summary import summary, section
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
    # A tab still running the old screen code has no buttons: the message says to reload.
    assert 'reload this page' in blocker['message'] and 'recarga esta página' in blocker['message_es']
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


def lot_state(cur, lot_id):
    cur.execute("""SELECT l.kosher_tier,
                          (SELECT COALESCE(SUM(tl.quantity_lb),0) FROM transaction_lines tl
                             JOIN transactions t ON t.id=tl.transaction_id
                            WHERE tl.lot_id=l.id AND t.status='posted') AS stock_lb,
                          (SELECT COUNT(DISTINCT tl.transaction_id) FROM transaction_lines tl WHERE tl.lot_id=l.id) AS postings
                   FROM lots l WHERE l.id=%s""", (lot_id,))
    return dict(cur.fetchone())


@pytest.mark.parametrize('first_kind,second_kind,lot_is,delivery_is', [
    ('regular', 'yoshon', 'Regular', 'Yoshon'),
    ('yoshon', 'regular', 'Yoshon', 'Regular'),   # the reverse direction (Codex finding 4)
])
def test_delivery_of_the_other_kind_onto_an_existing_lot_is_refused(client, db_cursor, oats, actors,
                                                                    first_kind, second_kind, lot_is, delivery_is):
    key = actors['floor']['key']
    first = prepare(client, oats | {'oats_kind': first_kind}, key)
    done = commit(client, first, key)
    assert done.status_code == 200, done.text
    lot_id = done.json()['lot_id']
    before = lot_state(db_cursor, lot_id)
    second = oats | {'oats_kind': second_kind, 'bol_reference': oats['bol_reference'] + '-2'}
    if stock_rule_helpers.enabled(db_cursor):
        # Migration 098 on: every delivery gets its own lot, refused before the tier check.
        error(client.post('/receive/prepare', json=second, headers=headers(key)), 409, 'LOT_ALREADY_HAS_STOCK')
    else:
        again = prepare(client, second, key)
        assert again['can_commit'] is False
        blocker = next(b for b in again['blockers'] if b['code'] == 'LOT_KOSHER_TIER_MISMATCH')
        assert f'is {lot_is}. This delivery is {delivery_is}, so' in blocker['message']
        assert f'es {lot_is}. Esta entrega es {delivery_is}, así' in blocker['message_es']
        assert 'will add to existing' not in str(again['draft'])
        refused = commit(client, again, key)
        assert refused.status_code == 409, refused.text
    assert lot_state(db_cursor, lot_id) == before   # same tier, same stock, no new posting


def test_yoshon_receipt_reads_yoshon_in_receipt_detail_and_shift_summary(client, db_cursor, oats, actors):
    key = actors['floor']['key']
    response = commit(client, prepare(client, oats | {'oats_kind': 'yoshon'}, key), key)
    assert response.status_code == 200, response.text
    number = response.json()['receipt_number']
    receipt = client.get('/receipts/' + number, headers=headers()).json()
    assert receipt['transactions'] and receipt['lots']
    assert {t['kosher_label'] for t in receipt['transactions']} == {'Yoshon'}
    assert {lot['kosher_label'] for lot in receipt['lots']} == {'Yoshon'}
    assert 'product_type' not in receipt['lots'][0] and 'ingredient_only' not in receipt['transactions'][0]
    row = next(r for r in section(summary(client, key), ss.ACTION_SECTION['receive'])['rows']
               if r['receipt_number'] == number)
    flag = next(f for f in row['flags'] if f['code'] == 'EXTRA_KOSHER')
    assert flag['message'] == 'Yoshon' and flag['message_es'] == 'Yoshon'
    assert row['line_en'].endswith('  Yoshon') and row['line_es'].endswith('  Yoshon')
    assert 'EXTRA-KOSHER (SS)' not in row['line_en'] + row['line_es']


def test_upgraded_oats_lot_reads_yoshon_on_its_receipt_before_103(client, db_cursor, oats, actors):
    db_cursor.execute("DELETE FROM migration_markers WHERE name='103_yoshon_receiving'")
    key = actors['floor']['key']
    response = commit(client, prepare(client, oats, key), key)
    assert response.status_code == 200, response.text
    body = response.json()
    db_cursor.execute("UPDATE lots SET kosher_tier='extra_kosher',kosher_attested_by_actor_id=%s,kosher_attested_at=now() WHERE id=%s",
                      (actors['owner']['id'], body['lot_id']))
    receipt = client.get('/receipts/' + body['receipt_number'], headers=headers()).json()
    lot = next(lot for lot in receipt['lots'] if lot['id'] == body['lot_id'])
    assert lot['kosher_tier'] == 'extra_kosher' and lot['kosher_label'] == 'Yoshon'
    # The delivery itself was received Regular, and still says so.
    assert {t['kosher_label'] for t in receipt['transactions']} == {'Regular'}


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


def test_found_oats_are_regular_and_the_draft_says_so(client, db_cursor, oats, actors):
    """Owner, 2026-12-09: Found has no Regular/Yoshon choice; found Oats are Regular, said on screen."""
    key = actors['floor']['key']
    payload = {'product_id': oats['product_id'], 'quantity': 20, 'reason_code': 'physical_count',
               'occurred_at': oats['occurred_at']}
    response = client.post('/inventory/found/prepare', json=payload, headers=headers(key))
    assert response.status_code == 200, response.text
    prepared = response.json()
    notice = prepared['draft']['oats_found_notice']
    assert notice['code'] == 'FOUND_OATS_REGULAR'
    assert 'recorded as Regular' in notice['message'] and 'Yoshon' in notice['message']
    assert 'se registra como Regular' in notice['message_es']
    assert prepared['draft']['kosher_tier'] == 'regular'
    # Before 103 and for any other product the draft keeps its earlier shape.
    db_cursor.execute("DELETE FROM migration_markers WHERE name='103_yoshon_receiving'")
    before = client.post('/inventory/found/prepare', json=payload, headers=headers(key)).json()
    assert 'oats_found_notice' not in before['draft']
