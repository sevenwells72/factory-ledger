"""Local synthetic supplier aliases. All changes roll back with the fixture."""
from pathlib import Path

import pytest
import psycopg2

import main
import resolution
import receive_matching
import supplier_joins
from tests.test_actor_attribution import actors, client
from tests.test_trusted_browsers import migrated, people
from tests.test_receive_po_matching import on, order, receive, storage, delivery
from tests.test_write_tickets import headers

pytestmark = pytest.mark.db
UP = Path('migrations/120_supplier_joins.sql').read_text()
DOWN = Path('migrations/down/120_supplier_joins_down.sql').read_text()
OWNER = {'X-FL-Person': 'Michael'}


@pytest.fixture
def pair(client, db_cursor, on, delivery, monkeypatch):
    monkeypatch.setenv('PERSON_SELECT_ENABLED', '1')
    db_cursor.execute("INSERT INTO migration_markers(name) VALUES ('113_owner_press_choice') ON CONFLICT DO NOTHING")
    db_cursor.execute(UP)
    db_cursor.execute(UP)
    db_cursor.execute("INSERT INTO suppliers(name) VALUES ('Cedar Sample Mill') RETURNING id")
    return {'keep_id': db_cursor.fetchone()['id'], 'duplicate_id': delivery['supplier_id']}


def preview(client, pair):
    r = client.post('/supplier-joins/preview', json=pair, headers=OWNER)
    assert r.status_code == 200, r.text
    return r.json()


def record(client, pair, **fields):
    body = dict(pair, preview=preview(client, pair)['preview'], reason='Checked sample paperwork', pressed_by='michael')
    return client.post('/supplier-joins/confirm', json=body | fields, headers=OWNER)


def test_preview_owner_and_change_of_mind(pair, client, db_cursor, actors, delivery):
    for role in ('floor', 'office'):
        assert client.get('/supplier-joins', headers=headers(actors[role]['key'])).status_code == 403
    assert client.get('/supplier-joins', headers=headers(actors['owner']['key'])).status_code == 200
    plan = preview(client, pair)
    assert record(client, pair, reason='  ').status_code == 422
    assert record(client, pair, pressed_by='assistant').status_code == 422
    order(db_cursor, delivery, 'SAMPLE-55')
    assert record(client, pair, preview=plan['preview']).status_code == 409
    assert supplier_joins.current(db_cursor, pair['duplicate_id']) == pair['duplicate_id']
    assert record(client, pair, pressed_by='assistant', go_ahead_words='Join the two sample names').status_code == 200
    db_cursor.execute('SELECT actor_id,pressed_by,go_ahead_words,before_values FROM supplier_join_events')
    audit = db_cursor.fetchone()
    assert audit['actor_id'] == actors['owner']['id'] and audit['pressed_by'] == 'assistant'
    assert audit['go_ahead_words'] == 'Join the two sample names'
    assert audit['before_values']['references']['expected_receipts'][0]['supplier_id'] == pair['duplicate_id']


def test_current_orders_search_and_undo(pair, client, db_cursor, delivery):
    keep, old = pair.values()
    er = order(db_cursor, delivery, 'EX-101')
    db_cursor.execute('SELECT name FROM suppliers WHERE id=%s', (old,))
    name = db_cursor.fetchone()['name']
    main.upsert_supplier_alias(db_cursor, old, 'Bright flour', delivery['product_id'], 10, 'bag', 'Sample')
    db_cursor.execute("INSERT INTO search_aliases(kind,alias,supplier_id) VALUES ('supplier','Cedar Sample Alias',%s)", (old,))
    r = record(client, pair)
    assert r.status_code == 200, r.text
    assert main.resolve_supplier(db_cursor, name)['id'] == keep
    assert main.find_supplier_alias(db_cursor, keep, 'Bright flour')['product_id'] == delivery['product_id']
    for text in (name, 'Cedar Sample Alias'):
        result = resolution.resolve(db_cursor, resolution.ResolveRequest(kind='supplier', query=text))
        assert result['match']['id'] == keep
    suppliers = client.get('/suppliers', params={'q': name}, headers=OWNER).json()['suppliers']
    assert keep in [s['id'] for s in suppliers] and old not in [s['id'] for s in suppliers]
    assert receive_matching.po_matches(db_cursor, 'EX101', keep, delivery['product_id']) == [er]
    assert receive_matching.open_orders(db_cursor, keep)[0]['id'] == er
    options = client.get('/receive/open-orders', params={'product_id': delivery['product_id']}, headers=OWNER)
    assert [(o['id'], o['supplier_id'], o['supplier_name']) for o in options.json()['orders']] == [
        (er, keep, 'Cedar Sample Mill')]
    undo = dict(pair, undo_of=r.json()['id'])
    assert record(client, undo).status_code == 200
    assert main.resolve_supplier(db_cursor, name)['id'] == old
    assert receive_matching.po_matches(db_cursor, 'EX101', keep, delivery['product_id']) == []
    db_cursor.execute(DOWN)
    db_cursor.execute('SELECT count(*) AS n FROM supplier_join_events')
    assert db_cursor.fetchone()['n'] == 2
    db_cursor.execute(UP)


def test_delivery_late_link_and_original_history(pair, client, db_cursor, actors, delivery):
    _, posted = receive(client, delivery, actors['floor']['key'])
    txn = posted['transaction_id']
    er = order(db_cursor, delivery, 'CASE-32', supplier_id=pair['keep_id'])
    def evidence():
        db_cursor.execute('''SELECT t.supplier_id,l.supplier_id AS lot_party,l.lot_code,tl.quantity_lb
            FROM transactions t JOIN transaction_lines tl ON t.id=tl.transaction_id
            JOIN lots l ON l.id=tl.lot_id WHERE t.id=%s''', (txn,))
        return db_cursor.fetchall()
    before = evidence()
    assert before
    counts = preview(client, pair)['counts']
    assert counts['transactions'] == counts['lots'] == counts['receive_matches'] == 1
    assert record(client, pair).status_code == 200
    assert receive_matching.unmatched(db_cursor)[0]['supplier_id'] == pair['keep_id']
    assert receive_matching.link_choices(db_cursor, pair['keep_id'], delivery['product_id'])[0]['id'] == er
    receive_matching.link(main, db_cursor, txn, er, actors['office'])
    assert evidence() == before
    db_cursor.execute('SELECT id FROM lots WHERE lot_code=%s', (delivery['lot_code'],))
    assert main._trace_lot_receipts(db_cursor, db_cursor.fetchone()['id'])[0]['supplier_name'] == 'Cedar Sample Mill'


def test_conflicts_and_unknown_reference_fail_closed(pair, client, db_cursor, delivery):
    order(db_cursor, delivery, 'TEMP-51')
    order(db_cursor, delivery, 'TEMP51', supplier_id=pair['keep_id'])
    r = client.post('/supplier-joins/preview', json=pair, headers=OWNER)
    assert r.status_code == 409 and 'TEMP-51' in r.text
    db_cursor.execute('CREATE TABLE fictitious_party (another_id integer REFERENCES suppliers(id))')
    r = client.post('/supplier-joins/preview', json=pair, headers=OWNER)
    assert r.status_code == 409 and 'fictitious_party.another_id' in r.text


def test_no_history_edits_or_down_with_active_join(pair, client, db_cursor):
    assert record(client, pair).status_code == 200
    for statement in ('DELETE FROM supplier_join_events', DOWN):
        db_cursor.execute('SAVEPOINT guard')
        with pytest.raises(psycopg2.Error):
            db_cursor.execute(statement)
        db_cursor.execute('ROLLBACK TO SAVEPOINT guard')


def test_joined_order_is_selected_at_receive_and_old_id_is_refused(pair, client, db_cursor, actors, delivery):
    er = order(db_cursor, delivery, 'SAMPLE-908')
    assert record(client, pair).status_code == 200
    key = actors['floor']['key']
    rejected = client.post('/receive/prepare', json=delivery, headers=headers(key))
    assert rejected.status_code == 422 or not rejected.json()['can_commit']
    _, posted = receive(client, delivery | {'supplier_id': pair['keep_id']}, key, po_number='SAMPLE908')
    assert posted['order_match']['matched']
    db_cursor.execute('SELECT expected_receipt_id FROM receive_matches WHERE transaction_id=%s', (posted['transaction_id'],))
    assert db_cursor.fetchone()['expected_receipt_id'] == er


def test_two_meanings_for_one_product_name(pair, client, db_cursor, delivery):
    for party in pair.values():
        main.upsert_supplier_alias(db_cursor, party, 'Demo blend', delivery['product_id'], party, 'bag', 'Demo')
    response = client.post('/supplier-joins/preview', json=pair, headers=OWNER)
    assert response.status_code == 409 and 'Demo blend' in response.text


def test_purchase_order_typeahead_keeps_one_supplier(pair, client, db_cursor):
    db_cursor.execute("UPDATE suppliers SET name='A1 Bakery Supply' WHERE id=%s", (pair['keep_id'],))
    db_cursor.execute("UPDATE suppliers SET name='A1 Baker' WHERE id=%s", (pair['duplicate_id'],))
    assert record(client, pair).status_code == 200
    for query in ('A1 Baker', 'A1 Bakery'):
        answer = client.post('/resolve', json=dict(kind='supplier', query=query,
                            context=dict(action='receive', group='office')), headers=OWNER).json()
        choices = answer.get('candidates') or [answer['match']]
        assert [c['id'] for c in choices] == [pair['keep_id']]
        assert choices[0]['label'] == 'A1 Bakery Supply'
