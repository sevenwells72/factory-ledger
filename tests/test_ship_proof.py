"""Signed paperwork photo required before Shipped (migration 107; card 06.2, build list B05)."""
from pathlib import Path

import psycopg2
import pytest

import ship_proof
from tests.test_actor_attribution import client, actors
from tests.test_write_tickets import headers, commit, error
from tests.test_ship_tickets import storage, shipping, upload, prepared, new_order

pytestmark = pytest.mark.db
MIGRATION = Path(__file__).resolve().parents[1] / 'migrations' / '107_ship_proof_required.sql'
DOWN = Path(__file__).resolve().parents[1] / 'migrations' / 'down' / '107_ship_proof_required_down.sql'
ACTIONS = ['ship_order', 'ship_standalone', 'ship_bulk']


@pytest.fixture
def proof_on(db_cursor):
    db_cursor.execute(MIGRATION.read_text())
    db_cursor.execute("SELECT id FROM actors WHERE active AND lower(name)='luz' ORDER BY id LIMIT 1")
    row = db_cursor.fetchone()
    if row:
        return row['id']
    db_cursor.execute("INSERT INTO actors(name,role,active,key_hash) VALUES ('Luz','office',true,md5(random()::text)) RETURNING id")
    return db_cursor.fetchone()['id']


def codes(prepared_ticket):
    return {w['code'] for w in prepared_ticket['warnings']}


def shipment(cur, sid):
    cur.execute('SELECT * FROM shipments WHERE id=%s', (sid,))
    return cur.fetchone()


@pytest.mark.parametrize('action', ACTIONS)
def test_before_107_nothing_changes(client, db_cursor, shipping, actors, action):
    key = actors['office']['key']
    p = prepared(client, shipping, key, action)
    assert p['can_commit'] and 'SHIP_PROOF_REQUIRED' not in codes(p) and 'proof' not in p['draft']
    r = commit(client, p, key)
    assert r.status_code == 200, r.text
    assert r.json()['proof_status'] == 'photo_pending' and r.json()['proof_due_at']
    note = client.post('/ship/prepare', json={'bol_reference': 'BOL-X', 'customer_id': shipping['customer'],
                                              'product_id': shipping['products']['food'], 'quantity_lb': 5,
                                              'order_reference': 'X', 'no_signed_copy_note': 'driver left'},
                       headers=headers(key))
    error(note, 422, 'NO_SIGNED_COPY_UNAVAILABLE')


@pytest.mark.parametrize('action', ACTIONS)
def test_no_proof_is_noted_on_draft_and_refused_at_record(client, db_cursor, shipping, actors, proof_on, action):
    key = actors['office']['key']
    p = prepared(client, shipping, key, action)
    # A note, not a blocker: the photo can still be added on the draft card before Record.
    assert p['can_commit'] and 'SHIP_PROOF_REQUIRED' in codes(p)
    error(commit(client, p, key), 422, 'SHIP_PROOF_REQUIRED')
    db_cursor.execute('SELECT count(*) AS n FROM shipments WHERE ticket_id=%s', (p['ticket_id'],))
    assert db_cursor.fetchone()['n'] == 0
    # The same draft records once a signed BOL photo is attached at Record.
    photo = upload(client, key, ticket_id=p['ticket_id'])
    r = commit(client, p, key, attachment_ids=[photo['id']])
    assert r.status_code == 200, r.text
    assert r.json()['proof_status'] == 'complete' and r.json()['proof_due_at'] is None


@pytest.mark.parametrize('kind', ['bol', 'signed_packing_slip'])
def test_photo_completes_proof_at_once(client, db_cursor, shipping, actors, proof_on, kind):
    key = actors['office']['key']
    photo = upload(client, key, kind)
    p = prepared(client, shipping, key, attachment_ids=[photo['id']])
    assert 'SHIP_PROOF_REQUIRED' not in codes(p) and p['draft']['proof'] == 'photo' and p['draft']['photo'] == 'attached'
    r = commit(client, p, key)
    assert r.status_code == 200, r.text
    s = shipment(db_cursor, r.json()['shipment_id'])
    assert s['proof_status'] == 'complete' and s['proof_due_at'] is None


def test_truck_photo_is_not_proof(client, db_cursor, shipping, actors, proof_on):
    key = actors['office']['key']
    truck = upload(client, key, 'truck_photo')
    p = prepared(client, shipping, key, attachment_ids=[truck['id']])
    assert 'SHIP_PROOF_REQUIRED' in codes(p)
    error(commit(client, p, key), 422, 'SHIP_PROOF_REQUIRED')


@pytest.mark.parametrize('action', ACTIONS)
def test_no_signed_copy_posts_and_tells_luz(client, db_cursor, shipping, actors, proof_on, action):
    key = actors['office']['key']
    p = prepared(client, shipping, key, action, no_signed_copy_note='  Driver   left before signing ')
    assert p['can_commit'] and 'SHIP_PROOF_REQUIRED' not in codes(p)
    assert p['draft']['proof'] == 'no_signed_copy' and p['draft']['no_signed_copy_note'] == 'Driver left before signing'
    r = commit(client, p, key)
    assert r.status_code == 200, r.text
    body = r.json()
    assert body['proof_status'] == 'no_signed_copy' and body['proof_due_at'] is None
    assert body['no_signed_copy']['notice_actor_id'] == proof_on
    s = shipment(db_cursor, body['shipment_id'])
    assert s['proof_status'] == 'no_signed_copy' and s['no_signed_copy_note'] == 'Driver left before signing'
    db_cursor.execute("SELECT * FROM exceptions WHERE kind='NO_SIGNED_COPY' AND shipment_id=%s", (s['id'],))
    rows = db_cursor.fetchall()
    assert len(rows) == 1 and rows[0]['owner_actor_id'] == proof_on and rows[0]['status'] == 'open'
    assert rows[0]['receipt_number'] == body['receipt_number'] and rows[0]['detail']['note'] == 'Driver left before signing'
    # The 23:59 photo chase never picks it up.
    from scripts.exceptions_sweep import sweep
    db_cursor.execute("UPDATE shipments SET proof_due_at=clock_timestamp()-interval '1 second' WHERE id=%s", (s['id'],))
    sweep(db_cursor)
    db_cursor.execute("SELECT count(*) AS n FROM exceptions WHERE kind='BOL_PHOTO_MISSING' AND shipment_id=%s", (s['id'],))
    assert db_cursor.fetchone()['n'] == 0
    # A photo found later is kept as evidence; the recorded choice and note stay.
    photo = upload(client, key)
    a = client.post(f"/shipments/{s['id']}/attachments", json={'attachment_id': photo['id']}, headers=headers(key))
    assert a.status_code == 200, a.text
    assert shipment(db_cursor, s['id'])['proof_status'] == 'no_signed_copy'


def test_notice_is_on_luz_list_and_owner_acknowledges(client, db_cursor, shipping, actors, proof_on):
    key = actors['office']['key']
    p = prepared(client, shipping, key, no_signed_copy_note='Customer picked up, no receipt')
    r = commit(client, p, key)
    assert r.status_code == 200, r.text
    exc = r.json()['no_signed_copy']['exception_id']
    seen = client.get(f'/exceptions/{exc}', headers=headers(key))
    assert seen.status_code == 200, seen.text
    assert seen.json()['owner']['id'] == proof_on and seen.json()['kind'] == 'NO_SIGNED_COPY'
    # Office cannot close exceptions today (permissions unchanged); the owner acknowledges.
    owner = client.get(f'/exceptions/{exc}', headers=headers(actors['owner']['key']))
    assert owner.json()['allowed_actions'] == ['acknowledged']


def test_owner_gets_notice_when_no_luz(client, db_cursor, shipping, actors, proof_on):
    db_cursor.execute("UPDATE actors SET active=false WHERE lower(name)='luz'")
    key = actors['office']['key']
    p = prepared(client, shipping, key, no_signed_copy_note='Driver left before signing')
    r = commit(client, p, key)
    assert r.status_code == 200, r.text
    db_cursor.execute("SELECT role FROM actors WHERE id=%s", (r.json()['no_signed_copy']['notice_actor_id'],))
    assert db_cursor.fetchone()['role'] == 'owner'


@pytest.mark.parametrize('note,code', [('ok', 'NO_SIGNED_COPY_NOTE_REQUIRED'), ('Driver left', 'PROOF_AMBIGUOUS')])
def test_bad_no_signed_copy_choices_refused(client, db_cursor, shipping, actors, proof_on, note, code):
    key = actors['office']['key']
    photo = upload(client, key)
    oid = new_order(client, shipping, key)
    body = {'bol_reference': 'BOL-A6', 'ship_all': True, 'no_signed_copy_note': note,
            'lot_confirmations': [{'lot_id': shipping['lot_id'], 'method': 'full_code', 'value': shipping['lot_code']}]}
    if code == 'PROOF_AMBIGUOUS':
        body['attachment_ids'] = [photo['id']]
    error(client.post(f'/sales/orders/{oid}/ship/prepare', json=body, headers=headers(key)), 422, code)


def test_photo_added_at_record_with_no_signed_copy_is_refused(client, db_cursor, shipping, actors, proof_on):
    key = actors['office']['key']
    p = prepared(client, shipping, key, no_signed_copy_note='Driver left before signing')
    photo = upload(client, key, ticket_id=p['ticket_id'])
    error(commit(client, p, key, attachment_ids=[photo['id']]), 422, 'PROOF_AMBIGUOUS')


def test_legacy_direct_ship_routes_refuse_commit_but_preview(client, db_cursor, shipping, actors, proof_on):
    key = actors['owner']['key']
    oid = new_order(client, shipping, actors['office']['key'])
    db_cursor.execute('SELECT name FROM products WHERE id=%s', (shipping['products']['food'],))
    product = db_cursor.fetchone()['name']
    db_cursor.execute('SELECT name FROM customers WHERE id=%s', (shipping['customer'],))
    customer = db_cursor.fetchone()['name']
    legacy = {'product_name': product, 'quantity_lb': 5, 'customer_name': customer, 'order_reference': 'L-107',
              'force_standalone': True}
    assert client.post('/ship', json={**legacy, 'mode': 'preview'}, headers=headers(key)).status_code == 200
    error(client.post('/ship', json={**legacy, 'mode': 'commit'}, headers=headers(key)), 409, 'SHIP_PROOF_REQUIRED')
    error(client.post('/ship/commit', json=legacy, headers=headers(key)), 409, 'SHIP_PROOF_REQUIRED')
    assert client.post(f'/sales/orders/{oid}/ship', json={'mode': 'preview', 'ship_all': True}, headers=headers(key)).status_code == 200
    error(client.post(f'/sales/orders/{oid}/ship', json={'mode': 'commit', 'ship_all': True}, headers=headers(key)), 409, 'SHIP_PROOF_REQUIRED')
    error(client.post(f'/sales/orders/{oid}/ship/commit', json={'ship_all': True}, headers=headers(key)), 409, 'SHIP_PROOF_REQUIRED')
    db_cursor.execute('SELECT count(*) AS n FROM shipments WHERE sales_order_id=%s', (oid,))
    assert db_cursor.fetchone()['n'] == 0


def test_note_check_constraint(db_cursor, shipping, actors, proof_on):
    db_cursor.execute("INSERT INTO shipments(customer_id,shipped_at) VALUES (%s,now()) RETURNING id", (shipping['customer'],))
    sid = db_cursor.fetchone()['id']
    for sql in ("UPDATE shipments SET proof_status='no_signed_copy' WHERE id=%s",
                "UPDATE shipments SET proof_status='no_signed_copy',no_signed_copy_note='Gone' WHERE id=%s",
                "UPDATE shipments SET proof_status='complete',no_signed_copy_note='Driver left' WHERE id=%s"):
        db_cursor.execute('SAVEPOINT bad')
        with pytest.raises(psycopg2.errors.CheckViolation):
            db_cursor.execute(sql, (sid,))
        db_cursor.execute('ROLLBACK TO SAVEPOINT bad')
    db_cursor.execute("UPDATE shipments SET proof_status='no_signed_copy',no_signed_copy_note='Driver left' WHERE id=%s", (sid,))


def test_migration_reruns_and_down_reverses(db_cursor):
    up = MIGRATION.read_text()
    db_cursor.execute(up)
    db_cursor.execute(up)
    db_cursor.execute("SELECT count(*) AS n FROM migration_markers WHERE name=%s", (ship_proof.MARKER,))
    assert db_cursor.fetchone()['n'] == 1
    db_cursor.execute(DOWN.read_text())
    assert not ship_proof.active(db_cursor)
    db_cursor.execute("SELECT count(*) AS n FROM information_schema.columns WHERE table_name='shipments' AND column_name='no_signed_copy_note'")
    assert db_cursor.fetchone()['n'] == 0
    db_cursor.execute(up)
    assert ship_proof.active(db_cursor)


def test_down_refuses_once_used(client, db_cursor, shipping, actors, proof_on):
    key = actors['office']['key']
    assert commit(client, prepared(client, shipping, key, no_signed_copy_note='Driver left'), key).status_code == 200
    db_cursor.execute('SAVEPOINT down')
    with pytest.raises(psycopg2.errors.RaiseException):
        db_cursor.execute(DOWN.read_text())
    db_cursor.execute('ROLLBACK TO SAVEPOINT down')
