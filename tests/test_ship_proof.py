"""Signed paperwork photo required before Shipped (migration 107; card 06.2, build list B05)."""
from pathlib import Path

from hashlib import sha256

import psycopg2
import pytest

import main

import ship_proof
from tests.test_actor_attribution import client, actors
from tests.test_write_tickets import headers, commit, error
from tests.test_ship_tickets import storage, shipping, upload, prepared, new_order
from tests.test_trusted_browsers import migrated, people  # noqa: F401

pytestmark = pytest.mark.db
MIGRATION = Path(__file__).resolve().parents[1] / 'migrations' / '107_ship_proof_required.sql'
DOWN = Path(__file__).resolve().parents[1] / 'migrations' / 'down' / '107_ship_proof_required_down.sql'
ACTIONS = ['ship_order', 'ship_standalone', 'ship_bulk']


LUZ_KEY = 'actor-key-luz-b05'


@pytest.fixture
def proof_on(db_cursor):
    db_cursor.execute(MIGRATION.read_text())
    db_cursor.execute("UPDATE actors SET active=false WHERE lower(name)='luz'")
    db_cursor.execute("INSERT INTO actors(name,role,active,key_hash) VALUES ('Luz','office',true,%s) RETURNING id",
                      (sha256(LUZ_KEY.encode()).hexdigest(),))
    luz = db_cursor.fetchone()['id']
    main._reset_actor_cache()
    return luz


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
    assert p['draft']['photo'] == 'no_signed_copy'       # not "pending": the draft says what was chosen (Codex review)
    r = commit(client, p, key)
    assert r.status_code == 200, r.text
    body = r.json()
    assert body['proof_status'] == 'no_signed_copy' and body['proof_due_at'] is None
    assert body['no_signed_copy_note'] == 'Driver left before signing'   # the receipt shows the worker's words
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
    # A photo found later is kept as evidence and closes Luz's item; the recorded choice and note stay.
    photo = upload(client, key)
    a = client.post(f"/shipments/{s['id']}/attachments", json={'attachment_id': photo['id']}, headers=headers(key))
    assert a.status_code == 200, a.text
    assert shipment(db_cursor, s['id'])['proof_status'] == 'no_signed_copy'
    db_cursor.execute('SELECT status,resolution_kind FROM exceptions WHERE id=%s', (rows[0]['id'],))
    assert dict(db_cursor.fetchone()) == {'status': 'resolved', 'resolution_kind': 'photo_attached'}


def test_luz_acknowledges_her_own_notice(client, db_cursor, shipping, actors, proof_on):
    key = actors['office']['key']
    p = prepared(client, shipping, key, no_signed_copy_note='Customer picked up, no receipt')
    r = commit(client, p, key)
    assert r.status_code == 200, r.text
    exc = r.json()['no_signed_copy']['exception_id']
    seen = client.get(f'/exceptions/{exc}', headers=headers(LUZ_KEY))
    assert seen.status_code == 200, seen.text
    assert seen.json()['owner']['id'] == proof_on and seen.json()['allowed_actions'] == ['photo_attached', 'acknowledged']
    # Another office person sees it but cannot close it.
    other = client.get(f'/exceptions/{exc}', headers=headers(key))
    assert other.json()['allowed_actions'] == []
    error(client.post(f'/exceptions/{exc}/resolve', json={'resolution_kind': 'acknowledged', 'note': 'Seen it, thanks'},
                      headers=headers(key)), 403, 'ROLE_NOT_ALLOWED')
    error(client.post(f'/exceptions/{exc}/resolve', json={'resolution_kind': 'waived', 'note': 'Not needed here'},
                      headers=headers(LUZ_KEY)), 403, 'ROLE_NOT_ALLOWED')   # only the photo or a set reason is hers
    # A floor login cannot close it either, on any route (review of #266).
    floor = actors['floor']['key']
    assert client.get(f'/exceptions/{exc}', headers=headers(floor)).json()['allowed_actions'] == []
    for route in ('resolve', 'resolve/prepare'):
        error(client.post(f'/exceptions/{exc}/{route}', json={'resolution_kind': 'acknowledged', 'note': 'Seen it, thanks'},
                          headers=headers(floor)), 403, 'ROLE_NOT_ALLOWED')
    # The owner still can (shown, not used here).
    assert client.get(f'/exceptions/{exc}', headers=headers(actors['owner']['key'])).json()['allowed_actions'] == ['photo_attached', 'acknowledged']
    # Luz closes it through the receipt flow the review list uses (prepare, then Record).
    prep = client.post(f'/exceptions/{exc}/resolve/prepare', json={'resolution_kind': 'acknowledged', 'note': 'Called the customer',
                             'reason_code': 'customer_confirmed'},
                       headers=headers(LUZ_KEY))
    assert prep.status_code == 200, prep.text
    done = commit(client, prep.json(), LUZ_KEY)
    assert done.status_code == 200, done.text
    db_cursor.execute('SELECT status,resolution_kind,resolved_by_actor_id FROM exceptions WHERE id=%s', (exc,))
    assert dict(db_cursor.fetchone()) == {'status': 'resolved', 'resolution_kind': 'acknowledged', 'resolved_by_actor_id': proof_on}


def test_luz_acknowledges_her_notice_signed_in_by_name_button(client, db_cursor, shipping, actors, proof_on, people):
    # Codex review of PR 266: Luz signs in by tapping her name. That sign-in carries the staff_selected role,
    # not office, and she could not close her own notice. The notice goes to the person behind the "Luz"
    # button (people fixture: person_choices), and only that person may acknowledge it.
    key = actors['owner']['key']
    r = commit(client, prepared(client, shipping, key, no_signed_copy_note='Driver left before signing'), key)
    assert r.status_code == 200, r.text
    notice = r.json()['no_signed_copy']
    exc = notice['exception_id']
    assert notice['notice_actor_id'] == people['luz']
    luz, arturo, miriam = ({'X-FL-Person': name} for name in ('Luz', 'Arturo', 'Miriam'))
    assert client.get(f'/exceptions/{exc}', headers=luz).json()['allowed_actions'] == ['photo_attached', 'acknowledged']
    for other in (arturo, miriam):
        assert client.get(f'/exceptions/{exc}', headers=other).json()['allowed_actions'] == []
        for route in ('resolve', 'resolve/prepare'):
            error(client.post(f'/exceptions/{exc}/{route}', json={'resolution_kind': 'acknowledged', 'note': 'Seen it, thanks'},
                              headers=other), 403, 'ROLE_NOT_ALLOWED')
    error(client.post(f'/exceptions/{exc}/resolve', json={'resolution_kind': 'waived', 'note': 'Not needed here'},
                      headers=luz), 403, 'ROLE_NOT_ALLOWED')        # only the photo or a set reason is hers
    prep = client.post(f'/exceptions/{exc}/resolve/prepare', json={'resolution_kind': 'acknowledged', 'note': 'Called the customer',
                             'reason_code': 'customer_confirmed'},
                       headers=luz)
    assert prep.status_code == 200, prep.text
    done = client.post('/tickets/' + prep.json()['ticket'] + '/commit', json={'payload_hash': prep.json()['payload_hash']}, headers=luz)
    assert done.status_code == 200, done.text
    db_cursor.execute('SELECT status,resolution_kind,resolved_by_actor_id FROM exceptions WHERE id=%s', (exc,))
    assert dict(db_cursor.fetchone()) == {'status': 'resolved', 'resolution_kind': 'acknowledged', 'resolved_by_actor_id': people['luz']}


def test_name_button_staff_still_cannot_close_other_owner_kinds(client, db_cursor, shipping, actors, proof_on, people):
    # The name-button change is only for the person's own NO_SIGNED_COPY notice: another owner-only kind
    # assigned to Luz stays closed to her.
    db_cursor.execute("""INSERT INTO exceptions(kind,status,severity,owner_actor_id,detail)
                         VALUES ('LATE_ENTRY','open','warn',%s,'{}') RETURNING id""", (people['luz'],))
    exc = db_cursor.fetchone()['id']
    luz = {'X-FL-Person': 'Luz'}
    assert 'acknowledged' not in client.get(f'/exceptions/{exc}', headers=luz).json()['allowed_actions']
    error(client.post(f'/exceptions/{exc}/resolve', json={'resolution_kind': 'acknowledged', 'note': 'Seen it, thanks'},
                      headers=luz), 403, 'ROLE_NOT_ALLOWED')


def test_notice_never_goes_to_a_floor_person_named_luz(client, db_cursor, shipping, actors, proof_on):
    # Codex review of PR 266: with no name-button record, an active FLOOR person named Luz with a lower id
    # once took the notice and nobody but the owner could close it.
    db_cursor.execute("UPDATE actors SET role='floor' WHERE id=%s", (proof_on,))
    db_cursor.execute("INSERT INTO actors(name,role,active,key_hash) VALUES ('LUZ','office',true,%s) RETURNING id", ('e' * 64,))
    office_luz = db_cursor.fetchone()['id']
    main._reset_actor_cache()
    key = actors['office']['key']
    r = commit(client, prepared(client, shipping, key, no_signed_copy_note='Driver left before signing'), key)
    assert r.status_code == 200, r.text
    assert office_luz > proof_on and r.json()['no_signed_copy']['notice_actor_id'] == office_luz   # not the floor one


def test_office_still_cannot_close_other_kinds(client, db_cursor, shipping, actors, proof_on):
    db_cursor.execute("""INSERT INTO exceptions(kind,status,severity,owner_actor_id,detail)
                         VALUES ('LATE_ENTRY','open','warn',%s,'{}') RETURNING id""", (proof_on,))
    exc = db_cursor.fetchone()['id']
    assert client.get(f'/exceptions/{exc}', headers=headers(LUZ_KEY)).json()['allowed_actions'] == []
    error(client.post(f'/exceptions/{exc}/resolve', json={'resolution_kind': 'acknowledged', 'note': 'Seen it, thanks'},
                      headers=headers(LUZ_KEY)), 403, 'ROLE_NOT_ALLOWED')
    error(client.post(f'/exceptions/{exc}/resolve/prepare', json={'resolution_kind': 'acknowledged', 'note': 'Seen it, thanks'},
                      headers=headers(LUZ_KEY)), 403, 'ROLE_NOT_ALLOWED')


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


@pytest.mark.parametrize('action', ACTIONS)
@pytest.mark.parametrize('paper,label', [('bol','Bill of lading'), ('pickup_receipt','Pickup receipt'), ('packing_slip','Packing slip')])
def test_numberless_paper_uses_our_real_number_and_requires_proof(client, db_cursor, shipping, actors, proof_on, action, paper, label):
    key = actors['office']['key']
    p = prepared(client, shipping, key, action, paper_type=paper, bol_reference='', no_paper_number=True)
    assert 'Factory Ledger' in p['draft']['bol_reference']
    error(commit(client, p, key), 422, 'SHIP_PROOF_REQUIRED')
    photo = upload(client, key)
    result = commit(client, p, key, attachment_ids=[photo['id']])
    assert result.status_code == 200, result.text
    saved = result.json()
    ref = 'order #'+p['draft']['order'] if action=='ship_order' else 'receipt #'+saved['receipt_number']
    wanted = label+' · Factory Ledger '+ref
    assert saved['bol_reference'] == wanted
    assert saved['paper_type'] == paper
    detail = client.get('/receipts/'+saved['receipt_number'],headers=headers(key)).json()
    assert detail['shipment']['bol_reference'] == wanted
    assert detail['response']['paper_type'] == paper
    import lot_trace
    graph = lot_trace.forward(db_cursor, shipping['lot_id'], main)
    assert {s['bol_reference'] for lot in graph['lots'] for s in lot['shipments']} == {wanted}
    db_cursor.execute('SELECT bol_reference FROM shipments WHERE id=%s',(saved['shipment_id'],))
    assert db_cursor.fetchone()['bol_reference'] == wanted
    db_cursor.execute('SELECT DISTINCT bol_reference FROM transactions WHERE ticket_id=%s',(p['ticket_id'],))
    assert [r['bol_reference'] for r in db_cursor.fetchall()] == [wanted]
    assert commit(client, p, key, attachment_ids=[photo['id']]).json()['bol_reference'] == wanted


@pytest.mark.parametrize('number', ['NO BOL','N/A','-','  n.a. ', '---','NO BOL today','sin número'])
def test_placeholders_refused_in_both_languages(client, shipping, actors, number):
    key = actors['office']['key']
    r = client.post('/ship/prepare', json={'paper_type':'pickup_receipt','bol_reference':number,
        'customer_id':shipping['customer'],'order_reference':'Sample-32','product_id':shipping['products']['food'],
        'lot_id':shipping['lot_id'],'quantity_lb':50},headers=headers(key))
    error(r,422,'PAPER_NUMBER_INVALID')
    assert 'número' in r.json()['detail']['message_es']


def test_numbered_packing_slip_with_no_signed_copy(client, shipping, actors, proof_on):
    key = actors['office']['key']
    p = prepared(client, shipping, key, paper_type='packing_slip',bol_reference='PS-702',
                 no_signed_copy_note='Sample carrier left with both copies')
    r = commit(client,p,key)
    assert r.status_code==200,r.text
    assert r.json()['bol_reference']=='Packing slip · PS-702'
    assert r.json()['proof_status']=='no_signed_copy'


@pytest.mark.parametrize('action', ACTIONS)
def test_driver_bol_is_extra_evidence_only(client, db_cursor, shipping, actors, proof_on, action):
    key = actors['office']['key']
    driver = upload(client, key, 'truck_photo')['id']
    p = prepared(client, shipping, key, action, driver_bol_reference='  D-45 ', driver_bol_attachment_id=driver)
    assert p['draft']['driver_bol_reference'] == 'D-45' and 'SHIP_PROOF_REQUIRED' in codes(p)
    error(commit(client, p, key), 422, 'SHIP_PROOF_REQUIRED')
    signed = upload(client, key, ticket_id=p['ticket_id'])['id']
    r = commit(client, p, key, attachment_ids=[signed])
    assert r.status_code == 200, r.text
    result = r.json()
    assert result['bol_reference'] == 'BOL-A6' and result['driver_bol_reference'] == 'D-45'
    assert result['driver_bol_attachment_id'] == driver and result['proof_status'] == 'complete'
    assert {a['id'] for a in result['attachments'] if a['shipment_id'] == result['shipment_id']} == {signed, driver}


def test_driver_paper_keeps_luz_review_open(client, db_cursor, shipping, actors, proof_on):
    key = actors['office']['key']
    driver = upload(client, key, 'truck_photo')['id']
    p = prepared(client, shipping, key, driver_bol_attachment_id=driver, no_signed_copy_note='Driver kept the copy')
    r = commit(client, p, key)
    assert r.status_code == 200, r.text
    assert r.json()['proof_status'] == 'no_signed_copy'
    db_cursor.execute("SELECT status FROM exceptions WHERE shipment_id=%s AND kind='NO_SIGNED_COPY'",
                      (r.json()['shipment_id'],))
    assert db_cursor.fetchone()['status'] == 'open'
