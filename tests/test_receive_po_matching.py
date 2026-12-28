"""Receiving: PO number matching, unmatched deliveries, late links, paperwork photo
(migration 111, receive_matching.py), LOCAL test database only.

Owner decisions: match by PO number, no match = saved unmatched and Luz links it;
the oldest-open-order match stops (2026-12-10). Arturo types the PO or picks from
the supplier's open orders ("none of these"); forgiving match (spaces, capitals,
dashes); another supplier's PO is unmatched; Luz and Michael link late and undo a
wrong link; BOL photo on every delivery; "No paperwork came" = photo + note, Luz
told; a photo that will not upload still saves and opens a "photo missing" item for
Arturo due 23:59 like shipping, Luz told (2026-12-11); Arturo closes it with the
photo, only Michael waives (2026-12-14). Oats orders marked Regular/Yoshon: a
notice to Luz and Michael when the dock choice differs; the delivery never changes.
"""
from datetime import datetime, time as day_time
from pathlib import Path

import pytest

import main
import receive_matching
import exceptions_enforcement
from tests.test_actor_attribution import client, actors  # noqa: F401  (fixtures)
from tests.test_trusted_browsers import migrated, people  # noqa: F401
from tests.test_write_tickets import commit, error, headers, seed, direct_receive

pytestmark = pytest.mark.db
ROOT = Path(__file__).resolve().parents[1]
MIGRATION = ROOT / 'migrations/111_receive_po_matching.sql'
DOWN = ROOT / 'migrations/down/111_receive_po_matching_down.sql'
NOTICES = ROOT / 'migrations/109_person_notices.sql'
PNG = b'\x89PNG\r\n\x1a\nreceive-po-matching'


@pytest.fixture(autouse=True)
def storage(tmp_path, monkeypatch):
    monkeypatch.setenv('EVIDENCE_STORAGE_DIR', str(tmp_path / 'evidence'))


@pytest.fixture
def on(db_cursor, people):
    db_cursor.execute(NOTICES.read_text())
    db_cursor.execute(MIGRATION.read_text())
    return people


@pytest.fixture
def delivery(db_cursor):
    return seed(db_cursor)


def order(cur, data, reference=None, qty=50, supplier_id=None, product_id=None, oats_kind=None):
    cur.execute('''INSERT INTO expected_receipts(product_id,supplier_id,expected_qty,reference_number,status)
                   VALUES (%s,%s,%s,%s,'open') RETURNING id''',
                (product_id or data['product_id'], supplier_id or data['supplier_id'], qty, reference))
    er = cur.fetchone()['id']
    if oats_kind:
        cur.execute('UPDATE expected_receipts SET oats_kind=%s WHERE id=%s', (oats_kind, er))
    return er


def upload(client, key, kind='bol'):
    r = client.post('/attachments', data={'kind': kind}, files={'file': ('p.png', PNG, 'image/png')},
                    headers=headers(key))
    assert r.status_code == 200, r.text
    return r.json()


def prepare(client, payload, key):
    r = client.post('/receive/prepare', json=payload, headers=headers(key))
    assert r.status_code == 200, r.text
    return r.json()


def receive(client, payload, key, **extra):
    prepared = prepare(client, payload | extra, key)
    assert prepared['can_commit'], prepared['blockers']
    r = commit(client, prepared, key, acknowledged_warnings=[w['code'] for w in prepared['warnings'] if w['requires_ack']])
    assert r.status_code == 200, r.text
    return prepared, r.json()


def match_row(cur, txn):
    cur.execute('SELECT * FROM receive_matches WHERE transaction_id=%s', (txn,))
    return cur.fetchone()


def notices(cur, kind=None):
    cur.execute('SELECT * FROM notices' + (' WHERE kind=%s' if kind else '') + ' ORDER BY id', (kind,) if kind else ())
    return cur.fetchall()


def photo_items(cur, txn):
    cur.execute("SELECT * FROM exceptions WHERE kind='RECEIVE_PHOTO_MISSING' AND transaction_id=%s", (txn,))
    return cur.fetchall()


def codes(items):
    return [i['code'] for i in items]


def er_txn(cur, txn):
    cur.execute('SELECT expected_receipt_id FROM transactions WHERE id=%s', (txn,))
    return cur.fetchone()['expected_receipt_id']


# ---------------------------------------------------------------------------
# Migration
# ---------------------------------------------------------------------------
def test_migration_needs_109_and_reruns_cleanly(db_cursor, people):
    db_cursor.execute('SAVEPOINT before_111')
    with pytest.raises(Exception, match='needs migration 109'):
        db_cursor.execute(MIGRATION.read_text())
    db_cursor.execute('ROLLBACK TO SAVEPOINT before_111')
    db_cursor.execute(NOTICES.read_text())
    db_cursor.execute(MIGRATION.read_text())
    db_cursor.execute(MIGRATION.read_text())
    assert receive_matching.active(db_cursor)
    db_cursor.execute("SELECT pg_get_constraintdef(oid) AS d FROM pg_constraint WHERE conname='exceptions_kind_check'")
    definition = db_cursor.fetchone()['d']
    assert definition.count('RECEIVE_PHOTO_MISSING') == 1 and 'BOL_PHOTO_MISSING' in definition
    for table in ('receive_matches', 'receive_order_links'):
        db_cursor.execute('SELECT relrowsecurity FROM pg_class WHERE relname=%s', (table,))
        assert db_cursor.fetchone()['relrowsecurity'] is True
    assert 'DROP' not in '\n'.join(l for l in MIGRATION.read_text().splitlines()
                                   if not l.strip().startswith('--') and not l.startswith('        '))


def test_down_refuses_once_a_delivery_is_recorded_and_up_down_up_when_empty(client, db_cursor, on, delivery, actors):
    db_cursor.execute(DOWN.read_text())
    assert not receive_matching.active(db_cursor)
    db_cursor.execute(DOWN.read_text())          # Codex review of cacb10d (P2): a second run is a no-op
    assert 'DROP' not in '\n'.join(l for l in DOWN.read_text().splitlines()
                                   if not l.strip().startswith('--') and 'EXECUTE' not in l)
    db_cursor.execute(MIGRATION.read_text())
    receive(client, delivery, actors['floor']['key'])
    db_cursor.execute('SAVEPOINT down_111')
    with pytest.raises(Exception, match='deliveries on record'):
        db_cursor.execute(DOWN.read_text())
    db_cursor.execute('ROLLBACK TO SAVEPOINT down_111')


# ---------------------------------------------------------------------------
# Before 111: nothing changes
# ---------------------------------------------------------------------------
def test_before_111_the_oldest_open_order_still_matches_and_new_fields_are_refused(client, db_cursor, delivery, actors):
    er = order(db_cursor, delivery)
    prepared = prepare(client, delivery, actors['floor']['key'])
    assert prepared['draft']['expected_receipt_match']['id'] == er and 'order_match' not in prepared['draft']
    refused = prepare(client, delivery | {'po_number': 'PO 1'}, actors['floor']['key'])
    assert codes(refused['blockers']) == ['RECEIVE_MATCHING_UNAVAILABLE'] and refused['can_commit'] is False
    r = client.get('/receive/open-orders', params={'supplier_id': delivery['supplier_id']},
                   headers=headers(actors['floor']['key']))
    assert r.status_code == 200 and r.json()['available'] is False


def test_payload_hash_of_an_ordinary_receipt_is_unchanged(client, db_cursor, delivery, actors):
    prepared = prepare(client, delivery, actors['floor']['key'])
    db_cursor.execute('SELECT payload FROM write_tickets WHERE id=%s', (prepared['ticket_id'],))
    payload = db_cursor.fetchone()['payload']
    assert not set(receive_matching.NEW_FIELDS) & set(payload) and 'order_match' not in payload


# ---------------------------------------------------------------------------
# At the dock
# ---------------------------------------------------------------------------
def test_no_po_is_unmatched_never_the_oldest_open_order(client, db_cursor, on, delivery, actors):
    er = order(db_cursor, delivery, 'PO-77')
    prepared, result = receive(client, delivery, actors['floor']['key'])
    assert prepared['draft']['expected_receipt_match'] is None
    assert prepared['draft']['order_match']['how'] == 'no_po'
    assert {'DELIVERY_UNMATCHED', 'RECEIVE_PHOTO_REQUIRED'} <= set(codes(prepared['warnings']))
    assert all(w['requires_ack'] is False for w in prepared['warnings'] if w['code'] in
               ('DELIVERY_UNMATCHED', 'RECEIVE_PHOTO_REQUIRED'))
    txn = result['transaction_id']
    assert er_txn(db_cursor, txn) is None
    row = match_row(db_cursor, txn)
    assert row['match_how'] == 'no_po' and row['expected_receipt_id'] is None and row['paperwork'] == 'photo_missing'
    assert result['order_match']['matched'] is False
    (luz,) = notices(db_cursor, 'unmatched_delivery')
    assert luz['recipient_name'] == 'Luz' and luz['email_status'] == 'pending' and luz['link'] == 'unmatched-deliveries.html'
    db_cursor.execute('SELECT status FROM expected_receipts WHERE id=%s', (er,))
    assert db_cursor.fetchone()['status'] == 'open'


def test_missing_photo_opens_one_item_for_arturo_due_2359_and_tells_luz(client, db_cursor, on, delivery, actors):
    _, result = receive(client, delivery, actors['floor']['key'])
    (item,) = photo_items(db_cursor, result['transaction_id'])
    assert item['owner_actor_id'] == actors['floor']['id'] and item['status'] == 'open'
    occurred = datetime.fromisoformat(delivery['occurred_at']).astimezone(main.PLANT_TIMEZONE).date()
    assert item['due_at'] == datetime.combine(occurred, day_time(23, 59), main.PLANT_TIMEZONE)
    assert result['photo_missing_exception_id'] == item['id']
    by = {n['recipient_name']: n for n in notices(db_cursor, 'receive_photo_missing')}
    assert set(by) == {'Luz', 'Arturo'}
    assert by['Luz']['email_status'] == 'pending' and by['Arturo']['email_status'] == 'none'


def test_po_number_match_is_forgiving_and_settles_the_order(client, db_cursor, on, delivery, actors):
    er = order(db_cursor, delivery, 'po-12 34', qty=50)
    key = actors['floor']['key']
    photo = upload(client, key)
    prepared, result = receive(client, delivery, key, po_number=' PO 1234 ', attachment_ids=[photo['id']])
    assert prepared['draft']['order_match']['matched'] is True
    assert 'DELIVERY_UNMATCHED' not in codes(prepared['warnings']) and 'RECEIVE_PHOTO_REQUIRED' not in codes(prepared['warnings'])
    txn = result['transaction_id']
    assert er_txn(db_cursor, txn) == er
    row = match_row(db_cursor, txn)
    assert row['match_how'] == 'po_number' and row['po_number'] == 'PO 1234' and row['po_number_norm'] == 'po1234'
    assert row['paperwork'] == 'bol_photo' and photo_items(db_cursor, txn) == []
    db_cursor.execute('SELECT status FROM expected_receipts WHERE id=%s', (er,))
    assert db_cursor.fetchone()['status'] == 'closed'           # 2 x 25 lb = 50 lb expected
    assert notices(db_cursor) == []


def test_another_suppliers_po_is_unmatched(client, db_cursor, on, delivery, actors):
    db_cursor.execute("INSERT INTO suppliers(name) VALUES ('Other supplier PO test') RETURNING id")
    other = db_cursor.fetchone()['id']
    order(db_cursor, delivery, 'PO-9', supplier_id=other)
    prepared, result = receive(client, delivery, actors['floor']['key'], po_number='PO-9')
    assert prepared['draft']['order_match']['matched'] is False and 'PO-9' in prepared['warnings'][0]['message'] \
        or 'DELIVERY_UNMATCHED' in codes(prepared['warnings'])
    assert er_txn(db_cursor, result['transaction_id']) is None
    assert match_row(db_cursor, result['transaction_id'])['match_how'] == 'po_number'


def test_two_open_orders_with_the_same_po_stay_unmatched_for_luz(client, db_cursor, on, delivery, actors):
    order(db_cursor, delivery, 'PO-5')
    order(db_cursor, delivery, 'PO 5')
    _, result = receive(client, delivery, actors['floor']['key'], po_number='po5')
    assert er_txn(db_cursor, result['transaction_id']) is None


def test_picked_order_and_none_of_these(client, db_cursor, on, delivery, actors):
    key = actors['floor']['key']
    er = order(db_cursor, delivery, 'PO-1', qty=500)
    _, result = receive(client, delivery, key, order_id=er)
    assert er_txn(db_cursor, result['transaction_id']) == er
    assert match_row(db_cursor, result['transaction_id'])['match_how'] == 'picked'
    _, result = receive(client, delivery | {'lot_code': delivery['lot_code'] + 'B'}, key, no_order_match=True)
    assert er_txn(db_cursor, result['transaction_id']) is None
    assert match_row(db_cursor, result['transaction_id'])['match_how'] == 'none_of_these'


@pytest.mark.parametrize('case', ['both', 'other_product', 'other_supplier', 'closed'])
def test_a_wrong_pick_is_refused_before_anything_is_recorded(client, db_cursor, on, delivery, actors, case):
    key = actors['floor']['key']
    if case == 'other_product':
        db_cursor.execute("INSERT INTO products(name,odoo_code,type,uom) VALUES ('Other item PO','OIPO','ingredient','lb') RETURNING id")
        er = order(db_cursor, delivery, product_id=db_cursor.fetchone()['id'])
    elif case == 'other_supplier':
        db_cursor.execute("INSERT INTO suppliers(name) VALUES ('Other supplier pick') RETURNING id")
        er = order(db_cursor, delivery, supplier_id=db_cursor.fetchone()['id'])
    else:
        er = order(db_cursor, delivery)
        if case == 'closed':
            db_cursor.execute("UPDATE expected_receipts SET status='closed' WHERE id=%s", (er,))
    extra = {'order_id': er} | ({'no_order_match': True} if case == 'both' else {})
    prepared = prepare(client, delivery | extra, key)
    expected = {'both': 'ORDER_CHOICE_AMBIGUOUS', 'other_product': 'ORDER_PRODUCT_MISMATCH'}.get(case, 'ORDER_NOT_OPEN_FOR_SUPPLIER')
    assert codes(prepared['blockers']) == [expected] and prepared['can_commit'] is False


def test_picked_order_closed_between_prepare_and_commit_records_nothing(client, db_cursor, on, delivery, actors):
    key = actors['floor']['key']
    er = order(db_cursor, delivery, 'PO-3')
    prepared = prepare(client, delivery | {'order_id': er}, key)
    db_cursor.execute("UPDATE expected_receipts SET status='closed' WHERE id=%s", (er,))
    assert commit(client, prepared, key).status_code == 409
    db_cursor.execute('SELECT count(*) AS n FROM receive_matches')
    assert db_cursor.fetchone()['n'] == 0


@pytest.mark.parametrize('case', ['closed', 'po_changed', 'second_order'])
def test_a_po_match_that_no_longer_holds_at_commit_saves_unmatched(client, db_cursor, on, delivery, actors, case):
    """Codex review of cacb10d (P2): commit re-checks the PO; it never links to a guess."""
    key = actors['floor']['key']
    er = order(db_cursor, delivery, 'PO-3')
    prepared = prepare(client, delivery | {'po_number': 'po 3'}, key)
    assert prepared['draft']['order_match']['expected_receipt_id'] == er
    if case == 'closed':
        db_cursor.execute("UPDATE expected_receipts SET status='closed' WHERE id=%s", (er,))
    elif case == 'po_changed':
        db_cursor.execute("UPDATE expected_receipts SET reference_number='PO-9' WHERE id=%s", (er,))
    else:
        order(db_cursor, delivery, 'PO 3')
    r = commit(client, prepared, key)
    assert r.status_code == 200, r.text
    txn = r.json()['transaction_id']
    assert er_txn(db_cursor, txn) is None
    row = match_row(db_cursor, txn)
    assert (row['expected_receipt_id'], row['match_how'], row['po_number']) == (None, 'po_number', 'po 3')
    assert any('unmatched-deliveries.html' in (n['link'] or '') for n in notices(db_cursor))


def test_none_of_these_wins_over_a_typed_po_that_matches(client, db_cursor, on, delivery, actors):
    """Codex review of cacb10d (P2): the dashboard sends the PO and "None of these" together."""
    er = order(db_cursor, delivery, 'PO-7')
    _, result = receive(client, delivery, actors['floor']['key'], po_number='PO-7', no_order_match=True)
    txn = result['transaction_id']
    assert er_txn(db_cursor, txn) is None
    row = match_row(db_cursor, txn)
    assert (row['expected_receipt_id'], row['match_how'], row['po_number']) == (None, 'none_of_these', 'PO-7')
    db_cursor.execute('SELECT status FROM expected_receipts WHERE id=%s', (er,))
    assert db_cursor.fetchone()['status'] == 'open'


# ---------------------------------------------------------------------------
# Paperwork
# ---------------------------------------------------------------------------
def test_no_paperwork_with_a_pallet_photo_tells_luz_and_opens_no_item(client, db_cursor, on, delivery, actors):
    key = actors['floor']['key']
    photo = upload(client, key, 'lot_tag')
    prepared, result = receive(client, delivery, key, no_paperwork_note='Driver had no BOL at all',
                               attachment_ids=[photo['id']])
    assert 'RECEIVE_PHOTO_REQUIRED' not in codes(prepared['warnings'])
    row = match_row(db_cursor, result['transaction_id'])
    assert row['paperwork'] == 'no_paperwork' and row['no_paperwork_note'] == 'Driver had no BOL at all'
    assert photo_items(db_cursor, result['transaction_id']) == []
    (luz,) = notices(db_cursor, 'no_paperwork')
    assert luz['recipient_name'] == 'Luz' and 'Driver had no BOL at all' in luz['body']


def test_no_paperwork_without_any_photo_also_opens_the_photo_item(client, db_cursor, on, delivery, actors):
    _, result = receive(client, delivery, actors['floor']['key'], no_paperwork_note='Nothing came with it')
    assert len(photo_items(db_cursor, result['transaction_id'])) == 1
    assert photo_items(db_cursor, result['transaction_id'])[0]['detail']['no_paperwork'] is True


def test_no_paperwork_needs_a_real_note(client, db_cursor, on, delivery, actors):
    prepared = prepare(client, delivery | {'no_paperwork_note': ' no '}, actors['floor']['key'])
    assert codes(prepared['blockers']) == ['NO_PAPERWORK_NOTE_REQUIRED']


def test_a_label_photo_alone_is_not_the_bol(client, db_cursor, on, delivery, actors):
    key = actors['floor']['key']
    photo = upload(client, key, 'lot_tag')
    _, result = receive(client, delivery, key, attachment_ids=[photo['id']])
    assert match_row(db_cursor, result['transaction_id'])['paperwork'] == 'photo_missing'
    assert len(photo_items(db_cursor, result['transaction_id'])) == 1


def test_arturo_closes_the_item_with_the_photo(client, db_cursor, on, delivery, actors):
    floor = actors['floor']['key']
    _, first = receive(client, delivery, floor, client_source='dashboard', photo_wont_upload=True)
    (item,) = photo_items(db_cursor, first['transaction_id'])
    error(client.post(f"/exceptions/{item['id']}/resolve", json={'resolution_kind': 'photo_attached', 'note': 'x'},
                      headers=headers(floor)), 422, 'PHOTO_REQUIRED')
    photo = upload(client, floor)
    r = client.post(f"/exceptions/{item['id']}/resolve",
                    json={'resolution_kind': 'photo_attached', 'note': 'photo now', 'attachment_ref': photo['attachment_ref']},
                    headers=headers(floor))
    assert r.status_code == 200, r.text
    db_cursor.execute('SELECT status,resolution_kind FROM exceptions WHERE id=%s', (item['id'],))
    assert dict(db_cursor.fetchone()) == {'status': 'resolved', 'resolution_kind': 'photo_attached'}
    db_cursor.execute('SELECT transaction_id FROM attachments WHERE id=%s', (photo['id'],))
    assert db_cursor.fetchone()['transaction_id'] == first['transaction_id']
    assert notices(db_cursor, 'unmatched_delivery')[-1]['link'] == 'receipt.html?number=' + first['receipt_number']


@pytest.mark.parametrize('kind', ['bol', 'lot_tag'])
def test_unmatched_dashboard_requires_photo_or_failed_upload(client, db_cursor, on, delivery, actors, kind):
    key = actors['floor']['key']
    data = delivery | {'client_source': 'dashboard'}
    if kind == 'lot_tag':
        data['no_paperwork_note'] = 'Driver brought no papers'
    ticket = prepare(client, data, key)
    refusal = commit(client, ticket, key)
    error(refusal, 422, 'RECEIVE_PHOTO_REQUIRED')
    db_cursor.execute('SELECT count(*) AS n FROM transactions WHERE ticket_id=%s', (ticket['ticket_id'],))
    assert db_cursor.fetchone()['n'] == 0
    assert not notices(db_cursor, 'unmatched_delivery')
    photo = upload(client, key, kind)
    result = commit(client, ticket, key, attachment_ids=[photo['id']])
    assert result.status_code == 200, result.text
    saved = result.json()
    notice, = notices(db_cursor, 'unmatched_delivery')
    assert notice['link'] == 'receipt.html?number=' + saved['receipt_number']
    assert 'photo' in notice['body'] and 'foto' in notice['body_es']


def named(name):
    return {'X-FL-Person': name}


@pytest.mark.parametrize('who', ['arturo_key', 'arturo_name', 'luz_key', 'luz_name', 'michael_key', 'michael_name'])
def test_michael_luz_or_arturo_waive_a_missing_photo_with_a_typed_reason(client, db_cursor, on, delivery, actors, who):
    """Owner decision 2026-12-15: Michael, Luz or Arturo (not Miriam) may waive it, each with a typed
    reason. The record shows who, when and why."""
    person, how = who.split('_')
    key = {'arturo': 'floor', 'luz': 'office', 'michael': 'owner'}[person]
    sent = headers(actors[key]['key']) if how == 'key' else named(person.title())
    _, result = receive(client, delivery, actors['floor']['key'])
    (item,) = photo_items(db_cursor, result['transaction_id'])
    listed = client.get(f"/exceptions/{item['id']}", headers=sent)
    assert listed.status_code == 200, listed.text
    assert 'waived' in listed.json()['allowed_actions']
    for note in (None, '', '   '):   # the request itself needs a note
        r = client.post(f"/exceptions/{item['id']}/resolve", json={'resolution_kind': 'waived', 'note': note}, headers=sent)
        assert r.status_code == 422, r.text
    for note in ('  ok  ', 'x', ' abcd '):   # too short once spaces are squeezed
        error(client.post(f"/exceptions/{item['id']}/resolve", json={'resolution_kind': 'waived', 'note': note},
                          headers=sent), 422, 'WAIVE_REASON_REQUIRED')
    r = client.post(f"/exceptions/{item['id']}/resolve",
                    json={'resolution_kind': 'waived', 'note': '  Driver   took the BOL back '}, headers=sent)
    assert r.status_code == 200, r.text
    db_cursor.execute('SELECT status,resolution_kind,resolution_note,resolved_by_actor_id,resolved_at FROM exceptions WHERE id=%s',
                      (item['id'],))
    row = db_cursor.fetchone()
    assert (row['status'], row['resolution_kind'], row['resolution_note']) == ('waived', 'waived', 'Driver took the BOL back')
    assert row['resolved_by_actor_id'] == on[person] and row['resolved_at'] is not None


def test_miriam_and_shared_keys_cannot_waive_a_missing_photo(client, db_cursor, on, delivery, actors):
    _, result = receive(client, delivery, actors['floor']['key'])
    (item,) = photo_items(db_cursor, result['transaction_id'])
    assert 'waived' not in client.get(f"/exceptions/{item['id']}", headers=named('Miriam')).json()['allowed_actions']
    r = client.post(f"/exceptions/{item['id']}/resolve",
                    json={'resolution_kind': 'waived', 'note': 'Miriam says no photo'}, headers=named('Miriam'))
    assert r.status_code == 403, r.text
    with pytest.raises(Exception) as refused:
        exceptions_enforcement.require_resolution(dict(item, status='open'), {'id': None, 'role': 'owner'}, 'waived', db_cursor)
    assert getattr(refused.value, 'status_code', None) == 403
    db_cursor.execute('SELECT status FROM exceptions WHERE id=%s', (item['id'],))
    assert db_cursor.fetchone()['status'] == 'open'


def test_shipping_photo_items_stay_owner_only_to_waive(db_cursor, on, actors):
    """The new rule is for the receiving item alone."""
    for kind in ('BOL_PHOTO_MISSING', 'SHIPMENT_PROOF_MISSING'):
        row = {'kind': kind, 'status': 'open', 'owner_actor_id': None}
        for person in ('arturo', 'luz'):
            assert exceptions_enforcement.named_waiver(db_cursor, row, {'id': on[person]}, 'waived') is False
        assert exceptions_enforcement.waiver_reason(row, 'waived', None) is None


def test_a_label_photo_closes_only_a_no_paperwork_item(client, db_cursor, on, delivery, actors):
    """Codex review of 4a98829 (P2): an ordinary delivery's item needs the BOL, as at the dock."""
    floor = actors['floor']['key']
    _, ordinary = receive(client, delivery, floor)
    (item,) = photo_items(db_cursor, ordinary['transaction_id'])
    label = upload(client, floor, 'lot_tag')
    error(client.post(f"/exceptions/{item['id']}/resolve",
                      json={'resolution_kind': 'photo_attached', 'note': 'label photo', 'attachment_ref': label['attachment_ref']},
                      headers=headers(floor)), 422, 'ATTACHMENT_KIND_INVALID')
    bol = upload(client, floor, 'bol')
    r = client.post(f"/exceptions/{item['id']}/resolve",
                    json={'resolution_kind': 'photo_attached', 'note': 'BOL photo', 'attachment_ref': bol['attachment_ref']},
                    headers=headers(floor))
    assert r.status_code == 200, r.text
    _, nothing = receive(client, delivery | {'lot_code': delivery['lot_code'] + 'N'}, floor,
                         no_paperwork_note='Nothing came with it')
    (np_item,) = photo_items(db_cursor, nothing['transaction_id'])
    pallet = upload(client, floor, 'lot_tag')
    r = client.post(f"/exceptions/{np_item['id']}/resolve",
                    json={'resolution_kind': 'photo_attached', 'note': 'pallet label', 'attachment_ref': pallet['attachment_ref']},
                    headers=headers(floor))
    assert r.status_code == 200, r.text


def test_the_older_receive_route_saves_unmatched_with_the_photo_item(client, db_cursor, on, delivery, actors):
    order(db_cursor, delivery, 'PO-OLD')
    result = direct_receive(client, db_cursor, delivery)
    txn = result['transaction_id']
    assert er_txn(db_cursor, txn) is None and result.get('expected_receipt') is None
    row = match_row(db_cursor, txn)
    assert row['match_how'] == 'older_route' and row['supplier_id'] == delivery['supplier_id']
    assert len(photo_items(db_cursor, txn)) == 1


# ---------------------------------------------------------------------------
# Late links
# ---------------------------------------------------------------------------
def test_luz_links_late_received_counts_and_michael_undoes_a_wrong_link(client, db_cursor, on, delivery, actors):
    floor, office, owner = actors['floor']['key'], actors['office']['key'], actors['owner']['key']
    er = order(db_cursor, delivery, 'PO-L', qty=50)
    _, result = receive(client, delivery, floor)
    txn = result['transaction_id']
    listed = client.get('/receive/unmatched', headers=headers(office)).json()
    assert listed['can_link'] is True
    (item,) = [d for d in listed['deliveries'] if d['transaction_id'] == txn]
    assert [o['id'] for o in item['orders']] == [er] and item['quantity_lb'] == 50
    assert client.get('/receive/unmatched', headers=headers(floor)).json()['can_link'] is False
    r = client.post(f'/receive/{txn}/link', json={'expected_receipt_id': er}, headers=headers(floor))
    error(r, 403, 'LUZ_OR_MICHAEL_ONLY')
    r = client.post(f'/receive/{txn}/link', json={'expected_receipt_id': er, 'note': 'BOL said PO-L'}, headers=headers(office))
    assert r.status_code == 200, r.text
    link = r.json()
    assert link['order']['received_qty'] == 50 and link['order']['auto_closed'] is True
    detail = client.get(f'/expected-receipts/{er}', headers=headers(office)).json()
    assert detail['received_qty'] == 50 and [x['transaction_id'] for x in detail['linked_receipts']] == [txn]
    assert all(d['transaction_id'] != txn for d in client.get('/receive/unmatched', headers=headers(office)).json()['deliveries'])
    error(client.post(f'/receive/{txn}/link', json={'expected_receipt_id': er}, headers=headers(office)),
          409, 'DELIVERY_ALREADY_LINKED')
    error(client.post(f"/receive/links/{link['link_id']}/undo", json={'note': 'no'}, headers=headers(owner)),
          422, 'UNDO_NOTE_REQUIRED')
    r = client.post(f"/receive/links/{link['link_id']}/undo", json={'note': 'Wrong PO, it was PO-M'}, headers=headers(owner))
    assert r.status_code == 200, r.text
    assert r.json()['order_reopened'] is True and r.json()['received_qty'] == 0
    db_cursor.execute('SELECT status FROM expected_receipts WHERE id=%s', (er,))
    assert db_cursor.fetchone()['status'] == 'open'
    assert any(d['transaction_id'] == txn for d in client.get('/receive/unmatched', headers=headers(office)).json()['deliveries'])
    error(client.post(f"/receive/links/{link['link_id']}/undo", json={'note': 'again please'}, headers=headers(owner)),
          409, 'LINK_ALREADY_UNDONE')
    db_cursor.execute('SELECT count(*) AS n FROM actor_write_audit WHERE target_table=%s', ('receive_order_links',))
    assert db_cursor.fetchone()['n'] == 2
    # The link can be made again, to the right order.
    r = client.post(f'/receive/{txn}/link', json={'expected_receipt_id': er}, headers=headers(owner))
    assert r.status_code == 200, r.text


def test_down_locks_every_table_before_it_checks_for_records():
    """Codex review of cacb10d (P1): a delivery saved during the rollback must never be dropped."""
    body = DOWN.read_text()
    first_check = body.index('SELECT EXISTS')
    for table in ('receive_matches', 'receive_order_links', 'expected_receipts', 'exceptions'):
        assert body.index(f'LOCK TABLE {table} IN ACCESS EXCLUSIVE MODE') < first_check
    assert body.index('DROP TABLE IF EXISTS receive_matches') > first_check
    assert body.count('END $$;') == 1             # checks and teardown share one block and its locks


def test_undoing_one_of_two_links_reopens_the_order_closed_by_the_other(client, db_cursor, on, delivery, actors):
    """Codex review of cacb10d (P2): 2 x 50 lb close a 100 lb order; undoing the FIRST link
    must reopen it although the second link closed it."""
    floor, office = actors['floor']['key'], actors['office']['key']
    er = order(db_cursor, delivery, 'PO-2X', qty=100)
    _, first = receive(client, delivery, floor)
    _, second = receive(client, delivery | {'lot_code': delivery['lot_code'] + 'B'}, floor)
    one = client.post(f"/receive/{first['transaction_id']}/link", json={'expected_receipt_id': er}, headers=headers(office)).json()
    two = client.post(f"/receive/{second['transaction_id']}/link", json={'expected_receipt_id': er}, headers=headers(office)).json()
    assert one['order']['auto_closed'] is False and two['order']['auto_closed'] is True
    r = client.post(f"/receive/links/{one['link_id']}/undo", json={'note': 'Wrong order, other PO'}, headers=headers(office))
    assert r.status_code == 200, r.text
    assert r.json()['order_reopened'] is True and r.json()['received_qty'] == 50
    db_cursor.execute('SELECT status, auto_closed_at FROM expected_receipts WHERE id=%s', (er,))
    row = db_cursor.fetchone()
    assert row['status'] == 'open' and row['auto_closed_at'] is None
    assert [o['id'] for o in client.get(f"/receive/open-orders?supplier_id={delivery['supplier_id']}",
                                        headers=headers(floor)).json()['orders']] == [er]


def test_an_order_luz_closed_by_hand_stays_closed_after_an_undo(client, db_cursor, on, delivery, actors):
    floor, office = actors['floor']['key'], actors['office']['key']
    er = order(db_cursor, delivery, 'PO-H', qty=500)
    _, result = receive(client, delivery, floor)
    link = client.post(f"/receive/{result['transaction_id']}/link", json={'expected_receipt_id': er}, headers=headers(office)).json()
    db_cursor.execute("UPDATE expected_receipts SET status='closed' WHERE id=%s", (er,))   # closed by hand
    r = client.post(f"/receive/links/{link['link_id']}/undo", json={'note': 'Wrong order, other PO'}, headers=headers(office))
    assert r.json()['order_reopened'] is False
    db_cursor.execute('SELECT status FROM expected_receipts WHERE id=%s', (er,))
    assert db_cursor.fetchone()['status'] == 'closed'


@pytest.mark.parametrize('case', ['other_supplier', 'other_product', 'matched_at_dock', 'cancelled_order'])
def test_a_wrong_late_link_is_refused(client, db_cursor, on, delivery, actors, case):
    office = actors['office']['key']
    if case == 'matched_at_dock':
        er = order(db_cursor, delivery, 'PO-D', qty=500)
        _, result = receive(client, delivery, actors['floor']['key'], po_number='PO-D')
        error(client.post(f"/receive/{result['transaction_id']}/link", json={'expected_receipt_id': er},
                          headers=headers(office)), 409, 'DELIVERY_ALREADY_MATCHED')
        return
    _, result = receive(client, delivery, actors['floor']['key'])
    if case == 'other_supplier':
        db_cursor.execute("INSERT INTO suppliers(name) VALUES ('Other supplier link') RETURNING id")
        er, code, status = order(db_cursor, delivery, supplier_id=db_cursor.fetchone()['id']), 'ORDER_OTHER_SUPPLIER', 422
    elif case == 'other_product':
        db_cursor.execute("INSERT INTO products(name,odoo_code,type,uom) VALUES ('Other item link','OIL','ingredient','lb') RETURNING id")
        er, code, status = order(db_cursor, delivery, product_id=db_cursor.fetchone()['id']), 'ORDER_PRODUCT_MISMATCH', 422
    else:
        er = order(db_cursor, delivery)
        db_cursor.execute("UPDATE expected_receipts SET status='cancelled' WHERE id=%s", (er,))
        code, status = 'EXPECTED_RECEIPT_NOT_OPEN', 409
    error(client.post(f"/receive/{result['transaction_id']}/link", json={'expected_receipt_id': er},
                      headers=headers(office)), status, code)


def test_luz_links_to_a_closed_order_which_stays_closed_also_after_undo(client, db_cursor, on, delivery, actors):
    """Owner decision 2026-12-15: a delivery may be linked to an order that is already closed."""
    floor, office = actors['floor']['key'], actors['office']['key']
    er = order(db_cursor, delivery, 'PO-CL', qty=500)
    db_cursor.execute("UPDATE expected_receipts SET status='closed' WHERE id=%s", (er,))
    _, result = receive(client, delivery, floor)
    txn = result['transaction_id']
    (item,) = [d for d in client.get('/receive/unmatched', headers=headers(office)).json()['deliveries']
               if d['transaction_id'] == txn]
    assert [(o['id'], o['status']) for o in item['orders']] == [(er, 'closed')]
    assert client.get('/receive/open-orders', params={'supplier_id': delivery['supplier_id']},
                      headers=headers(floor)).json()['orders'] == []          # the dock never sees it
    r = client.post(f'/receive/{txn}/link', json={'expected_receipt_id': er}, headers=headers(office))
    assert r.status_code == 200, r.text
    link = r.json()
    assert link['order_was_closed'] is True and link['order']['status'] == 'closed'
    assert link['order']['received_qty'] == 50 and link['order']['auto_closed'] is False
    r = client.post(f"/receive/links/{link['link_id']}/undo", json={'note': 'Wrong order after all'}, headers=headers(office))
    assert r.status_code == 200, r.text
    assert r.json()['order_reopened'] is False
    db_cursor.execute('SELECT status FROM expected_receipts WHERE id=%s', (er,))
    assert db_cursor.fetchone()['status'] == 'closed'
    (shown,) = [l for l in client.get('/receive/unmatched', headers=headers(office)).json()['links'] if l['link_id'] == link['link_id']]
    assert shown['order_was_closed'] is True and shown['reopened_order'] is False


def test_every_closed_order_of_the_supplier_and_item_is_offered(client, db_cursor, on, delivery, actors):
    """Codex review of 90c34e4 (P2): no cap hides an old closed order the server would accept."""
    floor, office = actors['floor']['key'], actors['office']['key']
    ids = [order(db_cursor, delivery, f'PO-OLD{i}', qty=500) for i in range(25)]
    db_cursor.execute("UPDATE expected_receipts SET status='closed' WHERE id = ANY(%s)", (ids,))
    _, result = receive(client, delivery, floor)
    (item,) = [d for d in client.get('/receive/unmatched', headers=headers(office)).json()['deliveries']
               if d['transaction_id'] == result['transaction_id']]
    assert set(ids) <= {o['id'] for o in item['orders']}


def test_an_order_fl_closed_and_then_linked_late_stays_closed_on_undo(client, db_cursor, on, delivery, actors):
    """An order FL closed itself, then a late link to it (already closed): undoing that link leaves it
    closed, although it was auto-closed."""
    floor, office = actors['floor']['key'], actors['office']['key']
    er = order(db_cursor, delivery, 'PO-AC', qty=50)
    receive(client, delivery, floor, po_number='PO-AC')                       # closes the order at the dock
    db_cursor.execute('SELECT status, auto_closed_at FROM expected_receipts WHERE id=%s', (er,))
    row = db_cursor.fetchone()
    assert row['status'] == 'closed' and row['auto_closed_at'] is not None
    _, late = receive(client, delivery | {'lot_code': delivery['lot_code'] + 'L'}, floor)
    link = client.post(f"/receive/{late['transaction_id']}/link", json={'expected_receipt_id': er}, headers=headers(office)).json()
    assert link['order_was_closed'] is True
    r = client.post(f"/receive/links/{link['link_id']}/undo", json={'note': 'Belongs to next order'}, headers=headers(office))
    assert r.json()['order_reopened'] is False
    db_cursor.execute('SELECT status FROM expected_receipts WHERE id=%s', (er,))
    assert db_cursor.fetchone()['status'] == 'closed'


def test_links_before_111_are_refused(client, db_cursor, people, actors):
    error(client.post('/receive/1/link', json={'expected_receipt_id': 1}, headers=headers(actors['office']['key'])),
          409, 'RECEIVE_MATCHING_UNAVAILABLE')


def test_open_orders_for_the_receive_form(client, db_cursor, on, delivery, actors):
    a = order(db_cursor, delivery, 'PO-A', qty=100)
    db_cursor.execute("INSERT INTO products(name,odoo_code,type,uom) VALUES ('Other item list','OILS','ingredient','lb') RETURNING id")
    b = order(db_cursor, delivery, 'PO-B', product_id=db_cursor.fetchone()['id'])
    r = client.get('/receive/open-orders', params={'supplier_id': delivery['supplier_id']},
                   headers=headers(actors['floor']['key'])).json()
    assert r['available'] is True and {o['id'] for o in r['orders']} == {a, b}
    r = client.get('/receive/open-orders', params={'supplier_id': delivery['supplier_id'], 'product_id': delivery['product_id']},
                   headers=headers(actors['floor']['key'])).json()
    assert [o['id'] for o in r['orders']] == [a] and r['orders'][0]['remaining'] == 100


def test_product_alone_lists_each_open_order_and_current_supplier(client, db_cursor, on, delivery, actors):
    path = '/receive/open-orders'
    floor = headers(actors['floor']['key'])
    assert client.get(path, headers=floor).status_code == 422
    params = {'product_id': delivery['product_id']}
    assert client.get(path, params=params, headers=floor).json()['orders'] == []
    first = order(db_cursor, delivery, 'A', qty=100, oats_kind='regular')
    db_cursor.execute("INSERT INTO suppliers(name) VALUES ('Second Mill') RETURNING id")
    other = db_cursor.fetchone()['id']
    second = order(db_cursor, delivery, 'B', qty=75, supplier_id=other, oats_kind='yoshon')
    db_cursor.execute("UPDATE expected_receipts SET expected_date='2027-01-03' WHERE id=%s", (second,))
    for status in ('closed', 'cancelled'):
        extra = order(db_cursor, delivery, status)
        db_cursor.execute('UPDATE expected_receipts SET status=%s WHERE id=%s', (status, extra))
    db_cursor.execute("INSERT INTO products(name,odoo_code,type,uom) VALUES ('Other product','OTHER-P','ingredient','lb') RETURNING id")
    order(db_cursor, delivery, 'OTHER', product_id=db_cursor.fetchone()['id'])
    orders = client.get(path, params=params, headers=floor).json()['orders']
    assert [(o['id'], o['supplier_id'], o['oats_kind']) for o in orders] == [
        (second, other, 'yoshon'), (first, delivery['supplier_id'], 'regular')]
    assert orders[0]['supplier_name'] == 'Second Mill'
    assert orders[0]['reference_number'] == 'B' and orders[0]['remaining'] == 75
    assert orders[0]['expected_date'] == '2027-01-03'
    assert client.get(path, params=dict(params, supplier_id=other), headers=floor).json()['orders'] == orders[:1]


# ---------------------------------------------------------------------------
# Oats mark on orders
# ---------------------------------------------------------------------------
@pytest.fixture
def oats(db_cursor, on):
    for name in ('101_kosher_oats_guard.sql', '103_yoshon_receiving.sql'):
        db_cursor.execute((ROOT / 'migrations' / name).read_text())
    data = seed(db_cursor)
    db_cursor.execute('UPDATE products SET kosher_controlled=true WHERE id=%s', (data['product_id'],))
    return data


def test_an_order_marked_yoshon_received_regular_tells_luz_and_michael(client, db_cursor, oats, actors):
    er = order(db_cursor, oats, 'PO-OATS', qty=500, oats_kind='yoshon')
    prepared, result = receive(client, oats, actors['floor']['key'], po_number='PO-OATS', oats_kind='regular')
    assert 'ORDER_OATS_DIFFERENT' in codes(prepared['warnings'])
    assert er_txn(db_cursor, result['transaction_id']) == er
    assert {n['recipient_name'] for n in notices(db_cursor, 'order_oats_mismatch')} == {'Luz', 'Michael'}
    assert match_row(db_cursor, result['transaction_id'])['oats_kind'] == 'regular'


def test_a_matching_oats_mark_says_nothing(client, db_cursor, oats, actors):
    order(db_cursor, oats, 'PO-OK', qty=500, oats_kind='yoshon')
    prepared, _ = receive(client, oats, actors['floor']['key'], po_number='PO-OK', oats_kind='yoshon')
    assert 'ORDER_OATS_DIFFERENT' not in codes(prepared['warnings'])
    assert notices(db_cursor, 'order_oats_mismatch') == []


def test_late_link_to_a_differently_marked_order_also_tells_them(client, db_cursor, oats, actors):
    er = order(db_cursor, oats, 'PO-LATE', qty=500, oats_kind='regular')
    _, result = receive(client, oats, actors['floor']['key'], oats_kind='yoshon')
    r = client.post(f"/receive/{result['transaction_id']}/link", json={'expected_receipt_id': er},
                    headers=headers(actors['office']['key']))
    assert r.status_code == 200, r.text
    assert {n['recipient_name'] for n in notices(db_cursor, 'order_oats_mismatch')} == {'Luz', 'Michael'}


def office_ticket(client, path, body, key):
    r = client.post(path, json=body, headers=headers(key))
    assert r.status_code == 200, r.text
    return r.json()


def test_luz_marks_an_order_regular_or_yoshon_and_can_clear_it(client, db_cursor, on, delivery, actors):
    key = actors['office']['key']
    body = {'product_id': delivery['product_id'], 'supplier_id': delivery['supplier_id'], 'expected_qty': 100,
            'reference_number': 'PO-MARK', 'oats_kind': 'yoshon'}
    prepared = office_ticket(client, '/expected-receipts/prepare', body, key)
    r = commit(client, prepared, key)
    assert r.status_code == 200, r.text
    er = r.json()['expected_receipt_id']
    db_cursor.execute('SELECT oats_kind FROM expected_receipts WHERE id=%s', (er,))
    assert db_cursor.fetchone()['oats_kind'] == 'yoshon'
    assert client.get(f'/expected-receipts/{er}', headers=headers(key)).json()['oats_kind'] == 'yoshon'
    prepared = office_ticket(client, f'/expected-receipts/{er}/update/prepare', {'oats_kind': None}, key)
    assert commit(client, prepared, key).status_code == 200
    db_cursor.execute('SELECT oats_kind FROM expected_receipts WHERE id=%s', (er,))
    assert db_cursor.fetchone()['oats_kind'] is None


def test_an_order_without_a_mark_keeps_its_old_payload(client, db_cursor, delivery, actors):
    body = {'product_id': delivery['product_id'], 'supplier_id': delivery['supplier_id'], 'expected_qty': 100}
    prepared = office_ticket(client, '/expected-receipts/prepare', body, actors['office']['key'])
    db_cursor.execute('SELECT payload FROM write_tickets WHERE id=%s', (prepared['ticket_id'],))
    assert 'oats_kind' not in db_cursor.fetchone()['payload']


def test_marking_an_order_before_111_is_refused(client, db_cursor, delivery, actors):
    body = {'product_id': delivery['product_id'], 'supplier_id': delivery['supplier_id'], 'expected_qty': 100,
            'oats_kind': 'regular'}
    r = client.post('/expected-receipts/prepare', json=body, headers=headers(actors['office']['key']))
    assert r.status_code in (200, 422), r.text
    if r.status_code == 200:
        assert r.json()['can_commit'] is False
        assert 'ORDER_OATS_MARK_UNAVAILABLE' in codes(r.json()['blockers'])


@pytest.mark.parametrize('choice', [None, 'regular', 'yoshon'])
def test_off_season_order_and_receipt_are_yoshon(client, db_cursor, oats, actors, choice):
    from tests.test_yashan_season import MIGRATION as seasons, _off_season
    db_cursor.execute(seasons.read_text())
    _off_season(client, actors)
    opt = {'oats_kind': choice} if choice else {}
    key = actors['office']['key']
    body = {'product_id': oats['product_id'], 'supplier_id': oats['supplier_id'],
            'expected_qty': 500, 'reference_number': 'AUTO'} | opt
    ticket = office_ticket(client, '/expected-receipts/prepare', body, key)
    result = commit(client, ticket, key)
    assert result.status_code == 200, result.text
    er = result.json()['expected_receipt_id']
    assert client.get(f'/expected-receipts/{er}', headers=headers(key)).json()['oats_kind'] == 'yoshon'
    _, receipt = receive(client, oats, actors['floor']['key'], po_number='AUTO', **opt)
    assert match_row(db_cursor, receipt['transaction_id'])['oats_kind'] == 'yoshon'
    db_cursor.execute('SELECT kosher_tier FROM lots WHERE id=%s', (receipt['lot_id'],))
    assert db_cursor.fetchone()['kosher_tier'] == 'extra_kosher'
    assert not notices(db_cursor, 'order_oats_mismatch')


def test_changed_season_requires_fresh_receipt(client, db_cursor, oats, actors):
    from tests.test_yashan_season import MIGRATION as seasons, _off_season, _dates
    db_cursor.execute(seasons.read_text())
    _off_season(client, actors)
    key = actors['floor']['key']
    ticket = prepare(client, oats | {'oats_kind': 'regular'}, key)
    assert ticket['draft']['automatic_yoshon']
    _dates(client, actors, [{'starts_on': '2025-09-25'}])
    response = commit(client, ticket, key, acknowledged_warnings=[w['code'] for w in ticket['warnings'] if w['requires_ack']])
    assert response.status_code == 409 and 'OATS_SEASON_CHANGED' in response.text


def test_order_cannot_change_reviewed_mark(client, db_cursor, oats, actors):
    from tests.test_yashan_season import MIGRATION as seasons, _off_season, _dates
    db_cursor.execute(seasons.read_text())
    _off_season(client, actors)
    key = actors['office']['key']
    body = {'product_id': oats['product_id'], 'supplier_id': oats['supplier_id'],
            'expected_qty': 500, 'reference_number': 'AUTO-STALE', 'oats_kind': 'regular'}
    ticket = office_ticket(client, '/expected-receipts/prepare', body, key)
    assert ticket['draft']['expected_receipt']['oats_kind'] == 'yoshon'
    _dates(client, actors, [{'starts_on': '2025-09-25'}])
    response = commit(client, ticket, key)
    assert response.status_code == 409 and 'OATS_SEASON_CHANGED' in response.text
    db_cursor.execute("SELECT id FROM expected_receipts WHERE reference_number='AUTO-STALE'")
    assert not db_cursor.fetchall()
