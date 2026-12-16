"""What Luz may and may not do (Michael, 2026-12-09, confirmed 2026-12-15).

She may: close her own "No signed copy" items, with the signed paper's photo added later or
with a set reason plus a typed note; and correct an ordered quantity after shipping, with a
paperwork photo, a reason and an email to Michael.
She may not: close inventory shortages, identify unidentified lots, post count corrections or
found stock, or move a received date more than 14 days back.
Shortages, lots, counts and found stock stay with Arturo or Michael.
"""
import inspect
import re
from datetime import timedelta
from pathlib import Path

import pytest

import exceptions_enforcement as a3b
import lot_confirmation
import main
import permissions
import person_notices
from tests.test_actor_attribution import client, actors  # noqa: F401
from tests.test_exceptions_enforcement import seed_photo  # noqa: F401
from tests.test_order_tickets import line_rows, order_row
from tests.test_ship_proof import proof_on  # noqa: F401
from tests.test_ship_tickets import storage, shipping, prepared, new_order, ship_body  # noqa: F401
from tests.test_trusted_browsers import migrated, people  # noqa: F401
from tests.test_write_tickets import headers, commit, error, payload, prepare as receive_prepare, seed  # noqa: F401

pytestmark = pytest.mark.db
ROOT = Path(__file__).resolve().parents[1]
NOTICES = (ROOT / 'migrations/109_person_notices.sql').read_text()
PNG = b'\x89PNG\r\n\x1a\npaperwork'


def by_name(name):
    return {'X-FL-Person': name}


LUZ, MIRIAM, ARTURO, MICHAEL = (by_name(n) for n in ('Luz', 'Miriam', 'Arturo', 'Michael'))


def post(client, path, body, who):
    return client.post(path, json=body, headers=who)


def photo(client, who, kind='correction_photo', content=PNG, content_type='image/png'):
    r = client.post('/attachments', headers=who, data={'kind': kind}, files={'file': ('p.png', content, content_type)})
    assert r.status_code == 200, r.text
    return r.json()['attachment_id']


def record(client, draft, who):
    return client.post('/tickets/' + draft['ticket'] + '/commit', headers=who,
                       json={'payload_hash': draft['payload_hash'], 'acknowledged_warnings': []})


def exception(cur, exception_id):
    cur.execute('SELECT * FROM exceptions WHERE id=%s', (exception_id,))
    return cur.fetchone()


# ── 1 and 2. "No signed copy" ────────────────────────────────────────────

@pytest.fixture
def no_copy(client, db_cursor, shipping, actors, proof_on, people):
    key = actors['owner']['key']
    r = commit(client, prepared(client, shipping, key, no_signed_copy_note='Driver left before signing'), key)
    assert r.status_code == 200, r.text
    return r.json()


def test_luz_adds_the_photo_later_and_her_item_closes(client, db_cursor, no_copy, people):
    eid = no_copy['no_signed_copy']['exception_id']
    assert client.get(f'/exceptions/{eid}', headers=LUZ).json()['allowed_actions'] == ['photo_attached', 'acknowledged']
    error(post(client, f'/exceptions/{eid}/resolve', {'resolution_kind': 'photo_attached', 'note': 'Driver sent it'}, LUZ),
          422, 'PHOTO_REQUIRED')
    for kind, content, mime, code in (('truck_photo', PNG, 'image/png', 'ATTACHMENT_KIND_INVALID'),
                                      ('bol', b'%PDF-1.4 signed', 'application/pdf', 'ATTACHMENT_KIND_INVALID')):
        bad = photo(client, LUZ, kind, content, mime)
        error(post(client, f'/exceptions/{eid}/resolve', {'resolution_kind': 'photo_attached', 'note': 'Driver sent it',
                                                          'attachment_id': bad}, LUZ), 422, code)
    assert exception(db_cursor, eid)['status'] == 'open'
    r = post(client, f'/exceptions/{eid}/resolve', {'resolution_kind': 'photo_attached', 'note': 'Driver sent it',
                                                    'attachment_id': photo(client, LUZ, 'bol')}, LUZ)
    assert r.status_code == 200, r.text
    row = exception(db_cursor, eid)
    assert (row['status'], row['resolution_kind'], row['resolved_by_actor_id']) == ('resolved', 'photo_attached', people['luz'])
    assert row['resolution_receipt_number'].startswith('XR-') and row['detail']['photo']['shipment_id'] == no_copy['shipment_id']
    assert row['detail']['note'] == 'Driver left before signing'        # what the worker wrote at shipping stays
    db_cursor.execute('SELECT proof_status,no_signed_copy_note FROM shipments WHERE id=%s', (no_copy['shipment_id'],))
    assert dict(db_cursor.fetchone()) == {'proof_status': 'no_signed_copy', 'no_signed_copy_note': 'Driver left before signing'}


def test_photo_through_the_ticket_path_closes_it_once(client, db_cursor, no_copy, people):
    eid = no_copy['no_signed_copy']['exception_id']
    draft = post(client, f'/exceptions/{eid}/resolve/prepare', {
        'resolution_kind': 'photo_attached', 'note': 'Found in the truck',
        'attachment_id': photo(client, LUZ, 'signed_packing_slip')}, LUZ)
    assert draft.status_code == 200, draft.text
    assert exception(db_cursor, eid)['status'] == 'open'
    done = record(client, draft.json(), LUZ)
    assert done.status_code == 200, done.text
    assert exception(db_cursor, eid)['resolution_kind'] == 'photo_attached'
    assert record(client, draft.json(), LUZ).json()['receipt_number'] == done.json()['receipt_number']


def test_luz_closes_with_a_set_reason_and_a_note(client, db_cursor, no_copy, people):
    eid = no_copy['no_signed_copy']['exception_id']
    close = {'resolution_kind': 'acknowledged'}
    for body, code in (({'note': 'Called the customer'}, 'NO_SIGNED_COPY_REASON_REQUIRED'),
                       ({'note': 'Called the customer', 'reason_code': 'because'}, 'NO_SIGNED_COPY_REASON_REQUIRED'),
                       ({'note': ' ok ', 'reason_code': 'paper_lost'}, 'NO_SIGNED_COPY_NOTE_REQUIRED')):
        for route in ('resolve', 'resolve/prepare'):
            r = post(client, f'/exceptions/{eid}/{route}', {**close, **body}, LUZ)
            error(r, 422, code)
            assert r.json()['detail']['message_es']
    assert exception(db_cursor, eid)['status'] == 'open'
    draft = post(client, f'/exceptions/{eid}/resolve/prepare',
                 {**close, 'note': 'Ana at the customer confirmed', 'reason_code': 'customer_confirmed'}, LUZ)
    assert draft.status_code == 200, draft.text
    assert draft.json()['draft']['reason'] == 'The customer confirmed the delivery'
    assert record(client, draft.json(), LUZ).status_code == 200
    row = exception(db_cursor, eid)
    assert (row['status'], row['resolution_kind'], row['resolution_note']) == (
        'resolved', 'acknowledged', 'Ana at the customer confirmed')
    assert row['detail']['resolution']['reason_code'] == 'customer_confirmed' and row['detail']['resolution']['reason_es']


def test_the_reason_is_required_from_michael_too_and_the_item_stays_closed_to_others(client, db_cursor, no_copy, actors):
    eid = no_copy['no_signed_copy']['exception_id']
    for who in (ARTURO, MIRIAM):
        assert client.get(f'/exceptions/{eid}', headers=who).json()['allowed_actions'] == []
        for body in ({'resolution_kind': 'acknowledged', 'note': 'Closing it', 'reason_code': 'other'},
                     {'resolution_kind': 'photo_attached', 'note': 'Closing it', 'attachment_id': photo(client, who, 'bol')}):
            error(post(client, f'/exceptions/{eid}/resolve', body, who), 403, 'ROLE_NOT_ALLOWED')
    owner = headers(actors['owner']['key'])
    error(post(client, f'/exceptions/{eid}/resolve', {'resolution_kind': 'acknowledged', 'note': 'Closing it'}, owner),
          422, 'NO_SIGNED_COPY_REASON_REQUIRED')
    r = post(client, f'/exceptions/{eid}/resolve', {'resolution_kind': 'acknowledged', 'note': 'Closing it',
                                                    'reason_code': 'nobody_signed'}, owner)
    assert r.status_code == 200, r.text


def test_the_page_offers_the_same_reasons_as_the_server():
    source = (ROOT / 'dashboard/ledger-ui.js').read_text()
    listed = source.split('noSignedCopyReasons=[', 1)[1].split(']];', 1)[0]
    page = [tuple(m) for m in re.findall(r"\['([a-z_]+)','([^']+)','([^']+)'", listed)]
    assert page == [(code, en, es) for code, (en, es) in a3b.NO_SIGNED_COPY_REASONS.items()]


# ── 3. Ordered quantity after shipping ───────────────────────────────────

@pytest.fixture
def mailed(db_cursor, people, monkeypatch):
    db_cursor.execute(NOTICES)
    monkeypatch.setattr(person_notices, 'kick', lambda api: None)     # no sender thread in tests
    return people


def shipped_order(client, db_cursor, shipping, actors):
    """2 cases (50 lb) of a 25 lb product, fully shipped."""
    key = actors['owner']['key']
    oid = new_order(client, shipping, key)
    line = next(l for l in line_rows(db_cursor, oid) if float(l['quantity_lb']) > 0)
    return oid, line


def ship(client, shipping, actors, oid, line, lb):
    key = actors['owner']['key']
    r = client.post(f'/sales/orders/{oid}/ship/prepare', headers=headers(key),
                    json=ship_body(shipping, lines=[{'line_id': line['id'], 'quantity_lb': lb}]))
    assert r.status_code == 200, r.text
    ack = [w['code'] for w in r.json()['warnings'] if w.get('requires_ack')]
    done = commit(client, r.json(), key, acknowledged_warnings=ack)
    assert done.status_code == 200, done.text
    return done.json()


@pytest.fixture
def shipped(client, db_cursor, shipping, actors, mailed):
    oid, line = shipped_order(client, db_cursor, shipping, actors)
    ship(client, shipping, actors, oid, line, float(line['quantity_lb']))
    row = next(l for l in line_rows(db_cursor, oid) if l['id'] == line['id'])
    assert row['line_status'] == 'fulfilled'
    return {'order_id': oid, 'line': row, 'lb': float(row['quantity_lb'])}


def correction(client, shipped, who, lb, **changes):
    body = {'quantity_lb': lb, 'reason': 'The customer PO says another quantity', 'client_source': 'dashboard', **changes}
    if 'attachment_id' not in changes:
        body['attachment_id'] = photo(client, who)
    return post(client, f"/sales/orders/{shipped['order_id']}/lines/{shipped['line']['id']}/correct-shipped/prepare",
                {k: v for k, v in body.items() if v is not None}, who)


def stock_facts(cur):
    cur.execute('SELECT count(*) AS n, COALESCE(sum(quantity_lb),0) AS lb FROM transaction_lines')
    lines = dict(cur.fetchone())
    cur.execute('SELECT count(*) AS n, COALESCE(sum(quantity_lb),0) AS lb FROM sales_order_shipments')
    return lines, dict(cur.fetchone())


def line_now(cur, shipped):
    return next(l for l in line_rows(cur, shipped['order_id']) if l['id'] == shipped['line']['id'])


@pytest.mark.parametrize('name', ['Luz', 'Michael'])
@pytest.mark.parametrize('cases', [1, -1])
def test_correct_a_shipped_quantity_with_photo_reason_and_email(client, db_cursor, shipped, mailed, name, cases):
    who, old, new = by_name(name), shipped['lb'], shipped['lb'] + 25 * cases
    before, status = stock_facts(db_cursor), order_row(db_cursor, shipped['order_id'])['status']
    assert client.get('/auth/whoami', headers=who).json()['permissions']['correct_shipped_quantity'] is True
    draft = correction(client, shipped, who, new)
    assert draft.status_code == 200, draft.text
    draft = draft.json()
    assert draft['can_commit'] and not draft['blockers'], draft
    codes = {w['code'] for w in draft['warnings']}
    assert codes == {'MICHAEL_EMAILED', 'ORDERED_ABOVE_SHIPPED' if cases > 0 else 'ORDERED_BELOW_SHIPPED'}
    assert 'do not change' in draft['draft']['summary'] and 'no cambian' in draft['draft']['summary_es']
    # Nothing is saved or emailed by the draft.
    assert float(line_now(db_cursor, shipped)['quantity_lb']) == old
    db_cursor.execute("SELECT count(*) AS n FROM notices WHERE kind='order_quantity_corrected'")
    assert db_cursor.fetchone()['n'] == 0
    done = record(client, draft, who)
    assert done.status_code == 200, done.text
    done = done.json()
    row = line_now(db_cursor, shipped)
    assert float(row['quantity_lb']) == new and float(row['quantity_shipped_lb']) == old
    assert float(row['ordered_quantity']) == new / 25 and row['unit_price'] == shipped['line']['unit_price']
    if row['unit_price'] is not None:
        assert float(row['amount']) == float(row['ordered_quantity']) * float(row['unit_price'])
    assert row['line_status'] == ('partial' if cases > 0 else 'fulfilled')
    assert stock_facts(db_cursor) == before                       # shipment and stock untouched
    if cases < 0:
        assert order_row(db_cursor, shipped['order_id'])['status'] == status
    # Michael's email, once, with the facts and the receipt.
    db_cursor.execute("SELECT * FROM notices WHERE kind='order_quantity_corrected'")
    notes = db_cursor.fetchall()
    assert len(notes) == 1 and notes[0]['recipient_name'] == 'Michael' and notes[0]['email_status'] == 'pending'
    assert done['receipt_number'] in notes[0]['link'] and 'The customer PO says another quantity' in notes[0]['body']
    assert f'from {old:g} lb to {new:g} lb' in notes[0]['body'] and notes[0]['body_es']
    # The receipt shows the photo; pressing Record again changes nothing more.
    receipt = client.get('/receipts/' + done['receipt_number'], headers=who).json()
    assert [a['kind'] for a in receipt['attachments']] == ['correction_photo']
    again = record(client, draft, who).json()
    assert again['receipt_number'] == done['receipt_number'] and again['replayed'] is True
    db_cursor.execute("SELECT count(*) AS n FROM notices WHERE kind='order_quantity_corrected'")
    assert db_cursor.fetchone()['n'] == 1


def test_raising_reopens_the_rest_and_lowering_settles_it(client, db_cursor, shipped, shipping, actors):
    oid = shipped['order_id']
    db_cursor.execute("SELECT id FROM sales_order_lines WHERE sales_order_id=%s AND id<>%s", (oid, shipped['line']['id']))
    others = [r['id'] for r in db_cursor.fetchall()]
    db_cursor.execute("UPDATE sales_order_lines SET line_status='cancelled' WHERE id=ANY(%s)", (others,))
    db_cursor.execute("UPDATE sales_orders SET status='shipped' WHERE id=%s", (oid,))
    up = record(client, correction(client, shipped, LUZ, shipped['lb'] + 25).json(), LUZ)
    assert up.status_code == 200, up.text
    assert up.json()['order_status'] == 'partial_ship' and order_row(db_cursor, oid)['status'] == 'partial_ship'
    down = record(client, correction(client, shipped, LUZ, shipped['lb'], reason='The first correction was wrong').json(), LUZ)
    assert down.status_code == 200, down.text
    assert order_row(db_cursor, oid)['status'] == 'shipped' and line_now(db_cursor, shipped)['line_status'] == 'fulfilled'


def test_lowering_never_shows_negative_pounds_left(client, db_cursor, shipped):
    assert record(client, correction(client, shipped, LUZ, shipped['lb'] - 25).json(), LUZ).status_code == 200
    detail = client.get(f"/sales/orders/{shipped['order_id']}", headers=LUZ).json()
    line = next(l for l in detail['lines'] if l['line_id'] == shipped['line']['id'])
    assert line['remaining_lb'] == 0 and line['quantity_shipped_lb'] == shipped['lb']
    assert detail['totals']['remaining_lb'] >= 0
    listed = client.get('/sales/orders?limit=200', headers=LUZ).json()['orders']
    mine = next(o for o in listed if o['order_id'] == shipped['order_id'])
    assert mine['remaining_lb'] >= 0 and mine['remaining_units'] >= 0


def test_a_closed_order_stays_closed(client, db_cursor, shipped):
    db_cursor.execute("UPDATE sales_orders SET status='invoiced', state='closed', state_reason='shipped_recorded' WHERE id=%s",
                      (shipped['order_id'],))
    draft = correction(client, shipped, LUZ, shipped['lb'] + 25).json()
    assert 'stays closed' in next(w for w in draft['warnings'] if w['code'] == 'ORDERED_ABOVE_SHIPPED')['message']
    assert record(client, draft, LUZ).status_code == 200
    order = order_row(db_cursor, shipped['order_id'])
    assert (order['state'], order['status'], order['state_reason']) == ('closed', 'invoiced', 'shipped_recorded')


@pytest.mark.parametrize('who', ['Arturo', 'Miriam'])
def test_only_luz_or_michael_correct_a_shipped_quantity(client, db_cursor, shipped, who):
    who = by_name(who)
    assert client.get('/auth/whoami', headers=who).json()['permissions']['correct_shipped_quantity'] is False
    error(correction(client, shipped, who, shipped['lb'] + 25), 403, 'PERSON_NOT_ALLOWED')
    assert float(line_now(db_cursor, shipped)['quantity_lb']) == shipped['lb']


def test_with_a_personal_key_the_name_still_decides(client, db_cursor, shipped, actors, people):
    """An office key is refused unless it is Luz's; a floor key never; the shared key never."""
    db_cursor.execute("INSERT INTO actors(name,role,active,key_hash) VALUES ('Miriam key','office',true,encode(sha256('miriam-key'::bytea),'hex'))")
    main._reset_actor_cache()
    for key, code in (('miriam-key', 'PERSON_NOT_ALLOWED'), (actors['floor']['key'], 'ROLE_NOT_ALLOWED')):
        error(correction(client, shipped, headers(key), shipped['lb'] + 25), 403, code)
    r = post(client, f"/sales/orders/{shipped['order_id']}/lines/{shipped['line']['id']}/correct-shipped/prepare",
             {'quantity_lb': 75, 'reason': 'A long reason', 'attachment_id': 1}, headers(main.DASHBOARD_API_KEY))
    assert r.status_code == 403
    ok = correction(client, shipped, headers(actors['office']['key']), shipped['lb'] + 25)   # the actor behind "Luz"
    assert ok.status_code == 200, ok.text


def test_photo_reason_and_a_real_change_are_required(client, db_cursor, shipped, actors):
    up = shipped['lb'] + 25
    error(correction(client, shipped, LUZ, up, reason=None), 422, 'CORRECTION_REASON_REQUIRED')
    error(correction(client, shipped, LUZ, up, reason=' ok  '), 422, 'CORRECTION_REASON_REQUIRED')
    error(correction(client, shipped, LUZ, up, attachment_id=None), 422, 'CORRECTION_PHOTO_REQUIRED')
    error(correction(client, shipped, LUZ, up, attachment_id=999999999), 422, 'ATTACHMENT_NOT_FOUND')
    error(correction(client, shipped, LUZ, up, attachment_id=photo(client, MICHAEL)), 403, 'ATTACHMENT_WRONG_ACTOR')
    pdf = photo(client, LUZ, 'bol', b'%PDF-1.4 paperwork', 'application/pdf')
    error(correction(client, shipped, LUZ, up, attachment_id=pdf), 422, 'CORRECTION_PHOTO_REQUIRED')
    truck = photo(client, LUZ, 'truck_photo')
    error(correction(client, shipped, LUZ, up, attachment_id=truck), 422, 'ATTACHMENT_KIND_INVALID')
    for bad in (0, -5):
        assert correction(client, shipped, LUZ, bad).status_code == 422
    same = correction(client, shipped, LUZ, shipped['lb'])
    assert same.status_code == 200 and [b['code'] for b in same.json()['blockers']] == ['QUANTITY_UNCHANGED']
    used = photo(client, LUZ)
    assert record(client, correction(client, shipped, LUZ, up, attachment_id=used).json(), LUZ).status_code == 200
    error(correction(client, shipped, LUZ, shipped['lb'], attachment_id=used), 422, 'ATTACHMENT_WRONG_CONTEXT')


def everything(cur, shipped, picture):
    """All that a correction writes: line, order, reservations, the photo's claim, notices and the ticket."""
    cur.execute('SELECT ticket_id FROM attachments WHERE id=%s', (picture,))
    claim = cur.fetchone()['ticket_id']
    cur.execute('SELECT count(*) AS n FROM notices')
    notices = cur.fetchone()['n']
    cur.execute('SELECT * FROM sales_order_allocations ORDER BY id')
    reservations = [dict(r) for r in cur.fetchall()]        # read now: the helpers below reuse this cursor
    return (dict(line_now(cur, shipped)), order_row(cur, shipped['order_id'])['status'], claim, notices,
            reservations, stock_facts(cur))


def test_no_email_means_no_correction(client, db_cursor, shipped, shipping, monkeypatch):
    # 25 lb more ordered than shipped, and reserved: lowering the quantity again releases it.
    assert record(client, correction(client, shipped, LUZ, shipped['lb'] + 25).json(), LUZ).status_code == 200
    db_cursor.execute('''INSERT INTO sales_order_allocations(sales_order_id,sales_order_line_id,product_id,lot_id,quantity_lb,source)
                         VALUES (%s,%s,%s,%s,25,'manual')''', (shipped['order_id'], shipped['line']['id'],
                                                              shipped['line']['product_id'], shipping['lot_id']))
    picture = photo(client, LUZ)
    draft = correction(client, shipped, LUZ, shipped['lb'], attachment_id=picture).json()
    before = everything(db_cursor, shipped, picture)
    assert [r['status'] for r in before[4]] == ['active']
    real = person_notices.notify

    def after_the_insert(*a, **k):
        assert real(*a, **k)
        raise RuntimeError('the server stopped right after the notice was written')
    with monkeypatch.context() as patch:       # not undo(): the client fixture's connection is patched too
        patch.setattr(person_notices, 'notify', lambda *a, **k: [])
        error(record(client, draft, LUZ), 503, 'NOTICE_NOT_RECORDED')
        assert everything(db_cursor, shipped, picture) == before      # neither the correction nor a notice
        patch.setattr(person_notices, 'notify', after_the_insert)
        with pytest.raises(RuntimeError, match='right after the notice'):
            record(client, draft, LUZ)
        assert everything(db_cursor, shipped, picture) == before
    # The same draft still works once the notice can be recorded: one correction, one notice.
    ok = record(client, draft, LUZ)
    assert ok.status_code == 200, ok.text
    after = everything(db_cursor, shipped, picture)
    assert [r['status'] for r in after[4]] == ['released']
    assert float(after[0]['quantity_lb']) == shipped['lb'] and after[2] is not None and after[3] == before[3] + 1
    db_cursor.execute("DELETE FROM migration_markers WHERE name='109_person_notices'")
    error(correction(client, shipped, LUZ, shipped['lb'] + 25), 409, 'NOTICE_UNAVAILABLE')


def test_a_draft_is_refused_when_the_line_moved_meanwhile(client, db_cursor, shipped):
    first = correction(client, shipped, LUZ, shipped['lb'] + 25).json()
    newer = record(client, correction(client, shipped, MICHAEL, shipped['lb'] + 50).json(), MICHAEL)
    assert newer.status_code == 200, newer.text
    late = record(client, first, LUZ)
    assert late.status_code == 409, late.text
    assert late.json()['detail']['error_code'] == 'TICKET_STALE'
    assert late.json()['detail']['blockers'][0]['code'] == 'ORDER_CHANGED'
    assert float(line_now(db_cursor, shipped)['quantity_lb']) == shipped['lb'] + 50      # Michael's number stands
    db_cursor.execute("SELECT count(*) AS n FROM notices WHERE kind='order_quantity_corrected'")
    assert db_cursor.fetchone()['n'] == 1


def test_a_shipment_after_the_draft_needs_a_new_draft(client, db_cursor, shipping, actors, mailed):
    oid, line = shipped_order(client, db_cursor, shipping, actors)
    ship(client, shipping, actors, oid, line, 25)
    partly = {'order_id': oid, 'line': line, 'lb': float(line['quantity_lb'])}
    draft = correction(client, partly, LUZ, 100).json()
    assert draft['draft']['after_shipping']['shipped_lb'] == 25
    ship(client, shipping, actors, oid, line, 25)
    late = record(client, draft, LUZ)
    assert late.status_code == 409 and late.json()['detail']['blockers'][0]['code'] == 'ORDER_CHANGED'


def test_a_voided_shipment_does_not_count_as_shipped(client, db_cursor, shipping, actors, mailed):
    oid, line = shipped_order(client, db_cursor, shipping, actors)
    db_cursor.execute('UPDATE sales_order_lines SET quantity_lb=100 WHERE id=%s', (line['id'],))
    db_cursor.execute("UPDATE sales_order_lines SET line_status='cancelled' WHERE sales_order_id=%s AND id<>%s", (oid, line['id']))
    wrong = ship(client, shipping, actors, oid, line, 60)
    ship(client, shipping, actors, oid, line, 40)
    assert order_row(db_cursor, oid)['status'] == 'shipped'
    db_cursor.execute('''SELECT transaction_id FROM sales_order_shipments WHERE sales_order_line_id=%s
                         ORDER BY id LIMIT 1''', (line['id'],))
    void = client.post(f"/void/{db_cursor.fetchone()['transaction_id']}", headers=headers(actors['owner']['key']),
                       json={'reason': 'Wrong lot on the truck'})
    assert void.status_code == 200, (void.text, wrong)
    target = {'order_id': oid, 'line': line, 'lb': 100.0}
    draft = correction(client, target, LUZ, 75).json()
    assert draft['draft']['after_shipping']['shipped_lb'] == 40
    done = record(client, draft, LUZ)
    assert done.status_code == 200, done.text
    assert line_now(db_cursor, target)['line_status'] == 'partial'          # 40 of 75, not 100 of 75
    assert done.json()['order_status'] == order_row(db_cursor, oid)['status'] == 'partial_ship'


def test_the_order_is_locked_before_the_photo(client, db_cursor, shipped, monkeypatch):
    """Ship takes the order, then the photo. The other way round here, two recordings could wait for each other."""
    import attachments
    import order_tickets
    seen = []
    load, verified = order_tickets.load_order, attachments.verified
    monkeypatch.setattr(order_tickets, 'load_order', lambda cur, oid, *, lock=False: (seen.append(f'order {lock}'), load(cur, oid, lock=lock))[1])
    monkeypatch.setattr(attachments, 'verified', lambda *a, **k: (seen.append('photo'), verified(*a, **k))[1])
    draft = correction(client, shipped, LUZ, shipped['lb'] + 25).json()
    assert seen[:2] == ['order True', 'photo']
    seen.clear()
    assert record(client, draft, LUZ).status_code == 200
    assert seen[:2] == ['order True', 'photo']


def test_the_ordinary_line_update_still_refuses_a_shipped_line(client, db_cursor, shipped, actors):
    path = f"/sales/orders/{shipped['order_id']}/lines/{shipped['line']['id']}/update"
    r = post(client, path + '/prepare', {'quantity_lb': shipped['lb'] + 25}, LUZ)
    assert r.status_code != 200 or r.json()['can_commit'] is False
    smuggled = post(client, path + '/prepare', {'quantity_lb': shipped['lb'] + 25, 'after_shipping': {
        'reason': 'Trying', 'attachment_id': 1}}, LUZ)
    assert smuggled.status_code != 200 or smuggled.json()['can_commit'] is False
    direct = client.patch(path, params={'quantity_lb': shipped['lb'] + 25}, headers=headers(actors['owner']['key']))
    assert direct.status_code in (404, 409)
    assert float(line_now(db_cursor, shipped)['quantity_lb']) == shipped['lb']


def test_nothing_shipped_yet_goes_to_the_ordinary_update(client, db_cursor, shipping, actors, mailed):
    oid, line = shipped_order(client, db_cursor, shipping, actors)
    r = correction(client, {'order_id': oid, 'line': line}, LUZ, float(line['quantity_lb']) + 25)
    assert r.status_code == 200 and [b['code'] for b in r.json()['blockers']] == ['LINE_NOT_SHIPPED']


# ── 4 and 5. Shortages and unidentified lots ─────────────────────────────

def open_item(cur, kind, lot=None, product=None):
    cur.execute('''INSERT INTO exceptions(kind,severity,product_id,lot_id,due_at,detail)
                   VALUES (%s,'warn',%s,%s,clock_timestamp()+interval '1 day','{}') RETURNING id''', (kind, product, lot))
    return cur.fetchone()['id']


@pytest.fixture
def unnamed_lot(client, payload, actors, people, monkeypatch):
    monkeypatch.setattr(lot_confirmation, 'followed_up', lambda payload: True)      # a task opened before B09
    draft = receive_prepare(client, payload | {'supplier_lot_code': 'UNKNOWN', 'no_supplier_lot': True}, actors['floor']['key'])
    r = commit(client, draft, actors['floor']['key'])
    assert r.status_code == 200, r.text
    return r.json()


@pytest.mark.parametrize('kind', ['SHORTAGE', 'NEGATIVE_BALANCE'])
def test_shortages_stay_with_arturo_or_michael(client, db_cursor, unnamed_lot, people, actors, kind):
    db_cursor.execute((ROOT / 'migrations/092_shortage_unverified_close.sql').read_text())
    db_cursor.execute('SELECT product_id FROM lots WHERE id=%s', (unnamed_lot['lot_id'],))
    eid = open_item(db_cursor, kind, unnamed_lot['lot_id'], db_cursor.fetchone()['product_id'])
    for who in (LUZ, MIRIAM, headers(actors['office']['key'])):
        assert client.get(f'/exceptions/{eid}', headers=who).json()['allowed_actions'] == []
        for body in ({'resolution_kind': 'counted', 'note': 'Counted it today', 'counted_lb': 0},
                     {'resolution_kind': 'unverified', 'note': 'Nobody knows what happened'}):
            for route in ('resolve', 'resolve/prepare'):
                r = post(client, f'/exceptions/{eid}/{route}', body, who)
                assert r.status_code == 403 and r.json()['detail']['error_code'] in ('PERSON_NOT_ALLOWED', 'ROLE_NOT_ALLOWED'), r.text
    assert exception(db_cursor, eid)['status'] == 'open'
    for who in (ARTURO, MICHAEL):
        assert 'counted' in client.get(f'/exceptions/{eid}', headers=who).json()['allowed_actions']
    if kind == 'SHORTAGE':
        done = post(client, f'/exceptions/{eid}/resolve', {'resolution_kind': 'unverified', 'note': 'Bag was empty, nobody counted'}, ARTURO)
        assert done.status_code == 200, done.text


def test_unidentified_lots_stay_with_arturo_or_michael(client, db_cursor, unnamed_lot, people, actors):
    lot, eid = unnamed_lot['lot_id'], unnamed_lot['exception_id']
    url, body = f'/lots/{lot}/supplier-lot/prepare', {'supplier_lot_code': 'REAL-123', 'reason_code': 'data_entry_error'}
    for who in (LUZ, MIRIAM, headers(actors['office']['key'])):
        assert client.get(f'/exceptions/{eid}', headers=who).json()['allowed_actions'] == []
        r = post(client, url, body, who)
        error(r, 403, 'PERSON_NOT_ALLOWED')
        assert 'Arturo or Michael can' in r.json()['detail']['message'] and r.json()['detail']['message_es']
        db_cursor.execute('SELECT lot_code FROM lots WHERE id=%s', (lot,))
        direct = client.patch(f"/lots/{db_cursor.fetchone()['lot_code']}/supplier-lot", json={'supplier_lot_code': 'REAL-123'}, headers=who)
        assert direct.status_code == 403, direct.text
    assert exception(db_cursor, eid)['status'] == 'open'
    draft = post(client, url, body, ARTURO)
    assert draft.status_code == 200, draft.text
    assert record(client, draft.json(), ARTURO).status_code == 200
    assert exception(db_cursor, eid)['status'] == 'resolved'
    # Correcting the code of a lot that already has one stays open to Luz.
    fix = post(client, url, {'supplier_lot_code': 'REAL-124', 'reason_code': 'data_entry_error'}, LUZ)
    assert fix.status_code == 200, fix.text


@pytest.mark.parametrize('code', ['UNKNOWN', 'n/a', 'Not available', 'TBD', ' ', None])
def test_an_old_lot_with_a_placeholder_code_counts_as_unidentified(client, db_cursor, unnamed_lot, people, actors, code):
    lot = unnamed_lot['lot_id']      # from before migration 064: no status and no open item, only the word
    db_cursor.execute('UPDATE lots SET supplier_lot_code=%s, identity_status=NULL WHERE id=%s RETURNING lot_code', (code, lot))
    lot_code = db_cursor.fetchone()['lot_code']
    db_cursor.execute("UPDATE exceptions SET status='resolved', resolved_at=clock_timestamp() WHERE id=%s", (unnamed_lot['exception_id'],))
    for who in (LUZ, MIRIAM):
        error(post(client, f'/lots/{lot}/supplier-lot/prepare', {'supplier_lot_code': 'REAL-9', 'reason_code': 'data_entry_error'}, who),
              403, 'PERSON_NOT_ALLOWED')
        assert client.patch(f'/lots/{lot_code}/supplier-lot', json={'supplier_lot_code': 'REAL-9'}, headers=who).status_code == 403
    error(client.patch(f'/lots/{lot_code}/supplier-lot', json={'supplier_lot_code': 'REAL-9'}, headers=headers(actors['office']['key'])),
          403, 'PERSON_NOT_ALLOWED')
    ok = post(client, f'/lots/{lot}/supplier-lot/prepare', {'supplier_lot_code': 'REAL-9', 'reason_code': 'data_entry_error'}, ARTURO)
    assert ok.status_code == 200, ok.text


@pytest.mark.parametrize('blank', ['', '  ', 'UNKNOWN', 'n/a'])
def test_an_office_key_cannot_blank_a_real_supplier_code(client, db_cursor, unnamed_lot, people, actors, blank):
    db_cursor.execute("UPDATE lots SET supplier_lot_code='REAL-1', identity_status='identified' WHERE id=%s RETURNING lot_code",
                      (unnamed_lot['lot_id'],))
    path = f"/lots/{db_cursor.fetchone()['lot_code']}/supplier-lot"
    db_cursor.execute("UPDATE exceptions SET status='resolved', resolved_at=clock_timestamp() WHERE id=%s", (unnamed_lot['exception_id'],))
    office = headers(actors['office']['key'])       # by name this direct route is Michael's alone
    assert client.patch(path, json={'supplier_lot_code': 'REAL-2'}, headers=LUZ).status_code == 403
    refused = client.patch(path, json={'supplier_lot_code': blank}, headers=office)
    assert refused.status_code in (409, 422) and 'SUPPLIER_LOT_CODE_INVALID' in refused.text, refused.text
    db_cursor.execute('SELECT supplier_lot_code FROM lots WHERE id=%s', (unnamed_lot['lot_id'],))
    assert db_cursor.fetchone()['supplier_lot_code'] == 'REAL-1'
    assert client.patch(path, json={'supplier_lot_code': 'REAL-2'}, headers=office).status_code == 200


def test_the_direct_route_locks_the_lot_before_it_asks_who():
    source = inspect.getsource(main.update_supplier_lot)
    assert source.index('FOR UPDATE') < source.index('require_identifier') < source.index('UPDATE lots SET')


def test_a_lot_that_loses_its_code_after_the_draft_is_refused_at_record(client, db_cursor, unnamed_lot, people):
    lot = unnamed_lot['lot_id']
    db_cursor.execute("UPDATE lots SET supplier_lot_code='OLD-1', identity_status='identified' WHERE id=%s", (lot,))
    db_cursor.execute("UPDATE exceptions SET status='resolved', resolved_at=clock_timestamp() WHERE id=%s", (unnamed_lot['exception_id'],))
    draft = post(client, f'/lots/{lot}/supplier-lot/prepare', {'supplier_lot_code': 'OLD-2', 'reason_code': 'data_entry_error'}, LUZ)
    assert draft.status_code == 200, draft.text
    db_cursor.execute("UPDATE lots SET identity_status='unidentified' WHERE id=%s", (lot,))
    error(record(client, draft.json(), LUZ), 403, 'PERSON_NOT_ALLOWED')


# ── 6. Count corrections and found stock ─────────────────────────────────

@pytest.mark.parametrize('action', ['adjust', 'found'])
def test_counts_and_found_stock_stay_with_arturo_or_michael(client, db_cursor, unnamed_lot, people, action):
    db_cursor.execute('SELECT product_id FROM lots WHERE id=%s', (unnamed_lot['lot_id'],))
    product = db_cursor.fetchone()['product_id']
    now = main.get_plant_now().isoformat()
    path = '/adjust/prepare' if action == 'adjust' else '/inventory/found/prepare'
    body = ({'lot_id': unnamed_lot['lot_id'], 'delta_lb': -1, 'reason_code': 'count_unknown', 'note': 'Counted one less', 'occurred_at': now}
            if action == 'adjust' else
            {'product_id': product, 'quantity': 5, 'reason_code': 'physical_count', 'notes': 'Behind the rack', 'occurred_at': now})
    for who, name in ((LUZ, 'Luz'), (MIRIAM, 'Miriam')):
        assert client.get('/auth/whoami', headers=who).json()['permissions'][action] is False
        r = post(client, path, body, who)
        error(r, 403, 'PERSON_NOT_ALLOWED')
        detail = r.json()['detail']
        assert detail['message'].startswith(name) and 'Arturo or Michael can' in detail['message'] and detail['message_es']
    for who in (ARTURO, MICHAEL):
        assert client.get('/auth/whoami', headers=who).json()['permissions'][action] is True
        r = post(client, path, body, who)
        assert r.status_code != 403, r.text


def test_every_direct_count_and_found_route_names_a_limited_action():
    """No side door: each direct route that posts a count or found stock is checked as adjust or found."""
    paths = {(m, r.path) for r in main.app.routes for m in getattr(r, 'methods', None) or ()
             if m == 'POST' and (r.path.startswith('/adjust') or r.path.startswith('/inventory/found'))}
    direct = {p for p in paths if not p[1].endswith('/prepare')}
    assert direct and all(permissions.ROUTE_ACTIONS.get(p) in permissions.INVENTORY_ACTIONS for p in direct), direct


# ── 7. Received dates ────────────────────────────────────────────────────

def test_only_michael_moves_a_received_date_more_than_14_days_back(client, db_cursor, unnamed_lot, people, actors):
    url = f"/lots/{unnamed_lot['lot_id']}/received-at"
    now = main.get_plant_now()
    far, near = (now - timedelta(days=15)).isoformat(), (now - timedelta(days=13)).isoformat()
    for who in (headers(actors['office']['key']), headers(actors['floor']['key'])):
        error(client.patch(url, json={'received_at': far}, headers=who), 403, 'BACKFILL_OWNER_ONLY')
        assert client.patch(url, json={'received_at': near}, headers=who).status_code == 200
    for who in (LUZ, ARTURO, MIRIAM):
        assert client.patch(url, json={'received_at': far}, headers=who).status_code == 403
    for who in (MICHAEL, headers(actors['owner']['key'])):
        assert client.patch(url, json={'received_at': far}, headers=who).status_code == 200
