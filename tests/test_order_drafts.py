"""Local-only workflow checks. Both customer and staff mail transports are replaced."""
from base64 import b64encode
from datetime import date
from pathlib import Path
from uuid import uuid4

import pytest

import order_confirmation as mail
import order_drafts as drafts
import person_notices
from tests.test_actor_attribution import actors, client  # noqa: F401
from tests.test_order_page_edit import by_name
from tests.test_order_tickets import catalog, create_body  # noqa: F401
from tests.test_person_notices import notices_on  # noqa: F401
from tests.test_trusted_browsers import migrated, people  # noqa: F401

pytestmark = pytest.mark.db
OFFICE, SECOND, OWNER, FLOOR = map(by_name, ('Luz', 'Miriam', 'Michael', 'Arturo'))
UP = Path('migrations/121_order_drafts.sql').read_text()
DOWN = Path('migrations/down/121_order_drafts_down.sql').read_text()
DAY = '2027-05-14'
PHOTO = b'%PDF-1.4 Sample purchase message'


@pytest.fixture(autouse=True)
def box(client, db_cursor, notices_on, monkeypatch):
    monkeypatch.setenv('PERSON_SELECT_ENABLED', '1')
    db_cursor.execute(UP)
    db_cursor.execute("UPDATE notice_people SET email='desk@example.invalid' WHERE display_name='Luz'")
    monkeypatch.setattr(person_notices, 'kick', lambda api: None)
    monkeypatch.delenv('ORDER_CONFIRMATION_EMAIL_ENABLED', raising=False)
    monkeypatch.setenv('RECONCILIATION_EMAIL_FROM', 'Sample Works <sender@example.invalid>')
    monkeypatch.setenv('RESEND_API_KEY', 'test-only')
    sent = []

    def fake(envelope, key):
        sent.append((envelope, key))
        return 'sent', 'sample-delivery'

    monkeypatch.setattr(mail, 'deliver', fake)
    return sent


def write(client, path, data, who=OFFICE, status=200):
    r = client.post(path, json=data, headers=who)
    assert r.status_code == status, r.text
    return r.json()


def get(client, path, who=OFFICE):
    r = client.get(path, headers=who)
    assert r.status_code == 200, r.text
    return r.json()


def form(catalog):
    return dict(customer={'id': catalog['customer'], 'label': 'River Market'}, requested_ship_date=DAY,
                customer_po='PO-' + catalog['suffix'], source_note='Sample phone note',
                lines=[dict(product={'id': catalog['products'][p]}, quantity=n, unit=u)
                       for p, n, u in [('food', '2', 'cases'), ('pallet', '3', 'each')]])


def save(client, data, who=OFFICE, **kwargs):
    return write(client, '/order-drafts', dict(id=str(uuid4()), version=0, form=data, **kwargs), who)


def prepare(client, catalog, saved, who=OFFICE, status=200, **extras):
    body = create_body(catalog, requested_ship_date=DAY, notes='Confidential instructions',
                       saved_draft={'id': saved['id'], 'version': saved['version']})
    body.update(extras)
    return write(client, '/sales/orders/prepare', body, who, status)


def commit(client, ticket, who=OFFICE, status=200):
    return write(client, '/tickets/' + ticket['ticket'] + '/commit',
                 dict(payload_hash=ticket['payload_hash'],
                      acknowledged_warnings=[w['code'] for w in ticket['warnings'] if w['requires_ack']]), who, status)


def counts(cur):
    tables = ['sales_orders', 'sales_order_lines', 'sales_order_flags', 'sales_order_allocations',
              'transactions', 'transaction_lines', 'shipments', 'notices', 'write_tickets']
    cur.execute('SELECT ' + ','.join(f'(SELECT count(*) FROM {t}) AS {t}' for t in tables))
    return dict(cur.fetchone())


def test_incomplete_entries_are_invisible_to_every_order_consumer(client, db_cursor, catalog, box):
    before = counts(db_cursor)
    before_make = get(client, '/production/to-make')
    for person in (OFFICE, SECOND, OWNER):
        empty = save(client, {}, person)
        assert set(empty['missing']) == {'date', 'customer', 'products', 'quantities'}
    partial = save(client, {'customer': {'label': 'Unresolved River Market'}, 'lines': [{'quantity': 'unknown'}]})
    assert partial['form']['lines'][0]['quantity'] == 'unknown'
    complete = save(client, form(catalog))
    assert not complete['missing']
    assert counts(db_cursor) == before
    assert get(client, '/production/to-make')['items'] == before_make['items']
    assert complete['id'] not in str(get(client, '/sales/orders'))
    assert len(get(client, '/order-drafts')['drafts']) == 5
    assert not box


def test_access_and_discard(client, catalog, db_cursor):
    saved = save(client, {})
    path = '/order-drafts/' + saved['id']
    for url in ('/order-drafts', path, path + '/original', '/order-confirmations/1'):
        assert client.get(url, headers=FLOOR).status_code == 403
    write(client, '/order-drafts', dict(id=str(uuid4()), version=0, form={}), FLOOR, 403)
    write(client, path + '/discard', dict(version=1, reason=' '), status=422)
    write(client, path + '/discard', dict(version=1, reason='Duplicate sample'), SECOND)
    assert get(client, '/order-drafts')['drafts'] == []
    db_cursor.execute('SELECT discard_reason,finished_by FROM customer_order_drafts')
    assert db_cursor.fetchone()['discard_reason'] == 'Duplicate sample'
    write(client, '/order-drafts', dict(id=saved['id'], version=1, form={}), status=409)


def test_required_details_and_stale_edits(client, catalog):
    empty = save(client, {})
    prepare(client, catalog, empty, status=422)
    body = dict(id=empty['id'], version=1, form=form(catalog))
    saved = write(client, '/order-drafts', body, SECOND)
    write(client, '/order-drafts', body, status=409)
    prepare(client, catalog, saved, status=422, requested_ship_date=None)
    prepare(client, catalog, saved, FLOOR, 403)
    changed = create_body(catalog, cases=100)['lines']
    prepare(client, catalog, saved, lines=changed, status=409)
    ticket = prepare(client, catalog, saved)
    assert 'order_number_provisional' not in ticket['draft']
    write(client, '/order-drafts', dict(body, version=2))
    commit(client, ticket, status=409)
    assert get(client, '/order-drafts')['drafts']


@pytest.fixture
def ordered(client, catalog, db_cursor):
    doc = {'mime': 'application/pdf', 'name': 'sample.pdf', 'data': b64encode(PHOTO).decode()}
    saved = save(client, form(catalog), original=doc)
    one = prepare(client, catalog, saved)
    two = prepare(client, catalog, saved, SECOND)
    created = commit(client, one)
    assert commit(client, one)['order_id'] == created['order_id']
    commit(client, two, SECOND, 409)
    assert not get(client, '/order-drafts')['drafts']
    db_cursor.execute('SELECT count(*) AS n FROM sales_orders WHERE customer_id=%s', (catalog['customer'],))
    assert db_cursor.fetchone()['n'] == 1
    return '/order-confirmations/' + str(created['order_id'])


def test_duplicate_review_and_original_transfer(ordered, client, catalog, db_cursor):
    view = get(client, ordered)
    assert view['source']['source_note'] == 'Sample phone note'
    path = '/order-drafts/' + view['source']['id'] + '/original'
    assert client.get(path, headers=SECOND).content == PHOTO
    assert client.get(path, headers=FLOOR).status_code == 403
    another = prepare(client, catalog, save(client, form(catalog)))
    assert any(w['code'] == 'DUPLICATE_CUSTOMER_PO' and w['requires_ack'] for w in another['warnings'])
    db_cursor.execute(DOWN)
    assert not drafts.enabled(db_cursor)
    db_cursor.execute(UP)
    assert get(client, ordered)['source']['original_name'] == 'sample.pdf'


def test_reminder_boundaries_and_repeat_runs(client, db_cursor, catalog):
    saved = save(client, {})
    db_cursor.execute("UPDATE customer_order_drafts SET created_at='2026-12-11 13:00-05'")  # Friday
    write(client, '/order-drafts', dict(id=saved['id'], version=1, form=form(catalog)))
    def run(day):
        return person_notices.run_reminders(None, db_cursor, date(2026, 12, day),
                                            [('drafts', drafts.reminders)])['drafts']
    assert [run(day) for day in (14, 15, 15, 16)] == [0, 1, 0, 2]
    db_cursor.execute("SELECT recipient_name,email_status FROM notices WHERE kind='unfinished_orders' ORDER BY id")
    rows = db_cursor.fetchall()
    assert [r['recipient_name'] for r in rows] == ['Luz', 'Luz', 'Michael']
    assert all(r['email_status'] == 'pending' for r in rows)
    write(client, '/order-drafts/' + saved['id'] + '/discard', {'version': 2, 'reason': 'Test only'})
    assert run(17) == 0


def test_preview_then_explicit_send_and_repeat_warning(ordered, client, db_cursor, box, monkeypatch):
    preview = get(client, ordered)
    assert not preview['enabled'] and not box
    body = dict(preview=preview['preview'], address='orders@example.invalid')
    write(client, ordered + '/send', body, status=403)
    monkeypatch.setenv('ORDER_CONFIRMATION_EMAIL_ENABLED', '1')
    write(client, ordered + '/send', body, FLOOR, 403)
    write(client, ordered + '/send', dict(body, address='a@example.invalid\nBcc: b@example.invalid'), status=422)
    assert not box
    assert write(client, ordered + '/send', body)['delivery'] == 'sent'
    envelope = box[0][0]
    assert envelope['reply_to'] == 'desk@example.invalid' and envelope['to'] == body['address']
    assert envelope['text'] == preview['text'] and envelope['subject'] == preview['subject']
    assert DAY in envelope['text'] and 'Granola' in envelope['text'] and 'cases' in envelope['text']
    for private in ('Pallet Charge', 'Confidential', 'Sample phone', '$', '30.00', 'stock', 'unit_price'):
        assert private not in str(envelope)
    write(client, ordered + '/send', body, status=409)
    again = get(client, ordered, SECOND)
    assert again['already_sent'] and again['history'][0]['sent_at']
    assert again['history'][0]['actor_name'] == 'Luz'
    db_cursor.execute('SELECT envelope FROM order_confirmation_mail')
    assert db_cursor.fetchone()['envelope'] == envelope
    body.update(preview=again['preview'])
    write(client, ordered + '/send', body, SECOND, 409)
    assert len(box) == 1
    write(client, ordered + '/send', dict(body, confirm_resend=True), SECOND)
    assert len(box) == 2


def test_customer_address_stale_preview_and_unknown_result(ordered, client, catalog, db_cursor, box, monkeypatch):
    monkeypatch.setenv('ORDER_CONFIRMATION_EMAIL_ENABLED', '1')
    path = ordered + '/send'
    address = 'customer@example.invalid'
    old = get(client, ordered, OWNER)
    db_cursor.execute('UPDATE customers SET email=%s WHERE id=%s', (address, catalog['customer']))
    write(client, path, dict(preview=old['preview'], address=address), OWNER, 409)
    view = get(client, ordered, OWNER)
    assert view['address'] == address
    write(client, path, dict(preview=view['preview'], address='somebody@example.invalid'), OWNER, 422)
    db_cursor.execute("UPDATE sales_orders SET requested_ship_date='2027-05-15' WHERE customer_id=%s", (catalog['customer'],))
    write(client, path, dict(preview=view['preview'], address=address), OWNER, 409)
    def timeout(*args):
        raise TimeoutError()
    monkeypatch.setattr(mail, 'deliver', timeout)
    body = dict(preview=get(client, ordered, OWNER)['preview'], address=address)
    assert write(client, path, body, OWNER)['delivery'] == 'unknown'
    body.update(preview=get(client, ordered, OWNER)['preview'], confirm_resend=True)
    write(client, path, body, OWNER, 409)
    assert not box


def test_empty_down_and_disabled_read(client, db_cursor):
    db_cursor.execute(DOWN)
    assert client.get('/order-drafts', headers=OFFICE).status_code == 409
    db_cursor.execute("SELECT to_regclass('public.customer_order_drafts') AS table_name")
    assert db_cursor.fetchone()['table_name'] is None
    db_cursor.execute(UP)
    db_cursor.execute(UP)
    assert get(client, '/order-drafts')['drafts'] == []


def test_duplicate_save_bad_upload_and_no_handoff_to_another_person(client, db_cursor, catalog):
    body = dict(id=str(uuid4()), version=0, form=form(catalog))
    bad = dict(name='sample.pdf', mime='application/pdf', data=b64encode(b'not a pdf').decode())
    write(client, '/order-drafts', dict(body, original=bad), status=422)
    saved = write(client, '/order-drafts', body)
    assert write(client, '/order-drafts', body)==saved
    write(client, '/order-drafts', body, SECOND, status=409)
    assert len(get(client, '/order-drafts')['drafts']) == 1
    prepared = prepare(client, catalog, saved)
    write(client, '/order-drafts/' + saved['id'] + '/discard', dict(version=1, reason='Wrong request'), OWNER)
    commit(client, prepared, status=409)
    db_cursor.execute('SELECT count(*) AS n FROM sales_orders WHERE customer_id=%s', (catalog['customer'],))
    assert db_cursor.fetchone()['n'] == 0


def test_no_customer_mail_for_missing_date_or_missing_reply(ordered, client, db_cursor, box, monkeypatch):
    monkeypatch.setenv('ORDER_CONFIRMATION_EMAIL_ENABLED', '1')
    db_cursor.execute("UPDATE notice_people SET email=NULL WHERE display_name='Luz'")
    view = get(client, ordered)
    assert not view['enabled']
    write(client, ordered + '/send', dict(address='sample@example.invalid', preview=view['preview']), status=403)
    db_cursor.execute("UPDATE notice_people SET email='desk@example.invalid' WHERE display_name='Luz'")
    db_cursor.execute("UPDATE sales_orders SET requested_ship_date=NULL WHERE id=%s", (int(ordered.split('/')[-1]),))
    view = get(client, ordered)
    assert not view['ready'] and not view['text']
    write(client, ordered + '/send', dict(address='sample@example.invalid', preview=view['preview']), status=409)
    assert not box

def test_old_ticket_after_rollout_and_replay(client,db_cursor,catalog):
    db_cursor.execute(DOWN)
    p=write(client,'/sales/orders/prepare',create_body(catalog))
    db_cursor.execute(UP)
    first=commit(client,p)
    assert commit(client,p)['order_id']==first['order_id']


def test_identical_retry_then_continue(client,catalog):
    req=dict(id=str(uuid4()),version=0,form=form(catalog))
    for v in (0,1):
        req.update(version=v)
        req['form']['source_note']='Revision '+str(v)
        saved=write(client,'/order-drafts',req)
        assert saved['version']==v+1 and write(client,'/order-drafts',req)==saved
        write(client,'/order-drafts',req,SECOND,409)
        write(client,'/order-drafts',dict(req,form={}),status=409)


@pytest.mark.parametrize('arrived',[True,False])
@pytest.mark.parametrize('state',['sending','unknown'])
def test_owner_resolves_uncertain_once(ordered,client,db_cursor,box,monkeypatch,arrived,state):
    monkeypatch.setenv('ORDER_CONFIRMATION_EMAIL_ENABLED','1')
    def lost(*args):
        box.append(args)
        raise TimeoutError()
    monkeypatch.setattr(mail,'deliver',lost)
    body=dict(preview=get(client,ordered)['preview'],address='customer@example.invalid')
    assert write(client,ordered+'/send',body)['delivery']=='unknown'
    db_cursor.execute("UPDATE order_confirmation_mail SET status=%s",(state,))
    old=get(client,ordered,OWNER)
    check=dict(attempt=old['history'][0]['id'],arrived=arrived)
    for person in (OFFICE,SECOND,FLOOR):
        write(client,ordered+'/check',check,person,403)
    write(client,ordered+'/check',check,OWNER)
    write(client,ordered+'/check',dict(check,arrived=not arrived),OWNER,409)
    view=get(client,ordered,OWNER)
    assert not view['uncertain'] and view['already_sent']==arrived
    audit=view['history'][0]['delivery_check']
    assert audit['name']=='Michael' and audit['at'] and audit['arrived']==arrived
    write(client,ordered+'/send',dict(body,preview=old['preview']),OWNER,409)
    if arrived:
        write(client,ordered+'/send',dict(body,preview=view['preview']),OWNER,409)
    assert len(box)==1


def test_open_drafts_in_order_review(client,catalog):
    saved=save(client,form(catalog))
    p=write(client,'/sales/orders/prepare',create_body(catalog),SECOND)
    w=next(w for w in p['warnings'] if w['code']=='OPEN_CUSTOMER_DRAFTS')
    assert 'Luz' in w['message'] and saved['id'][:8] in w['message_es']


def test_since_first_save_and_price_difference(client,catalog,db_cursor):
    data=form(catalog)
    data['lines'][0]['unit_price']='26'
    saved=save(client,data)
    p=write(client,'/sales/orders/prepare',create_body(catalog,customer_po='OTHER-336'),SECOND)
    live=commit(client,p,SECOND)
    fresh=write(client,'/order-drafts',dict(id=saved['id'],version=1,form=data))
    p=prepare(client,catalog,fresh)
    warnings={w['code']:w for w in p['warnings']}
    assert live['order_number'] in warnings['ORDERS_SINCE_DRAFT']['message']
    assert 'OPEN_CUSTOMER_DRAFTS' not in warnings


def test_price_difference_requires_review(client,catalog):
    data=form(catalog)
    data['lines'][0]['unit_price']='26'
    p=prepare(client,catalog,save(client,data))
    w=next(w for w in p['warnings'] if w['code']=='DRAFT_PRICE_CHANGED')
    assert w['requires_ack'] and '26' in w['message'] and '30' in w['message_es']
    write(client,'/tickets/'+p['ticket']+'/commit',dict(payload_hash=p['payload_hash']),status=409)


def test_order_page_gated_by_marker(ordered,client,db_cursor):
    url='/sales/orders/'+ordered.split('/')[-1]
    assert get(client,url)['confirmation_available']
    db_cursor.execute(DOWN)
    assert not get(client,url)['confirmation_available']
    assert 'data.confirmation_available' in Path('dashboard/dashboard.js').read_text()
