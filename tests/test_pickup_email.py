"""The "ready for pickup" customer email (B47). Local only: the mail transport is replaced.

Same switch, same table and same rules as the order confirmation (tests/test_order_drafts.py);
only the kind, the text and when it may be sent differ.
"""
import pytest

import order_confirmation as mail
from tests.test_actor_attribution import actors, client  # noqa: F401
from tests.test_order_drafts import FLOOR, OFFICE, OWNER, SECOND, box, get, ordered, write  # noqa: F401
from tests.test_order_tickets import catalog  # noqa: F401
from tests.test_order_tickets import create_body, line_rows
from tests.test_person_notices import notices_on  # noqa: F401
from tests.test_ship_tickets import ship_body, shipping, storage  # noqa: F401
from tests.test_write_tickets import commit, headers
from tests.test_write_tickets_part2 import items  # noqa: F401
from tests.test_trusted_browsers import migrated, people  # noqa: F401

pytestmark = pytest.mark.db
REAL_DELIVER = mail.deliver
TO = 'customer@example.invalid'
SWITCH = 'ORDER_CONFIRMATION_EMAIL_ENABLED'


@pytest.fixture
def pickup(ordered, client, db_cursor):
    """An open order marked Ready to ship. Returns the pickup email path."""
    order_id = int(ordered.split('/')[-1])
    db_cursor.execute("""INSERT INTO sales_order_flags(so_number,ready,ready_at)
                         SELECT order_number,true,now() FROM sales_orders WHERE id=%s""", (order_id,))
    return '/order-pickup-emails/' + str(order_id)


def refused(client, path, body, code, who=OFFICE, status=409):
    r = client.post(path, json=body, headers=who)
    assert r.status_code == status, r.text
    assert r.json()['detail']['error_code'] == code, r.text
    return r.json()['detail']


def rows(cur):
    cur.execute('SELECT envelope,status FROM order_confirmation_mail ORDER BY id')
    return cur.fetchall()


def body_for(client, path, who=OFFICE, **extra):
    return dict(preview=get(client, path, who)['preview'], address=TO, **extra)


def test_switch_off_shows_the_text_and_refuses_to_send(pickup, client, db_cursor, box):
    view = get(client, pickup)
    assert view['kind'] == 'pickup' and view['ready'] and not view['blocked'] and not view['enabled']
    assert view['subject'] == 'Your order ' + view['order'] + ' is ready for pickup'
    assert view['text'].splitlines()[0] == 'Thank you for your order.'
    refused(client, pickup + '/send', dict(preview=view['preview'], address=TO), 'MAIL_OFF', status=403)
    assert not box and not rows(db_cursor)


def test_one_click_sends_once_and_the_marker_stays_home(pickup, client, catalog, db_cursor, box, monkeypatch):
    monkeypatch.setenv(SWITCH, '1')
    view = get(client, pickup)
    body = dict(preview=view['preview'], address=TO)
    assert write(client, pickup + '/send', body)['delivery'] == 'sent'
    assert len(box) == 1
    envelope, key = box[0]
    assert set(envelope) == {'from', 'to', 'reply_to', 'subject', 'text'}
    assert envelope['reply_to'] == 'desk@example.invalid' and envelope['to'] == TO
    assert envelope['subject'] == view['subject'] and envelope['text'] == view['text']
    assert key == 'order-pickup-' + view['preview']
    text = envelope['text']
    assert view['order'] in text and 'Your PO: PO-' + catalog['suffix'] in text
    assert 'Granola' in text and 'cases' in text and 'reply to this email to arrange the pickup' in text
    for private in ('Pallet Charge', 'Confidential', 'Sample phone', '$', '30', 'stock', 'unit_price', 'lot', 'Lot',
                    'River Market', '2027-05-14'):
        # The expected order number includes the date and can contain the price
        # digits on the 30th. The random PO suffix can also contain them.
        assert private not in str(envelope).replace(view['order'], '').replace(catalog['suffix'], ''), private
    stored = rows(db_cursor)
    assert len(stored) == 1 and stored[0]['status'] == 'sent'
    assert stored[0]['envelope'] == {**envelope, 'kind': 'pickup'}
    # Second click: refused until a named person confirms a second copy.
    refused(client, pickup + '/send', body, 'MAIL_CHANGED')
    again = get(client, pickup, SECOND)
    assert again['already_sent'] and again['history'][0]['actor_name'] == 'Luz' and again['history'][0]['address'] == TO
    refused(client, pickup + '/send', dict(body, preview=again['preview']), 'MAIL_SENT', SECOND)
    assert len(box) == 1
    write(client, pickup + '/send', dict(body, preview=again['preview'], confirm_resend=True), SECOND)
    assert len(box) == 2


def test_the_provider_never_receives_the_kind_marker(monkeypatch):
    calls = []

    class Answer:
        is_success = True
        status_code = 200

        def json(self):
            return {'id': 'sample'}

    def post(url, **kwargs):
        calls.append(kwargs)
        return Answer()
    monkeypatch.setenv('RESEND_API_KEY', 'test-only')
    monkeypatch.setattr(mail.httpx, 'post', post)
    envelope = {'from': 'a@example.invalid', 'to': TO, 'reply_to': 'b@example.invalid', 'subject': 's',
                'text': 't', 'kind': 'pickup'}
    assert REAL_DELIVER(envelope, 'order-pickup-abc') == ('sent', 'sample')
    assert calls[0]['json'] == {'from': 'a@example.invalid', 'to': [TO], 'reply_to': 'b@example.invalid',
                                'subject': 's', 'text': 't'}
    assert calls[0]['headers']['Idempotency-Key'] == 'order-pickup-abc'


def test_not_ready_is_refused_with_the_reason(ordered, client, db_cursor, box, monkeypatch):
    monkeypatch.setenv(SWITCH, '1')
    path = ordered.replace('/order-confirmations/', '/order-pickup-emails/')
    view = get(client, path)
    assert not view['ready'] and view['blocked'] == 'not_ready' and not view['text'] and not view['subject']
    assert 'Ready' in view['blocked_message'] and 'listo' in view['blocked_message_es']
    detail = refused(client, path + '/send', dict(preview=view['preview'], address=TO), 'MAIL_NOT_READY')
    assert detail['message'] == view['blocked_message'] and detail['message_es'] == view['blocked_message_es']
    # A tick that was taken back counts as not Ready.
    db_cursor.execute("""INSERT INTO sales_order_flags(so_number,ready) SELECT order_number,false
                         FROM sales_orders WHERE id=%s""", (int(path.split('/')[-1]),))
    assert get(client, path)['blocked'] == 'not_ready'
    assert not box and not rows(db_cursor)


@pytest.mark.parametrize('change,why', [
    ("UPDATE sales_orders SET state='cancelled',state_reason='customer_cancelled',status='cancelled'", 'cancelled'),
    ("UPDATE sales_orders SET state='closed',state_reason='short_closed'", 'closed'),
    ("UPDATE sales_order_lines SET line_status='cancelled'", 'no_products'),
    ("UPDATE sales_order_lines SET quantity_shipped_lb=quantity_lb", 'nothing_left'),
])
def test_cancelled_closed_empty_or_shipped_orders_are_refused(pickup, client, db_cursor, box, monkeypatch, change, why):
    monkeypatch.setenv(SWITCH, '1')
    old = get(client, pickup)
    key = 'id' if 'sales_orders ' in change else 'sales_order_id'
    db_cursor.execute(change + f' WHERE {key}=%s', (int(pickup.split('/')[-1]),))
    view = get(client, pickup)
    assert view['blocked'] == why and not view['ready'] and not view['text']
    for preview in (old['preview'], view['preview']):
        refused(client, pickup + '/send', dict(preview=preview, address=TO), 'MAIL_NOT_READY')
    assert not box and not rows(db_cursor)


def test_a_changed_order_needs_a_fresh_review(pickup, client, catalog, db_cursor, box, monkeypatch):
    monkeypatch.setenv(SWITCH, '1')
    old = get(client, pickup)
    db_cursor.execute('UPDATE sales_orders SET customer_po=%s WHERE id=%s', ('PO-CHANGED', int(pickup.split('/')[-1])))
    refused(client, pickup + '/send', dict(preview=old['preview'], address=TO), 'MAIL_CHANGED')
    # The recorded customer address wins over a typed one.
    db_cursor.execute('UPDATE customers SET email=%s WHERE id=%s', (TO, catalog['customer']))
    view = get(client, pickup)
    assert 'Your PO: PO-CHANGED' in view['text'] and view['address'] == TO
    refused(client, pickup + '/send', dict(preview=view['preview'], address='other@example.invalid'),
            'MAIL_ADDRESS', status=422)
    refused(client, pickup + '/send', dict(preview=old['preview'], address=TO), 'MAIL_CHANGED')
    assert not box and not rows(db_cursor)
    write(client, pickup + '/send', dict(preview=view['preview'], address=TO))
    assert len(box) == 1


def test_no_po_line_without_a_po(pickup, client, db_cursor):
    db_cursor.execute('UPDATE sales_orders SET customer_po=NULL WHERE id=%s', (int(pickup.split('/')[-1]),))
    assert 'PO' not in get(client, pickup)['text']


def test_uncertain_result_blocks_until_the_owner_checks(pickup, client, db_cursor, box, monkeypatch):
    monkeypatch.setenv(SWITCH, '1')

    def lost(*args):
        box.append(args)
        raise TimeoutError()
    monkeypatch.setattr(mail, 'deliver', lost)
    assert write(client, pickup + '/send', body_for(client, pickup))['delivery'] == 'unknown'
    view = get(client, pickup, OWNER)
    assert view['uncertain'] and not view['already_sent'] and view['can_check']
    refused(client, pickup + '/send', dict(preview=view['preview'], address=TO, confirm_resend=True),
            'MAIL_UNKNOWN', OWNER)
    check = dict(attempt=view['history'][0]['id'], arrived=False)
    for person in (OFFICE, SECOND, FLOOR):
        write(client, pickup + '/check', check, person, 403)
    # The confirmation's check never decides a pickup attempt.
    refused(client, pickup.replace('/order-pickup-emails/', '/order-confirmations/') + '/check', check,
            'MAIL_RECHECK', OWNER)
    write(client, pickup + '/check', check, OWNER)
    refused(client, pickup + '/check', dict(check, arrived=True), 'MAIL_RECHECK', OWNER)
    view = get(client, pickup, OWNER)
    assert not view['uncertain'] and not view['already_sent']
    assert view['history'][0]['delivery_check']['name'] == 'Michael'
    assert len(box) == 1  # Checking never sends.
    stored = rows(db_cursor)
    assert stored[0]['envelope']['kind'] == 'pickup' and stored[0]['status'] == 'unknown'


def test_the_two_emails_do_not_block_or_mark_each_other(pickup, ordered, client, db_cursor, box, monkeypatch):
    monkeypatch.setenv(SWITCH, '1')
    first, ready = get(client, ordered), get(client, pickup)
    assert first['preview'] != ready['preview'] and first['kind'] == 'confirmation' and first['blocked'] is None
    assert first['subject'].startswith('Order confirmation ') and 'Date wanted' in first['text']
    # A sent confirmation leaves the pickup email unsent and sendable.
    write(client, ordered + '/send', dict(preview=first['preview'], address=TO))
    after = get(client, pickup)
    assert not after['already_sent'] and not after['uncertain'] and not after['history']
    assert after['preview'] == ready['preview']
    write(client, pickup + '/send', dict(preview=after['preview'], address=TO))
    assert [key.split('-')[1] for _, key in box] == ['confirmation', 'pickup']
    assert box[0][1].split('-')[-1] != box[1][1].split('-')[-1]
    stored = rows(db_cursor)
    assert 'kind' not in stored[0]['envelope'] and stored[1]['envelope']['kind'] == 'pickup'
    for path in (ordered, pickup):
        view = get(client, path)
        assert view['already_sent'] and len(view['history']) == 1


def test_an_uncertain_pickup_email_does_not_block_the_confirmation(pickup, ordered, client, box, monkeypatch):
    monkeypatch.setenv(SWITCH, '1')

    def lost(*args):
        raise TimeoutError()
    monkeypatch.setattr(mail, 'deliver', lost)
    assert write(client, pickup + '/send', body_for(client, pickup))['delivery'] == 'unknown'
    monkeypatch.setattr(mail, 'deliver', lambda envelope, key: box.append((envelope, key)) or ('sent', 'sample'))
    view = get(client, ordered)
    assert not view['uncertain'] and not view['already_sent'] and not view['history']
    assert write(client, ordered + '/send', dict(preview=view['preview'], address=TO))['delivery'] == 'sent'
    assert get(client, pickup)['uncertain'] and not get(client, pickup)['already_sent']
    refused(client, pickup + '/send', body_for(client, pickup), 'MAIL_UNKNOWN')


def test_who_may_review_and_send_equals_the_confirmation(pickup, ordered, client, box, monkeypatch):
    monkeypatch.setenv(SWITCH, '1')
    for person in (OFFICE, SECOND, OWNER, FLOOR):
        allowed = [client.get(path, headers=person).status_code for path in (ordered, pickup)]
        assert allowed[0] == allowed[1]
        body = dict(preview='0' * 64, address=TO)
        sends = [client.post(path + '/send', json=body, headers=person).status_code for path in (ordered, pickup)]
        assert sends[0] == sends[1]
    assert client.get(pickup, headers=FLOOR).status_code == 403
    assert client.post(pickup + '/send', json=body, headers=FLOOR).status_code == 403
    assert client.get(pickup).status_code in (401, 403)
    for person in (SECOND, OWNER):
        write(client, pickup + '/send', body_for(client, pickup, person, confirm_resend=True), person)
    assert len(box) == 2


# ---- Only what is still to pick up (owner, issue 395, choice 2b) ----

@pytest.fixture
def stocked(client, db_cursor, shipping, actors):
    """A Ready order with stock to ship: 2 cases of Granola (50 lb) and 100 lb of bulk coconut."""
    key = actors['owner']['key']
    p = shipping['products']
    body = create_body(shipping, requested_ship_date='2027-05-14', lines=[
        {'product_id': p['food'], 'quantity': 2, 'unit': 'cases', 'unit_price': 30, 'amount': 60},
        {'product_id': p['bulk'], 'quantity': 100, 'unit': 'lb', 'unit_price': 2, 'amount': 200}])
    r = client.post('/sales/orders/prepare', json=body, headers=headers(key))
    assert r.status_code == 200, r.text
    r = commit(client, r.json(), key, acknowledged_warnings=[w['code'] for w in r.json()['warnings'] if w.get('requires_ack')])
    assert r.status_code == 200, r.text
    order_id = r.json()['order_id']
    db_cursor.execute("""INSERT INTO sales_order_flags(so_number,ready,ready_at)
                         SELECT order_number,true,now() FROM sales_orders WHERE id=%s""", (order_id,))
    food, bulk = line_rows(db_cursor, order_id)
    return dict(id=order_id, path='/order-pickup-emails/' + str(order_id), key=key, food=food, bulk=bulk,
                shipping=shipping, confirmation='/order-confirmations/' + str(order_id))


def ship(client, order, lb):
    r = client.post(f"/sales/orders/{order['id']}/ship/prepare", headers=headers(order['key']),
                    json=ship_body(order['shipping'], lines=[{'line_id': order['food']['id'], 'quantity_lb': lb}]))
    assert r.status_code == 200, r.text
    done = commit(client, r.json(), order['key'],
                  acknowledged_warnings=[w['code'] for w in r.json()['warnings'] if w.get('requires_ack')])
    assert done.status_code == 200, done.text


def product_lines(view):
    return [line for line in view['text'].splitlines() if line.startswith('- ')]


PART = 'Part of this order was already picked up. Still to pick up:'


def test_an_unshipped_order_keeps_the_text_as_it_was(stocked, client):
    view = get(client, stocked['path'])
    assert PART not in view['text']
    lines = product_lines(view)
    assert len(lines) == 2 and lines[0].endswith(' — 2 cases') and lines[1].endswith(' — 100 lb')
    number = view['order']
    assert view['text'] == '\n'.join([
        'Thank you for your order.', '', 'Order ' + number + ' is ready for pickup.',
        'Your PO: PO-' + stocked['shipping']['suffix'], '', *lines, '',
        'Please reply to this email to arrange the pickup.', 'Thank you.'])


def test_a_partly_shipped_order_lists_only_the_rest(stocked, client, db_cursor):
    confirmation = get(client, stocked['confirmation'])
    ship(client, stocked, 25)  # one of the two cases
    view = get(client, stocked['path'])
    lines = product_lines(view)
    assert len(lines) == 2 and lines[0].endswith(' — 1 cases') and lines[1].endswith(' — 100 lb')
    text = view['text'].splitlines()
    assert text[text.index(lines[0]) - 1] == PART and text[text.index(PART) - 1] == ''
    # Not a whole number of cases left: say pounds.
    ship(client, stocked, 10)
    lines = product_lines(get(client, stocked['path']))
    assert lines[0].endswith(' — 15 lb') and 'Granola' in lines[0]
    # The confirmation still shows the order as written, byte for byte.
    after = get(client, stocked['confirmation'])
    assert (after['subject'], after['text'], after['preview']) == (
        confirmation['subject'], confirmation['text'], confirmation['preview'])
    assert ' — 2 cases' in after['text'] and PART not in after['text']


def test_a_fully_shipped_product_is_left_out(stocked, client, db_cursor):
    ship(client, stocked, 50)
    view = get(client, stocked['path'])
    lines = product_lines(view)
    assert len(lines) == 1 and 'coconut' in lines[0] and lines[0].endswith(' — 100 lb')
    assert 'Granola' not in view['text'] and PART in view['text'] and view['ready']
    # A line from before shipments were linked only has its counter.
    db_cursor.execute('UPDATE sales_order_lines SET quantity_shipped_lb=40 WHERE id=%s', (stocked['bulk']['id'],))
    assert product_lines(get(client, stocked['path'])) == [lines[0].replace('100 lb', '60 lb')]
    db_cursor.execute('UPDATE sales_order_lines SET quantity_shipped_lb=100 WHERE id=%s', (stocked['bulk']['id'],))
    view = get(client, stocked['path'])
    assert view['blocked'] == 'nothing_left' and not view['text']


def test_a_voided_shipment_counts_back(stocked, client, db_cursor):
    before = get(client, stocked['path'])
    ship(client, stocked, 25)
    assert get(client, stocked['path'])['text'] != before['text']
    db_cursor.execute('SELECT transaction_id FROM sales_order_shipments WHERE sales_order_line_id=%s', (stocked['food']['id'],))
    void = client.post(f"/void/{db_cursor.fetchone()['transaction_id']}", json={'reason': 'TEST wrong truck'},
                       headers=headers(stocked['key']))
    assert void.status_code == 200, void.text
    after = get(client, stocked['path'])
    assert after['text'] == before['text'] and PART not in after['text']


def test_a_shipment_between_review_and_send_needs_a_fresh_review(stocked, client, db_cursor, box, monkeypatch):
    monkeypatch.setenv(SWITCH, '1')
    old = get(client, stocked['path'])
    ship(client, stocked, 25)
    refused(client, stocked['path'] + '/send', dict(preview=old['preview'], address=TO), 'MAIL_CHANGED')
    assert not box and not rows(db_cursor)
    view = get(client, stocked['path'])
    assert view['preview'] != old['preview']
    write(client, stocked['path'] + '/send', dict(preview=view['preview'], address=TO))
    assert len(box) == 1 and PART in box[0][0]['text'] and ' — 1 cases' in box[0][0]['text']
