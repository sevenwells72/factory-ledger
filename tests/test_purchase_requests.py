"""Purchase requests (migration 114, purchase_requests.py), LOCAL test database only.

Owner decisions 2026-12-03 to 2026-12-15: Arturo enters them; Luz orders routine
items and Michael major ones such as coconut; a notice right away; a warning (not
a refusal) when the item already has an open request or an order on the way;
"ordered" once placed, closed at the first delivery while the order stays open;
an 8 AM weekday reminder while not ordered; only Arturo, Luz and Michael see them.
"""
from datetime import date, datetime, timedelta
from pathlib import Path

import pytest

import permissions
import purchase_requests
from tests.test_actor_attribution import client, actors  # noqa: F401  (fixtures)
from tests.test_trusted_browsers import migrated, people  # noqa: F401
from tests.test_write_tickets import headers, seed
from tests.test_receive_po_matching import on, order, receive, storage, upload  # noqa: F401
import receive_matching

ROOT = Path(__file__).resolve().parents[1]
MIGRATION = ROOT / 'migrations/114_purchase_requests.sql'
DOWN = ROOT / 'migrations/down/114_purchase_requests_down.sql'


@pytest.fixture
def pr(db_cursor, on):
    db_cursor.execute(MIGRATION.read_text())
    return on


@pytest.fixture
def item(db_cursor):
    return seed(db_cursor)


def named(name):
    return {'X-FL-Person': name}


def as_(actors, who):
    return headers(actors[{'arturo': 'floor', 'luz': 'office', 'michael': 'owner'}[who]]['key'])


def ask(client, item, who=None, **extra):
    body = {'product_id': item['product_id'], 'qty': 100, 'note': 'Running low'} | extra
    return client.post('/purchase-requests', json=body, headers=who or named('Arturo'))


def notices(cur, kind):
    cur.execute('SELECT * FROM notices WHERE kind=%s ORDER BY id', (kind,))
    return cur.fetchall()


def error(response, status, code):
    assert response.status_code == status, response.text
    assert response.json()['detail']['error_code'] == code, response.text


# ---------------------------------------------------------------------------
# Migration
# ---------------------------------------------------------------------------
def test_migration_needs_109_and_111_reruns_and_down_refuses_once_used(db_cursor, people, item, client):
    db_cursor.execute('SAVEPOINT s')
    with pytest.raises(Exception, match='needs migration 109'):
        db_cursor.execute(MIGRATION.read_text())
    db_cursor.execute('ROLLBACK TO SAVEPOINT s')
    db_cursor.execute((ROOT / 'migrations/109_person_notices.sql').read_text())
    db_cursor.execute('SAVEPOINT s2')
    with pytest.raises(Exception, match='needs migration 111'):
        db_cursor.execute(MIGRATION.read_text())
    db_cursor.execute('ROLLBACK TO SAVEPOINT s2')
    db_cursor.execute((ROOT / 'migrations/111_receive_po_matching.sql').read_text())
    db_cursor.execute(MIGRATION.read_text())
    db_cursor.execute(MIGRATION.read_text())            # rerun is a no-op
    db_cursor.execute(DOWN.read_text())                 # nothing recorded yet: comes off
    db_cursor.execute(DOWN.read_text())                 # and a second run is a no-op
    db_cursor.execute("SELECT 1 FROM migration_markers WHERE name='114_purchase_requests'")
    assert db_cursor.fetchone() is None
    db_cursor.execute(MIGRATION.read_text())
    assert ask(client, item).status_code == 201
    db_cursor.execute('SAVEPOINT s3')
    with pytest.raises(Exception, match='purchase requests on record'):
        db_cursor.execute(DOWN.read_text())
    db_cursor.execute('ROLLBACK TO SAVEPOINT s3')


def test_before_114_the_routes_are_off_and_the_old_list_works(client, db_cursor, on, item):
    r = client.get('/purchase-requests', headers=named('Arturo'))
    assert r.status_code == 200 and r.json()['available'] is False
    error(ask(client, item), 409, 'PURCHASE_REQUESTS_UNAVAILABLE')
    r = client.post('/supply-requests', json={'product_id': item['product_id'], 'requested_by': 'Arturo'},
                    headers=named('Arturo'))
    assert r.status_code == 201, r.text
    assert client.get('/supply-requests', headers=named('Miriam')).status_code == 200


# ---------------------------------------------------------------------------
# Entering
# ---------------------------------------------------------------------------
def test_arturo_enters_a_request_and_luz_is_told_right_away(client, db_cursor, pr, item):
    r = ask(client, item)
    assert r.status_code == 201, r.text
    got = r.json()['purchase_request']
    assert (got['requested_by'], got['orderer'], got['status'], got['state']) == \
        (client.get('/purchase-requests', headers=named('Luz')).json()['purchase_requests'][0]['requested_by'],
         'Luz', 'open', 'open')
    db_cursor.execute('SELECT requested_by, requested_by_actor_id FROM supply_requests WHERE id=%s', (got['id'],))
    row = db_cursor.fetchone()
    assert row['requested_by'] == 'Arturo' and row['requested_by_actor_id'] == pr['arturo']
    (notice,) = notices(db_cursor, 'purchase_request')
    assert notice['recipient_actor_id'] == pr['luz'] and notice['link'] == f'purchase-requests.html#request-{got["id"]}'
    assert 'Arturo asked for' in notice['body'] and 'Running low' in notice['body']
    assert notice['body_es'] and notice['subject'].startswith('Purchase request: ')
    db_cursor.execute("SELECT count(*) AS n FROM actor_write_audit WHERE target_table='supply_requests'")
    assert db_cursor.fetchone()['n'] >= 1


def test_coconut_goes_to_michael_and_arturo_may_pick_the_other_orderer(client, db_cursor, pr, item):
    db_cursor.execute("UPDATE products SET name = 'Coconut Fancy ' || odoo_code WHERE id=%s", (item['product_id'],))
    got = ask(client, item).json()['purchase_request']
    assert got['orderer'] == 'Michael'
    assert notices(db_cursor, 'purchase_request')[-1]['recipient_actor_id'] == pr['michael']
    r = client.post('/purchase-requests', json={'item_text': '  Nitrile   gloves ', 'orderer': 'Michael'},
                    headers=named('Arturo'))
    assert r.status_code == 201, r.text
    assert (r.json()['purchase_request']['display_name'], r.json()['purchase_request']['orderer']) == \
        ('Nitrile gloves', 'Michael')


@pytest.mark.parametrize('who', ['Luz', 'Miriam'])
def test_only_arturo_or_michael_enter_requests(client, pr, item, who):
    error(ask(client, item, named(who)), 403, 'ARTURO_ENTERS_PURCHASE_REQUESTS' if who == 'Luz'
          else 'PURCHASE_REQUESTS_NAMED_ONLY')
    assert ask(client, item, named('Michael')).status_code == 201


def test_shared_keys_are_refused(client, pr, item):
    import main
    r = client.get('/purchase-requests', headers={'X-API-Key': main.DASHBOARD_API_KEY})
    assert r.status_code == 403, r.text
    assert client.get('/purchase-requests').status_code in (401, 403)
    ask(client, item)
    old = client.get('/supply-requests', headers={'X-API-Key': main.DASHBOARD_API_KEY})
    assert old.status_code == 200 and old.json()['supply_requests'] == [] and old.json()['hidden'] is True
    assert old.json()['moved_to'] == 'purchase-requests.html'


def test_an_item_is_required_and_quantity_must_be_positive(client, pr, item):
    error(client.post('/purchase-requests', json={}, headers=named('Arturo')), 422, 'PURCHASE_REQUEST_ITEM_REQUIRED')
    error(client.post('/purchase-requests', json={'product_id': item['product_id'], 'item_text': 'x'},
                      headers=named('Arturo')), 422, 'PURCHASE_REQUEST_ITEM_REQUIRED')
    assert ask(client, item, qty=0).status_code == 422
    error(client.post('/purchase-requests', json={'product_id': 999999999}, headers=named('Arturo')), 404,
          'PRODUCT_NOT_FOUND')


def test_a_second_request_warns_shows_the_first_and_order_and_can_still_be_added(client, db_cursor, pr, item):
    first = ask(client, item).json()['purchase_request']
    er = order(db_cursor, item, 'PO-77', qty=500)
    r = ask(client, item, note='Need more')
    error(r, 409, 'PURCHASE_REQUEST_ALREADY_ON_THE_WAY')
    detail = r.json()['detail']
    assert [x['id'] for x in detail['requests']] == [first['id']]
    assert [(o['id'], o['reference']) for o in detail['orders']] == [(er, 'PO-77')]
    assert len(notices(db_cursor, 'purchase_request')) == 1        # nothing saved, nobody told
    r = ask(client, item, note='Need more', confirm_duplicate=True)
    assert r.status_code == 201, r.text
    assert r.json()['purchase_request']['duplicate_ack'] == {'requests': [first['id']], 'orders': [er]}
    assert 'added this one anyway' in notices(db_cursor, 'purchase_request')[-1]['body']


def test_a_cancelled_request_does_not_warn(client, db_cursor, pr, item):
    first = ask(client, item).json()['purchase_request']
    assert client.post(f'/purchase-requests/{first["id"]}/cancel', json={'reason': 'Found a full pallet'},
                       headers=named('Luz')).status_code == 200
    assert ask(client, item).status_code == 201


# ---------------------------------------------------------------------------
# Who sees the list
# ---------------------------------------------------------------------------
@pytest.mark.parametrize('who,ok', [('Arturo', True), ('Luz', True), ('Michael', True), ('Miriam', False)])
def test_only_arturo_luz_and_michael_see_the_list(client, pr, item, who, ok):
    ask(client, item)
    r = client.get('/purchase-requests', headers=named(who))
    if ok:
        assert r.status_code == 200 and len(r.json()['purchase_requests']) == 1
    else:
        error(r, 403, 'PURCHASE_REQUESTS_NAMED_ONLY')
    old = client.get('/supply-requests', headers=named(who))
    assert old.status_code == 200
    assert (len(old.json()['supply_requests']) == 1) is ok
    assert old.json().get('hidden', False) is (not ok)


def test_the_page_gets_the_item_list_for_enterers_and_open_orders_for_orderers(client, db_cursor, pr, item):
    got = ask(client, item).json()['purchase_request']
    er = order(db_cursor, item, 'PO-610', qty=500)
    arturo = client.get('/purchase-requests', headers=named('Arturo')).json()
    assert arturo['can_enter'] and not arturo['can_order']
    assert item['product_id'] in [p['id'] for p in arturo['products']]
    assert 'open_orders' not in arturo['purchase_requests'][0]
    luz = client.get('/purchase-requests', headers=named('Luz')).json()
    assert luz['can_order'] and not luz['can_enter'] and luz['products'] == []
    (mine,) = [x for x in luz['purchase_requests'] if x['id'] == got['id']]
    assert [o['id'] for o in mine['open_orders']] == [er]
    assert mine['open_orders'][0]['reference'] == 'PO-610'


def test_named_keys_work_like_the_name_buttons(client, pr, item, actors):
    assert ask(client, item, as_(actors, 'arturo')).status_code == 201
    assert client.get('/purchase-requests', headers=as_(actors, 'luz')).status_code == 200


def test_the_old_supplies_writes_are_refused_once_114_is_on(client, db_cursor, pr, item):
    error(client.post('/supply-requests', json={'product_id': item['product_id'], 'requested_by': 'Arturo'},
                      headers=named('Arturo')), 409, 'USE_PURCHASE_REQUESTS')
    got = ask(client, item).json()['purchase_request']
    error(client.patch(f'/supply-requests/{got["id"]}', json={'status': 'done'}, headers=named('Luz')), 409,
          'USE_PURCHASE_REQUESTS')


# ---------------------------------------------------------------------------
# Ordered, closed at the first delivery, cancelled
# ---------------------------------------------------------------------------
def test_luz_marks_it_ordered_and_the_first_delivery_closes_it_while_the_order_stays_open(
        client, db_cursor, pr, item, actors):
    got = ask(client, item).json()['purchase_request']
    er = order(db_cursor, item, 'PO-500', qty=500)
    error(client.post(f'/purchase-requests/{got["id"]}/ordered', json={'expected_receipt_id': er},
                      headers=named('Arturo')), 403, 'LUZ_OR_MICHAEL_ONLY')
    r = client.post(f'/purchase-requests/{got["id"]}/ordered', json={'expected_receipt_id': er}, headers=named('Luz'))
    assert r.status_code == 200, r.text
    assert r.json()['purchase_request']['state'] == 'ordered'
    assert r.json()['purchase_request']['order']['reference'] == 'PO-500'
    error(client.post(f'/purchase-requests/{got["id"]}/ordered', json={'expected_receipt_id': er},
                      headers=named('Luz')), 409, 'PURCHASE_REQUEST_NOT_OPEN')
    _, result = receive(client, item | {'po_number': 'PO-500'}, actors['floor']['key'],
                        attachment_ids=[upload(client, actors['floor']['key'])['id']])
    listed = client.get('/purchase-requests?show=all', headers=named('Luz')).json()['purchase_requests']
    (mine,) = [x for x in listed if x['id'] == got['id']]
    assert mine['state'] == 'closed' and mine['closed_by_receipt'] == result['receipt_number']
    db_cursor.execute('SELECT status FROM expected_receipts WHERE id=%s', (er,))
    assert db_cursor.fetchone()['status'] == 'open'                 # 50 of 500 lb: the order stays open
    assert got['id'] not in [x['id'] for x in
                             client.get('/purchase-requests', headers=named('Luz')).json()['purchase_requests']]
    error(client.post(f'/purchase-requests/{got["id"]}/cancel', json={'reason': 'too late now'},
                      headers=named('Luz')), 409, 'PURCHASE_REQUEST_NOT_OPEN')


def test_a_voided_first_delivery_reopens_the_request_as_ordered(client, db_cursor, pr, item, actors):
    got = ask(client, item).json()['purchase_request']
    er = order(db_cursor, item, 'PO-V', qty=500)
    client.post(f'/purchase-requests/{got["id"]}/ordered', json={'expected_receipt_id': er}, headers=named('Michael'))
    _, result = receive(client, item | {'po_number': 'PO-V'}, actors['floor']['key'],
                        attachment_ids=[upload(client, actors['floor']['key'])['id']])
    r = client.post('/void/' + str(result['transaction_id']), json={'reason': 'TEST void'}, headers=headers())
    assert r.status_code == 200, r.text
    (mine,) = [x for x in client.get('/purchase-requests', headers=named('Luz')).json()['purchase_requests']
               if x['id'] == got['id']]
    assert mine['state'] == 'ordered'


def test_a_delivery_before_the_request_was_ordered_does_not_close_it(client, db_cursor, pr, item, actors):
    er = order(db_cursor, item, 'PO-EARLY', qty=500)
    receive(client, item | {'po_number': 'PO-EARLY'}, actors['floor']['key'],
            attachment_ids=[upload(client, actors['floor']['key'])['id']])
    got = ask(client, item, confirm_duplicate=True).json()['purchase_request']
    r = client.post(f'/purchase-requests/{got["id"]}/ordered', json={'expected_receipt_id': er}, headers=named('Luz'))
    assert r.json()['purchase_request']['state'] == 'ordered'


def test_a_late_link_closes_it_and_undoing_the_link_reopens_it(client, db_cursor, pr, item, actors):
    got = ask(client, item).json()['purchase_request']
    er = order(db_cursor, item, 'PO-LL', qty=500)
    client.post(f'/purchase-requests/{got["id"]}/ordered', json={'expected_receipt_id': er}, headers=named('Luz'))
    _, result = receive(client, item, actors['floor']['key'], no_order_match=True,
                        attachment_ids=[upload(client, actors['floor']['key'])['id']])
    state = lambda: [x for x in client.get('/purchase-requests?show=all', headers=named('Luz')).json()['purchase_requests']
                     if x['id'] == got['id']][0]['state']
    assert state() == 'ordered'
    link = client.post(f"/receive/{result['transaction_id']}/link", json={'expected_receipt_id': er},
                       headers=named('Luz')).json()
    assert state() == 'closed'
    client.post(f"/receive/links/{link['link_id']}/undo", json={'note': 'Wrong order after all'}, headers=named('Luz'))
    assert state() == 'ordered'


def test_ordered_needs_an_order_for_the_same_item_or_a_typed_note(client, db_cursor, pr, item):
    got = ask(client, item).json()['purchase_request']
    other = seed(db_cursor)
    wrong = order(db_cursor, other, 'PO-OTHER')
    error(client.post(f'/purchase-requests/{got["id"]}/ordered', json={'expected_receipt_id': wrong},
                      headers=named('Luz')), 422, 'ORDER_FOR_ANOTHER_ITEM')
    closed = order(db_cursor, item, 'PO-CL')
    db_cursor.execute("UPDATE expected_receipts SET status='closed' WHERE id=%s", (closed,))
    error(client.post(f'/purchase-requests/{got["id"]}/ordered', json={'expected_receipt_id': closed},
                      headers=named('Luz')), 409, 'EXPECTED_RECEIPT_NOT_OPEN')
    for note in (None, '', ' ok '):
        error(client.post(f'/purchase-requests/{got["id"]}/ordered', json={'note': note}, headers=named('Luz')),
              422, 'ORDER_OR_NOTE_REQUIRED')
    r = client.post(f'/purchase-requests/{got["id"]}/ordered', json={'note': ' Ordered by phone,  QB PO 1234 '},
                    headers=named('Luz'))
    assert r.status_code == 200, r.text
    assert (r.json()['purchase_request']['state'], r.json()['purchase_request']['ordered_note']) == \
        ('ordered', 'Ordered by phone, QB PO 1234')


def test_cancel_needs_luz_or_michael_and_a_typed_reason(client, db_cursor, pr, item):
    got = ask(client, item).json()['purchase_request']
    error(client.post(f'/purchase-requests/{got["id"]}/cancel', json={'reason': 'never mind'}, headers=named('Arturo')),
          403, 'LUZ_OR_MICHAEL_ONLY')
    error(client.post(f'/purchase-requests/{got["id"]}/cancel', json={'reason': ' no '}, headers=named('Luz')),
          422, 'CANCEL_REASON_REQUIRED')
    r = client.post(f'/purchase-requests/{got["id"]}/cancel', json={'reason': 'Found a full pallet'},
                    headers=named('Michael'))
    assert r.status_code == 200, r.text
    got = r.json()['purchase_request']
    assert (got['state'], got['cancel_reason'], got['cancelled_by']) == \
        ('cancelled', 'Found a full pallet', got['cancelled_by'])
    db_cursor.execute('SELECT cancelled_by_actor_id FROM supply_requests WHERE id=%s', (got['id'],))
    assert db_cursor.fetchone()['cancelled_by_actor_id'] == pr['michael']


# ---------------------------------------------------------------------------
# 8 AM reminder
# ---------------------------------------------------------------------------
def test_the_reminder_goes_every_weekday_to_the_orderer_until_ordered(client, db_cursor, pr, item):
    import person_notices
    got = ask(client, item).json()['purchase_request']
    today = datetime.now(permissions.PLANT_TIMEZONE).date()
    rules = [purchase_requests.RULE]
    assert person_notices.run_reminders(None, db_cursor, today, rules) == {'purchase_requests': 0}   # entered today
    db_cursor.execute("UPDATE supply_requests SET created_at = created_at - interval '2 days' WHERE id=%s", (got['id'],))
    assert person_notices.run_reminders(None, db_cursor, today, rules) == {'purchase_requests': 1}
    assert person_notices.run_reminders(None, db_cursor, today, rules) == {'purchase_requests': 0}   # once a day
    tomorrow = today + timedelta(days=1)
    assert person_notices.run_reminders(None, db_cursor, tomorrow, rules) == {'purchase_requests': 1}
    (first, second) = notices(db_cursor, 'purchase_request_reminder')
    assert first['recipient_actor_id'] == second['recipient_actor_id'] == pr['luz']
    assert 'not marked ordered yet' in first['body'] and first['body_es']
    client.post(f'/purchase-requests/{got["id"]}/ordered', json={'note': 'Ordered by phone'}, headers=named('Luz'))
    assert person_notices.run_reminders(None, db_cursor, tomorrow + timedelta(days=1), rules) == {'purchase_requests': 0}


def test_arturo_has_no_email_his_notices_stay_in_his_list(db_cursor, pr):
    import person_notices
    assert person_notices.emails_to(db_cursor, 'Arturo') is False


def test_the_reminder_script_runs_the_purchase_rule():
    text = (ROOT / 'scripts/notice_reminders.py').read_text()
    assert 'purchase_requests.RULE' in text
