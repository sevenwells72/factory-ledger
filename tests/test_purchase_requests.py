"""Purchase requests (migration 114, purchase_requests.py), LOCAL test database only.

Owner decisions: Arturo enters a request (floor workers tell him); Luz and Michael are told at once
for each new request, at any hour; an open request or an order on the way for the same item is shown
as a warning and the request can still be saved; a request shows "ordered" once its order is placed
and closes at the first delivery (the order stays open for the rest); while not ordered, a reminder
every weekday at 8 AM New York; only Arturo, Luz and Michael see the list (not Miriam); Arturo has
no email (2026-12-03, 2026-12-10, 2026-12-11, 2026-12-14, 2026-12-16).
"""
from datetime import date, timedelta
from pathlib import Path
from uuid import uuid4

import pytest

import main
import person_notices
import purchase_requests
from tests.test_actor_attribution import client, actors  # noqa: F401  (fixtures)
from tests.test_trusted_browsers import migrated, people  # noqa: F401
from tests.test_write_tickets import commit, error, headers, seed
from tests.test_receive_po_matching import order, receive, upload

pytestmark = pytest.mark.db
ROOT = Path(__file__).resolve().parents[1]
MIGRATION = ROOT / 'migrations/114_purchase_requests.sql'
DOWN = ROOT / 'migrations/down/114_purchase_requests_down.sql'
NOTICES = ROOT / 'migrations/109_person_notices.sql'
MATCHING = ROOT / 'migrations/111_receive_po_matching.sql'


def named(name):
    return {'X-FL-Person': name}


@pytest.fixture(autouse=True)
def storage(tmp_path, monkeypatch):
    monkeypatch.setenv('EVIDENCE_STORAGE_DIR', str(tmp_path / 'evidence'))


@pytest.fixture
def before(db_cursor, people):
    db_cursor.execute(NOTICES.read_text())
    db_cursor.execute(MATCHING.read_text())
    return people


@pytest.fixture
def on(db_cursor, before):
    db_cursor.execute(MIGRATION.read_text())
    return before


@pytest.fixture
def item(db_cursor):
    return seed(db_cursor)


def ask(client, item, who='Arturo', **extra):
    body = {'product_id': item['product_id'], 'client_request_id': uuid4().hex} | extra
    return client.post('/purchase-requests', json=body, headers=named(who))


def made(client, item, **extra):
    r = ask(client, item, **extra)
    assert r.status_code == 201, r.text
    return r.json()['request']


def listed(client, who='Luz', show='open'):
    r = client.get(f'/purchase-requests?show={show}', headers=named(who))
    assert r.status_code == 200, r.text
    return r.json()


def one(client, request_id, who='Luz'):
    [found] = [r for r in listed(client, who, 'all')['requests'] if r['id'] == request_id]
    return found


def notices(cur, kind=None):
    cur.execute('SELECT * FROM notices' + (' WHERE kind=%s' if kind else '') + ' ORDER BY id', (kind,) if kind else ())
    return cur.fetchall()


def age(cur, request_id, days=1):
    cur.execute("UPDATE supply_requests SET created_at = created_at - %s::interval WHERE id=%s", (f'{days} days', request_id))


def void(client, txn):
    p = client.post(f'/void/{txn}/prepare', json={'reason': 'data_entry_error', 'note': 'TEST void of a delivery'},
                    headers=headers())
    assert p.status_code == 200, p.text
    return commit(client, p.json(), None, acknowledged_warnings=[w['code'] for w in p.json().get('warnings', [])
                                                                 if w.get('requires_ack')])


# ---------------------------------------------------------------------------
# Migration
# ---------------------------------------------------------------------------
def test_migration_needs_109_and_111_and_reruns_cleanly(db_cursor, people):
    db_cursor.execute('SAVEPOINT before_114')
    with pytest.raises(Exception, match='needs migration 109'):
        db_cursor.execute(MIGRATION.read_text())
    db_cursor.execute('ROLLBACK TO SAVEPOINT before_114')
    db_cursor.execute(NOTICES.read_text())
    db_cursor.execute('SAVEPOINT before_114b')
    with pytest.raises(Exception, match='needs migration 111'):
        db_cursor.execute(MIGRATION.read_text())
    db_cursor.execute('ROLLBACK TO SAVEPOINT before_114b')
    db_cursor.execute(MATCHING.read_text())
    db_cursor.execute(MIGRATION.read_text())
    db_cursor.execute(MIGRATION.read_text())
    assert purchase_requests.active(db_cursor)
    db_cursor.execute("SELECT relrowsecurity FROM pg_class WHERE relname='supply_requests'")
    assert db_cursor.fetchone()['relrowsecurity'] is True
    db_cursor.execute("SELECT pg_get_constraintdef(oid) AS d FROM pg_constraint WHERE conname='actor_write_audit_target_table_check'")
    assert db_cursor.fetchone()['d'].count('supply_requests') == 1
    assert 'DROP' not in '\n'.join(l for l in MIGRATION.read_text().splitlines()
                                   if not l.strip().startswith('--') and not l.startswith('        '))


def test_older_supply_requests_are_kept_and_read_as_closed(client, db_cursor, before, item):
    db_cursor.execute("""INSERT INTO supply_requests(product_id, requested_by, status, done_at)
                         VALUES (%s, 'Floor (older queue)', 'done', clock_timestamp()) RETURNING id""", (item['product_id'],))
    old = db_cursor.fetchone()['id']
    db_cursor.execute(MIGRATION.read_text())
    found = one(client, old)
    assert found['status'] == 'closed' and found['requested_by'] == 'Floor (older queue)'


def test_down_refuses_once_a_request_exists_and_up_down_up_when_empty(client, db_cursor, on, item):
    db_cursor.execute(DOWN.read_text())
    assert not purchase_requests.active(db_cursor)
    db_cursor.execute(DOWN.read_text())                       # a second run is a no-op
    db_cursor.execute(MIGRATION.read_text())
    made(client, item)
    db_cursor.execute('SAVEPOINT down_114')
    with pytest.raises(Exception, match='purchase requests on record'):
        db_cursor.execute(DOWN.read_text())
    db_cursor.execute('ROLLBACK TO SAVEPOINT down_114')


# ---------------------------------------------------------------------------
# Switch and the older queue
# ---------------------------------------------------------------------------
def test_before_114_the_list_says_not_switched_on_and_the_older_queue_works(client, db_cursor, before, item):
    r = client.get('/purchase-requests', headers=named('Luz')).json()
    assert r['available'] is False and r['requests'] == []
    error(ask(client, item), 409, 'PURCHASE_REQUESTS_UNAVAILABLE')
    old = client.post('/supply-requests', json={'product_id': item['product_id'], 'requested_by': 'Floor'},
                      headers=headers())
    assert old.status_code == 201, old.text


def test_after_114_the_older_queue_reads_and_writes_nothing(client, db_cursor, on, item):
    made(client, item)
    for key in (headers(), headers(main.DASHBOARD_API_KEY), named('Miriam'), named('Luz')):
        old = client.get('/supply-requests?status=all', headers=key)
        assert old.status_code == 200, old.text
        assert old.json()['supply_requests'] == [] and old.json()['moved_to'] == 'purchase-requests.html'
    for r in (client.post('/supply-requests', json={'product_id': item['product_id'], 'requested_by': 'Floor'},
                          headers=headers()),
              client.patch('/supply-requests/1', json={'status': 'done'}, headers=headers())):
        error(r, 410, 'SUPPLY_REQUESTS_REPLACED')
    db_cursor.execute('SELECT count(*) AS n FROM supply_requests')
    assert db_cursor.fetchone()['n'] == 1


# ---------------------------------------------------------------------------
# Who sees and who enters
# ---------------------------------------------------------------------------
def test_only_arturo_luz_and_michael_see_the_list(client, db_cursor, on, item):
    made(client, item)
    for name in ('Arturo', 'Luz', 'Michael'):
        assert len(listed(client, name)['requests']) == 1
    error(client.get('/purchase-requests', headers=named('Miriam')), 403, 'PURCHASE_REQUESTS_ARTURO_LUZ_MICHAEL_ONLY')
    error(client.get(f'/purchase-requests/check?product_id={item["product_id"]}', headers=named('Miriam')), 403,
          'PURCHASE_REQUESTS_ARTURO_LUZ_MICHAEL_ONLY')
    assert client.get('/purchase-requests', headers=headers(main.DASHBOARD_API_KEY)).status_code == 403
    assert client.get('/purchase-requests').status_code in (401, 403)


def test_only_arturo_enters_a_request(client, db_cursor, on, item, actors):
    for name in ('Luz', 'Michael'):
        error(ask(client, item, name), 403, 'ARTURO_ENTERS_PURCHASE_REQUESTS')
    error(ask(client, item, 'Miriam'), 403, 'PURCHASE_REQUESTS_ARTURO_LUZ_MICHAEL_ONLY')
    r = made(client, item, qty=50, note='  Running low,   two bags left ')
    assert r['status'] == 'not_ordered' and r['qty'] == 50 and r['unit'] == 'lb'
    assert r['note'] == 'Running low, two bags left'
    db_cursor.execute("SELECT target_table, target_id FROM actor_write_audit WHERE target_table='supply_requests'")
    assert [(a['target_table'], a['target_id']) for a in db_cursor.fetchall()] == [('supply_requests', r['id'])]
    assert listed(client, 'Arturo')['can_enter'] is True and listed(client, 'Luz')['can_enter'] is False
    assert any(p['id'] == item['product_id'] for p in listed(client, 'Arturo')['products'])
    assert listed(client, 'Luz')['products'] == []


def test_a_request_names_an_active_item_that_can_be_bought(client, db_cursor, on, item):
    db_cursor.execute("UPDATE products SET active=false WHERE id=%s", (item['product_id'],))
    error(ask(client, item), 422, 'PURCHASE_ITEM_NOT_FOUND')
    db_cursor.execute("UPDATE products SET active=true, type='finished' WHERE id=%s", (item['product_id'],))
    error(ask(client, item), 422, 'PURCHASE_ITEM_NOT_FOUND')


# ---------------------------------------------------------------------------
# Notices
# ---------------------------------------------------------------------------
def test_each_new_request_tells_luz_and_michael_at_once(client, db_cursor, on, item):
    r = ask(client, item, qty=25, note='For Thursday')
    assert r.json()['notified'] == ['Luz', 'Michael']
    rows = notices(db_cursor, 'purchase_request')
    assert sorted(n['recipient_name'] for n in rows) == ['Luz', 'Michael']
    assert {n['email_status'] for n in rows} == {'pending'}           # both have email; sent right away
    request_id = r.json()['request']['id']
    for n in rows:
        assert n['link'] == f'purchase-requests.html?id={request_id}'
        assert 'Arturo asked to buy' in n['body'] and '(25 lb)' in n['body'] and 'For Thursday' in n['body']
        assert n['subject_es'].startswith('Solicitud de compra:')
    assert notices(db_cursor) == rows                                  # nothing for Arturo or Miriam


def test_the_same_form_sent_twice_saves_one_request_and_one_notice(client, db_cursor, on, item):
    key = uuid4().hex
    first = ask(client, item, client_request_id=key)
    again = ask(client, item, client_request_id=key)
    assert first.status_code == 201 and again.status_code == 201
    assert again.json()['replayed'] is True and again.json()['request']['id'] == first.json()['request']['id']
    assert len(listed(client)['requests']) == 1 and len(notices(db_cursor, 'purchase_request')) == 2


# ---------------------------------------------------------------------------
# Warning: open request or order on the way
# ---------------------------------------------------------------------------
def test_an_open_request_is_shown_and_arturo_can_still_add_his(client, db_cursor, on, item):
    first = made(client, item)
    r = ask(client, item)
    error(r, 409, 'PURCHASE_REQUEST_EXISTS')
    assert [x['id'] for x in r.json()['detail']['existing']['open_requests']] == [first['id']]
    assert len(listed(client)['requests']) == 1                        # nothing saved
    second = ask(client, item, acknowledged_existing=True)
    assert second.status_code == 201, second.text
    luz = [n for n in notices(db_cursor, 'purchase_request') if n['recipient_name'] == 'Luz'][-1]
    assert f"Already open: request #{first['id']}" in luz['body']


def test_an_order_on_the_way_is_shown_too(client, db_cursor, on, item):
    er = order(db_cursor, item, reference='PO-4410', qty=100)
    check = client.get(f'/purchase-requests/check?product_id={item["product_id"]}', headers=named('Arturo')).json()
    assert [o['id'] for o in check['orders_on_the_way']] == [er] and check['orders_on_the_way'][0]['remaining'] == 100
    r = ask(client, item)
    error(r, 409, 'PURCHASE_REQUEST_EXISTS')
    saved = made(client, item, acknowledged_existing=True)
    assert saved['status'] == 'not_ordered'                            # an earlier order does not count by itself
    luz = [n for n in notices(db_cursor, 'purchase_request') if n['recipient_name'] == 'Luz'][-1]
    assert 'On the way: PO PO-4410' in luz['body']


# ---------------------------------------------------------------------------
# Ordered and closed
# ---------------------------------------------------------------------------
def test_an_order_placed_after_the_request_shows_it_ordered(client, db_cursor, on, item):
    r = made(client, item)
    er = order(db_cursor, item, reference='PO-1', qty=50)
    found = one(client, r['id'])
    assert found['status'] == 'ordered' and found['order']['id'] == er and found['order']['how'] == 'placed'
    db_cursor.execute("UPDATE expected_receipts SET status='cancelled' WHERE id=%s", (er,))
    assert one(client, r['id'])['status'] == 'not_ordered'            # a cancelled order does not count


def test_an_order_placed_through_the_api_shows_it_ordered(client, db_cursor, on, item):
    r = made(client, item)
    db_cursor.execute('SELECT name FROM suppliers WHERE id=%s', (item['supplier_id'],))
    supplier = db_cursor.fetchone()['name']
    created = client.post('/expected-receipts', json={'product_id': item['product_id'], 'supplier_name': supplier,
                                                      'expected_qty': 40}, headers=headers())
    assert created.status_code == 201, created.text
    assert one(client, r['id'])['status'] == 'ordered'


def test_luz_links_a_request_to_an_order_already_on_the_way_and_can_undo_it(client, db_cursor, on, item):
    er = order(db_cursor, item, reference='PO-7', qty=80)
    r = made(client, item, acknowledged_existing=True)
    for name, code in (('Arturo', 'LUZ_OR_MICHAEL_ONLY'), ('Miriam', 'PURCHASE_REQUESTS_ARTURO_LUZ_MICHAEL_ONLY')):
        error(client.post(f"/purchase-requests/{r['id']}/link", json={'order_id': er}, headers=named(name)), 403, code)
    other = seed(db_cursor)
    wrong = order(db_cursor, other, reference='PO-8')
    error(client.post(f"/purchase-requests/{r['id']}/link", json={'order_id': wrong}, headers=named('Luz')),
          422, 'ORDER_PRODUCT_MISMATCH')
    linked = client.post(f"/purchase-requests/{r['id']}/link", json={'order_id': er, 'note': 'Covered by PO-7'},
                         headers=named('Luz'))
    assert linked.status_code == 200, linked.text
    got = linked.json()['request']
    assert got['status'] == 'ordered' and got['order']['how'] == 'linked' and got['order']['linked_by']
    error(client.post(f"/purchase-requests/{r['id']}/unlink", json={'note': 'no'}, headers=named('Luz')),
          422, 'UNLINK_REASON_REQUIRED')
    undone = client.post(f"/purchase-requests/{r['id']}/unlink", json={'note': 'Wrong order, PO-7 is for March'},
                         headers=named('Michael'))
    assert undone.status_code == 200 and undone.json()['request']['status'] == 'not_ordered'
    assert 'Wrong order, PO-7 is for March' in undone.json()['request']['note']


def test_the_first_delivery_closes_the_request_and_the_order_stays_open(client, db_cursor, on, item, actors):
    r = made(client, item)
    er = order(db_cursor, item, reference='PO-55', qty=100)
    photo = upload(client, actors['floor']['key'])
    _, done = receive(client, item | {'cases': 1, 'case_size_lb': 25.0, 'po_number': 'po 55',
                                      'attachment_ids': [photo['id']]}, actors['floor']['key'])
    found = one(client, r['id'])
    assert found['status'] == 'closed' and found['delivery']['transaction_id'] == done['transaction_id']
    db_cursor.execute('SELECT status FROM expected_receipts WHERE id=%s', (er,))
    assert db_cursor.fetchone()['status'] == 'open'                    # 25 of 100 lb: the order stays open
    assert all(x['id'] != r['id'] for x in listed(client)['requests'])   # no longer on the open list
    assert void(client, done['transaction_id']).status_code == 200
    assert one(client, r['id'])['status'] == 'ordered'                 # a voided delivery puts it back


def test_a_delivery_before_the_request_does_not_close_it(client, db_cursor, on, item, actors):
    er = order(db_cursor, item, reference='PO-56', qty=100)
    photo = upload(client, actors['floor']['key'])
    receive(client, item | {'cases': 1, 'case_size_lb': 25.0, 'order_id': er, 'attachment_ids': [photo['id']]},
            actors['floor']['key'])
    r = made(client, item, acknowledged_existing=True)
    linked = client.post(f"/purchase-requests/{r['id']}/link", json={'order_id': er}, headers=named('Luz'))
    assert linked.json()['request']['status'] == 'ordered'


# ---------------------------------------------------------------------------
# Cancel
# ---------------------------------------------------------------------------
def test_cancel_rules(client, db_cursor, on, item):
    mine = made(client, item)
    error(client.post(f"/purchase-requests/{mine['id']}/cancel", json={'note': 'oops'}, headers=named('Arturo')),
          422, 'CANCEL_REASON_REQUIRED')
    ok = client.post(f"/purchase-requests/{mine['id']}/cancel", json={'note': 'Found two more bags'}, headers=named('Arturo'))
    assert ok.status_code == 200 and ok.json()['request']['status'] == 'cancelled'
    assert ok.json()['request']['cancelled']['reason'] == 'Found two more bags'
    error(client.post(f"/purchase-requests/{mine['id']}/cancel", json={'note': 'Again please'}, headers=named('Luz')),
          409, 'PURCHASE_REQUEST_FINISHED')
    ordered = made(client, item)
    order(db_cursor, item, reference='PO-9')
    error(client.post(f"/purchase-requests/{ordered['id']}/cancel", json={'note': 'Not needed now'}, headers=named('Arturo')),
          403, 'CANCEL_NOT_ALLOWED')
    by_luz = client.post(f"/purchase-requests/{ordered['id']}/cancel", json={'note': 'Not needed now'}, headers=named('Luz'))
    assert by_luz.status_code == 200 and by_luz.json()['request']['status'] == 'cancelled'
    assert listed(client)['requests'] == [] and len(listed(client, show='all')['requests']) == 2


# ---------------------------------------------------------------------------
# 8 AM reminder
# ---------------------------------------------------------------------------
def test_reminder_goes_to_luz_and_michael_each_weekday_while_not_ordered(client, db_cursor, on, item):
    today = main.get_plant_now().date()
    old = made(client, item)
    age(db_cursor, old['id'], 1)
    fresh = made(client, item, acknowledged_existing=True)              # entered today: no reminder yet
    rule = [('purchase_requests', purchase_requests.reminders)]
    assert person_notices.run_reminders(None, db_cursor, today, rule) == {'purchase_requests': 2}
    assert person_notices.run_reminders(None, db_cursor, today, rule) == {'purchase_requests': 0}
    rows = notices(db_cursor, 'purchase_request_reminder')
    assert sorted(n['recipient_name'] for n in rows) == ['Luz', 'Michael']
    assert {n['source_key'] for n in rows} == {f"purchase_request_reminder:{old['id']}:{today.isoformat()}"}
    assert 'Still not ordered' in rows[0]['subject'] and 'every weekday morning' in rows[0]['body']
    tomorrow = today + timedelta(days=1)
    assert person_notices.run_reminders(None, db_cursor, tomorrow, rule) == {'purchase_requests': 4}
    order(db_cursor, item, reference='PO-10')                           # both are ordered now
    assert person_notices.run_reminders(None, db_cursor, tomorrow + timedelta(days=1), rule) == {'purchase_requests': 0}
    assert fresh['id'] != old['id']


def test_reminder_is_quiet_before_114(db_cursor, before):
    assert purchase_requests.reminders(db_cursor, date(2026, 12, 16)) == []


def test_the_8_am_script_runs_the_purchase_request_rule():
    from scripts import notice_reminders
    assert notice_reminders.PURCHASE_RULE == ('purchase_requests', purchase_requests.reminders)


# ---------------------------------------------------------------------------
# Codex round 1
# ---------------------------------------------------------------------------
def test_an_order_closed_without_delivery_does_not_hide_a_later_orders_delivery(client, db_cursor, on, item, actors):
    r = made(client, item)
    first = order(db_cursor, item, reference='PO-A', qty=50)
    db_cursor.execute("UPDATE expected_receipts SET status='closed' WHERE id=%s", (first,))
    second = order(db_cursor, item, reference='PO-B', qty=50)
    photo = upload(client, actors['floor']['key'])
    receive(client, item | {'cases': 1, 'case_size_lb': 25.0, 'order_id': second, 'attachment_ids': [photo['id']]},
            actors['floor']['key'])
    found = one(client, r['id'])
    assert found['status'] == 'closed' and found['order']['id'] == second


def test_luz_can_link_a_closed_order_and_undo_the_link_after_it_closed_the_request(client, db_cursor, on, item, actors):
    er = order(db_cursor, item, reference='PO-C', qty=25)
    r = made(client, item, acknowledged_existing=True)
    photo = upload(client, actors['floor']['key'])
    receive(client, item | {'cases': 1, 'case_size_lb': 25.0, 'order_id': er, 'attachment_ids': [photo['id']]},
            actors['floor']['key'])
    db_cursor.execute("UPDATE expected_receipts SET status='closed' WHERE id=%s", (er,))
    linked = client.post(f"/purchase-requests/{r['id']}/link", json={'order_id': er}, headers=named('Luz'))
    assert linked.status_code == 200, linked.text
    assert linked.json()['request']['status'] == 'closed'        # delivered after the request, before the link
    undone = client.post(f"/purchase-requests/{r['id']}/unlink", json={'note': 'That delivery was for another job'},
                         headers=named('Luz'))
    assert undone.status_code == 200, undone.text
    assert undone.json()['request']['status'] == 'not_ordered'
    db_cursor.execute("UPDATE expected_receipts SET status='cancelled' WHERE id=%s", (er,))
    error(client.post(f"/purchase-requests/{r['id']}/link", json={'order_id': er}, headers=named('Luz')),
          409, 'ORDER_CANCELLED')


def test_the_warning_finds_an_old_request_among_many(client, db_cursor, on, item):
    oldest = made(client, item)
    age(db_cursor, oldest['id'], 30)
    for _ in range(3):
        made(client, seed(db_cursor))
    found = purchase_requests.existing(db_cursor, item['product_id'])
    assert [r['id'] for r in found['open_requests']] == [oldest['id']]


def test_reminder_names_an_order_already_on_the_way(client, db_cursor, on, item):
    today = main.get_plant_now().date()
    old = order(db_cursor, item, reference='PO-OLD', qty=10)
    db_cursor.execute("UPDATE expected_receipts SET created_at = created_at - interval '3 days' WHERE id=%s", (old,))
    r = made(client, item, acknowledged_existing=True)
    age(db_cursor, r['id'], 1)
    rule = purchase_requests.reminders(db_cursor, today)
    assert len(rule) == 1 and rule[0]['to'] == ['Luz', 'Michael']
    assert 'already on the way from before: PO PO-OLD' in rule[0]['body']
    assert 'ya en camino de antes: PO PO-OLD' in rule[0]['body_es']


# ---------------------------------------------------------------------------
# Codex round 2
# ---------------------------------------------------------------------------
def test_luz_is_offered_a_recently_closed_order_to_link(client, db_cursor, on, item):
    er = order(db_cursor, item, reference='PO-D', qty=25)
    db_cursor.execute("UPDATE expected_receipts SET status='closed' WHERE id=%s", (er,))
    r = made(client, item)
    [found] = [x for x in listed(client, 'Luz')['requests'] if x['id'] == r['id']]
    assert [(o['id'], o.get('closed')) for o in found['orders_on_the_way']] == [(er, True)]


def test_a_link_to_an_order_cancelled_since_can_be_undone(client, db_cursor, on, item):
    er = order(db_cursor, item, reference='PO-E', qty=25)
    r = made(client, item, acknowledged_existing=True)
    client.post(f"/purchase-requests/{r['id']}/link", json={'order_id': er}, headers=named('Michael'))
    db_cursor.execute("UPDATE expected_receipts SET status='cancelled' WHERE id=%s", (er,))
    found = one(client, r['id'])
    assert found['status'] == 'not_ordered' and found['order'] is None and found['linked_order_id'] == er
    undone = client.post(f"/purchase-requests/{r['id']}/unlink", json={'note': 'PO-E was cancelled'}, headers=named('Luz'))
    assert undone.status_code == 200 and undone.json()['request']['linked_order_id'] is None
    order(db_cursor, item, reference='PO-F')
    assert one(client, r['id'])['status'] == 'ordered'
