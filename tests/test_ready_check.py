"""End-of-day check of the Ready orders (migration 117, ready_check.py; B71), LOCAL test database only."""
from datetime import timedelta
from pathlib import Path
from uuid import uuid4

import pytest

import main
from tests.test_actor_attribution import client, actors  # noqa: F401  (fixtures)
from tests.test_order_tickets import line_rows
from tests.test_ship_tickets import new_order, ship_body, shipping, storage  # noqa: F401
from tests.test_trusted_browsers import migrated, people  # noqa: F401
from tests.test_write_tickets import commit, headers  # noqa: F401
from tests.test_write_tickets_part2 import items  # noqa: F401

pytestmark = pytest.mark.db
ROOT = Path(__file__).resolve().parents[1]
UP = ROOT / 'migrations/117_ready_order_checks.sql'
DOWN = ROOT / 'migrations/down/117_ready_order_checks_down.sql'


def named(name):
    return {'X-FL-Person': name}


@pytest.fixture
def on(db_cursor, people):
    db_cursor.execute(UP.read_text())


@pytest.fixture
def key(actors):
    return actors['owner']['key']


@pytest.fixture
def order(client, db_cursor, shipping, key):
    oid = new_order(client, shipping, key)
    db_cursor.execute('SELECT order_number FROM sales_orders WHERE id=%s', (oid,))
    found = {'id': oid, 'number': db_cursor.fetchone()['order_number'],
             'line': next(l for l in line_rows(db_cursor, oid) if float(l['quantity_lb']) > 0)}
    tick(client, found, key)
    return found


def tick(client, order, key, ready=True):
    r = client.post(f"/sales-orders/{order['number']}/ready", headers={'X-API-Key': key}, json={'ready': ready})
    assert r.status_code == 200, r.text


def ship(client, order, shipping, key, lb):
    r = client.post(f"/sales/orders/{order['id']}/ship/prepare", headers=headers(key),
                    json=ship_body(shipping, lines=[{'line_id': order['line']['id'], 'quantity_lb': lb}]))
    assert r.status_code == 200, r.text
    done = commit(client, r.json(), key, acknowledged_warnings=[w['code'] for w in r.json()['warnings'] if w.get('requires_ack')])
    assert done.status_code == 200, done.text
    return done.json()


def look(client, who='Arturo'):
    r = client.get('/ready-check', headers=named(who))
    assert r.status_code == 200, r.text
    return r.json()


def say(client, order, answer, who='Arturo', request_id=None):
    return client.post(f"/ready-check/{order['id']}", headers=named(who),
                       json={'answer': answer, 'client_request_id': request_id or uuid4().hex})


def one(client, order):
    return next((o for o in look(client)['orders'] if o['id'] == order['id']), None)


def test_a_ready_order_is_listed_and_the_answer_is_kept_with_name_and_day(client, db_cursor, on, order):
    assert one(client, order)['today'] is None
    said = say(client, order, 'in_ready_area')
    assert said.status_code == 201, said.text
    now = one(client, order)['today']
    db_cursor.execute('SELECT k.*, a.name FROM ready_order_checks k JOIN actors a ON a.id=k.checked_by_actor_id WHERE sales_order_id=%s', (order['id'],))
    [row] = db_cursor.fetchall()
    assert (now['answer'], now['checked_by']) == ('in_ready_area', row['name'])
    assert row['checked_on'] == main.get_plant_now().date()
    db_cursor.execute("SELECT count(*) n FROM actor_write_audit WHERE target_table='ready_order_checks' AND target_id=%s", (row['id'],))
    assert db_cursor.fetchone()['n'] == 1


def test_shipped_is_only_a_record_until_the_shipment_is_in_fl(client, db_cursor, on, order, shipping, key):
    db_cursor.execute('SELECT count(*) n FROM transactions')
    before = db_cursor.fetchone()['n']
    assert say(client, order, 'shipped').status_code == 201
    db_cursor.execute('SELECT state FROM sales_orders WHERE id=%s', (order['id'],))
    assert db_cursor.fetchone()['state'] == 'open'
    db_cursor.execute('SELECT count(*) n FROM transactions')
    assert db_cursor.fetchone()['n'] == before
    assert one(client, order)['today']['answer'] == 'shipped'
    ship(client, order, shipping, key, float(order['line']['quantity_lb']))
    assert one(client, order) is None
    assert [h['answer'] for h in look(client)['history'] if h['order_id'] == order['id']] == ['shipped']
    late = say(client, order, 'in_ready_area')
    assert late.status_code == 409 and late.json()['detail']['error_code'] == 'ORDER_NOT_READY'
    db_cursor.execute('SELECT transaction_id FROM sales_order_shipments WHERE sales_order_line_id=%s', (order['line']['id'],))
    void = client.post(f"/void/{db_cursor.fetchone()['transaction_id']}", json={'reason': 'TEST wrong truck'}, headers=headers(key))
    assert void.status_code == 200, void.text
    db_cursor.execute('SELECT state FROM sales_orders WHERE id=%s', (order['id'],))
    if db_cursor.fetchone()['state'] == 'open':
        assert one(client, order) is not None


def test_a_part_shipment_stays_on_the_list(client, on, order, shipping, key):
    ship(client, order, shipping, key, float(order['line']['quantity_lb']) / 2)
    assert one(client, order) is not None


def test_changing_the_answer_keeps_both_and_a_repeated_tap_is_one(client, db_cursor, on, order):
    request_id = uuid4().hex
    assert say(client, order, 'shipped', request_id=request_id).json()['replayed'] is False
    assert say(client, order, 'shipped', request_id=request_id).json()['replayed'] is True
    reused = say(client, order, 'in_ready_area', request_id=request_id)
    assert reused.status_code == 409 and reused.json()['detail']['error_code'] == 'REQUEST_ID_USED'
    assert say(client, order, 'in_ready_area', who='Michael').status_code == 201
    assert one(client, order)['today']['answer'] == 'in_ready_area'
    db_cursor.execute('SELECT answer FROM ready_order_checks WHERE sales_order_id=%s ORDER BY id', (order['id'],))
    assert [r['answer'] for r in db_cursor.fetchall()] == ['shipped', 'in_ready_area']
    assert len([h for h in look(client)['history'] if h['order_id'] == order['id']]) == 1


def test_yesterdays_answer_does_not_count_for_today(client, db_cursor, on, order, people):
    today = main.get_plant_now().date()
    say(client, {'id': order['id']}, 'in_ready_area')
    db_cursor.execute('SELECT checked_by_actor_id a FROM ready_order_checks')
    actor = db_cursor.fetchone()['a']
    db_cursor.execute('ALTER TABLE ready_order_checks DISABLE TRIGGER USER')
    db_cursor.execute('DELETE FROM ready_order_checks')
    db_cursor.execute('ALTER TABLE ready_order_checks ENABLE TRIGGER USER')
    for days, answer in ((14, 'in_ready_area'), (1, 'shipped')):
        db_cursor.execute("""INSERT INTO ready_order_checks(sales_order_id,checked_on,answer,checked_by_actor_id,client_request_id)
                             VALUES (%s,%s,%s,%s,%s)""", (order['id'], today - timedelta(days=days), answer, actor, uuid4().hex))
    found, yesterday = one(client, order), (today - timedelta(days=1)).isoformat()
    assert found['today'] is None and look(client)['to_check'] >= 1
    assert [h['day'] for h in look(client)['history']] == [yesterday]           # 14 days, today included
    # Called Shipped yesterday, still not in FL: the Ship link stays until another answer or the shipment.
    assert found['said_shipped_on'] == yesterday
    say(client, order, 'in_ready_area')
    assert one(client, order)['said_shipped_on'] is None


@pytest.mark.parametrize('change', ["UPDATE ready_order_checks SET answer='shipped'", 'DELETE FROM ready_order_checks'])
def test_an_answer_cannot_be_changed_or_deleted(client, db_cursor, on, order, change):
    say(client, order, 'in_ready_area')
    db_cursor.execute('SAVEPOINT keep')
    with pytest.raises(Exception, match='append-only|append only'):
        db_cursor.execute(change)
    db_cursor.execute('ROLLBACK TO SAVEPOINT keep')


def test_an_order_without_the_tick_is_not_listed(client, on, order, key):
    tick(client, order, key, ready=False)
    assert one(client, order) is None
    assert say(client, order, 'in_ready_area').status_code == 409
    assert say(client, {'id': 999999999}, 'shipped').status_code == 404


def test_only_arturo_and_michael(client, on, order, actors):
    for who in ('Luz', 'Miriam'):
        assert client.get('/ready-check', headers=named(who)).status_code == 403
        assert say(client, order, 'shipped', who=who).status_code == 403
    assert look(client, 'Michael')['available'] is True
    assert client.get('/ready-check', headers={'X-API-Key': 'not-a-key'}).status_code in (401, 403)


def test_off_without_the_migration(client, people, order):
    assert look(client)['available'] is False
    assert say(client, order, 'shipped').json()['detail']['error_code'] == 'READY_CHECK_UNAVAILABLE'


def test_migration_reruns_and_the_way_back_refuses_with_answers(client, db_cursor, on, order):
    db_cursor.execute(UP.read_text())
    db_cursor.execute(DOWN.read_text())
    db_cursor.execute(DOWN.read_text())
    assert look(client)['available'] is False
    db_cursor.execute(UP.read_text())
    assert say(client, order, 'shipped').status_code == 201
    db_cursor.execute('SAVEPOINT back')
    with pytest.raises(Exception, match='keep it'):
        db_cursor.execute(DOWN.read_text())
    db_cursor.execute('ROLLBACK TO SAVEPOINT back')
