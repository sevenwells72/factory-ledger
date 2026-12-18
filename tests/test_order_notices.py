"""Notices about sales orders (order_notices.py; build queue 1, B72 and part of B66), LOCAL test database only.

Michael, 2026-12-16: Luz is told what every Shipped really took out and when an order is ticked
Ready; Arturo is told when a Ready order is changed or cancelled; Luz is reminded about an order
still Ready after 3 working days.
"""
from datetime import date, datetime

import pytest

import main
import order_notices
import person_notices
from scripts import notice_reminders
from tests.test_actor_attribution import client, actors  # noqa: F401  (fixtures)
from tests.test_order_tickets import line_rows
from tests.test_person_notices import named, notices_on, rows  # noqa: F401
from tests.test_ship_tickets import new_order, ship_body, shipping, storage  # noqa: F401
from tests.test_trusted_browsers import migrated, people  # noqa: F401
from tests.test_write_tickets import commit, headers  # noqa: F401
from tests.test_write_tickets_part2 import items  # noqa: F401

pytestmark = pytest.mark.db


@pytest.fixture
def key(actors):
    return actors['owner']['key']


@pytest.fixture
def order(client, db_cursor, notices_on, shipping, key):
    oid = new_order(client, shipping, key)
    db_cursor.execute('SELECT order_number FROM sales_orders WHERE id=%s', (oid,))
    return {'id': oid, 'number': db_cursor.fetchone()['order_number'],
            'line': next(l for l in line_rows(db_cursor, oid) if float(l['quantity_lb']) > 0)}


def tick(client, order, key, ready=True, **extra):
    r = client.post(f"/sales-orders/{order['number']}/ready", headers={'X-API-Key': key}, json={'ready': ready, **extra})
    assert r.status_code == 200, r.text
    return r.json()


def save(client, path, body, key):
    r = client.post(path, headers=headers(key), json=body)
    assert r.status_code == 200, r.text
    done = commit(client, r.json(), key, acknowledged_warnings=[w['code'] for w in r.json()['warnings'] if w.get('requires_ack')])
    assert done.status_code == 200, done.text
    return done.json()


def ship(client, order, shipping, key, lb):
    return save(client, f"/sales/orders/{order['id']}/ship/prepare",
                 ship_body(shipping, lines=[{'line_id': order['line']['id'], 'quantity_lb': lb}]), key)


def only(cur, kind):
    [row] = rows(cur, kind=kind)
    return row


# ── Shipped: Luz, for invoicing ──────────────────────────────────────────────

def test_luz_is_told_what_really_shipped_and_what_is_left(client, db_cursor, order, shipping, key):
    done = ship(client, order, shipping, key, 25)
    note = only(db_cursor, 'order_shipped')
    assert note['recipient_name'] == 'Luz' and note['email_status'] == 'pending'
    assert note['link'] == f"receipt.html?number={done['receipt_number']}"
    assert order['number'] in note['subject'] and done['receipt_number'] in note['body']
    name = f"Granola {shipping['suffix']}"
    assert f'- {name}: 25 lb (1 case) (ordered 50 lb (2 cases))' in note['body']
    assert 'Still to ship on this order:\n' + f'- {name}: 25 lb (1 case)' in note['body']
    assert 'Falta por enviar' in note['body_es'] and '1 caja' in note['body_es']
    assert '$' not in note['body'] and 'price' not in note['body']
    ship(client, order, shipping, key, 25)
    last = rows(db_cursor, kind='order_shipped')[-1]
    assert 'Nothing is left to ship on this order.' in last['body']


def test_service_charges_finished_with_the_shipment_are_listed(client, db_cursor, order, shipping, key):
    save(client, f"/sales/orders/{order['id']}/ship/prepare", ship_body(shipping, ship_all=True), key)
    assert f"- Pallet Charge {shipping['suffix']}: 3" in only(db_cursor, 'order_shipped')['body']


@pytest.mark.parametrize('path', ['/ship/prepare', '/ship/bulk/prepare'])
def test_a_shipment_without_an_order_is_told_too_once(client, db_cursor, notices_on, shipping, key, path):
    food = {'product_id': shipping['products']['food'], 'lot_id': shipping['lot_id']}
    body = ship_body(shipping, customer_id=shipping['customer'], order_reference='none yet')
    body.update({**food, 'quantity_lb': 50} if path == '/ship/prepare'
                else {'lines': [{**food, 'quantity_lb': 20}, {**food, 'quantity_lb': 30}]})
    save(client, path, body, key)
    note = only(db_cursor, 'order_shipped')
    assert 'without an order' in note['body'] and '50 lb (2 cases)' in note['body'] and 'no order' in note['subject']


def test_a_draft_alone_tells_nobody(client, db_cursor, order, shipping, key):
    r = client.post(f"/sales/orders/{order['id']}/ship/prepare", headers=headers(key), json=ship_body(shipping, ship_all=True))
    assert r.status_code == 200
    r = client.post(f"/sales/orders/{order['id']}/ready/prepare", headers=headers(key), json={'ready': True})
    assert r.status_code == 200
    assert rows(db_cursor) == []


def test_a_notice_that_fails_never_stops_the_shipment(client, db_cursor, order, shipping, key, monkeypatch):
    monkeypatch.setattr(order_notices, '_amount', lambda *a: 1 / 0)
    done = ship(client, order, shipping, key, 50)
    assert done['shipment_id'] and rows(db_cursor) == []


# ── Ready: Luz ───────────────────────────────────────────────────────────────

def test_luz_is_told_once_when_an_order_is_ticked_ready(client, db_cursor, order, key):
    tick(client, order, key)
    note = only(db_cursor, 'order_ready')
    assert note['recipient_name'] == 'Luz' and order['number'] in note['subject']
    assert '50 lb (2 cases)' in note['body'] and 'marked order' in note['body'] and ' Ready. Date wanted' in note['body'] and 'Ready to ship' not in note['body'] + note['subject']
    assert note['link'].startswith('index.html?searchRecord=%7B%22type%22') and ' ' not in note['link']
    tick(client, order, key, note='pallets by the door')          # still Ready: nothing new
    assert len(rows(db_cursor)) == 1
    tick(client, order, key, ready=False)
    assert len(rows(db_cursor)) == 1                               # taking the tick off tells nobody
    db_cursor.execute("UPDATE notices SET source_key='earlier'")    # the whole test is one transaction: one now()
    tick(client, order, key)
    assert len(rows(db_cursor, kind='order_ready')) == 2


def test_the_ready_ticket_tells_luz_too(client, db_cursor, order, key):
    save(client, f"/sales/orders/{order['id']}/ready/prepare", {'ready': True}, key)
    assert only(db_cursor, 'order_ready')['source_key'].startswith(f"order_ready:{order['id']}:")


# ── A Ready order changed or cancelled: Arturo ───────────────────────────────

def test_arturo_is_told_what_changed_on_a_ready_order(client, db_cursor, order, shipping, key):
    line = f"/sales/orders/{order['id']}/lines/{order['line']['id']}/update/prepare"
    save(client, line, {'quantity_lb': 75}, key)
    assert rows(db_cursor) == []                                   # not Ready yet
    tick(client, order, key)
    save(client, line, {'quantity_lb': 100}, key)
    note = only(db_cursor, 'ready_order_changed')
    assert note['recipient_name'] == 'Arturo' and note['email_status'] == 'none'
    assert f"Granola {shipping['suffix']}: 75 lb (3 cases) → 100 lb (4 cases)" in note['body']
    assert 'Revisa las tarimas' in note['body_es'] and '3 cajas' in note['body_es']
    r = client.patch(f"/sales/orders/{order['id']}", headers={'X-API-Key': key}, json={'requested_ship_date': '2027-01-15'})
    assert r.status_code == 200, r.text
    assert 'Date wanted: none → 2027-01-15' in rows(db_cursor, kind='ready_order_changed')[-1]['body']
    r = client.patch(f"/sales/orders/{order['id']}", headers={'X-API-Key': key}, json={'requested_ship_date': '2027-01-15'})
    assert r.status_code == 200 and len(rows(db_cursor, kind='ready_order_changed')) == 2     # nothing changed
    r = client.patch(f"/sales/orders/{order['id']}/lines/{order['line']['id']}/update?unit_price=987.65", headers={'X-API-Key': key})
    assert r.status_code == 200, r.text
    last = rows(db_cursor, kind='ready_order_changed')[-1]
    assert 'the price changed, the quantity did not' in last['body'] and '987.65' not in last['body']


def test_lines_added_and_cancelled_on_a_ready_order(client, db_cursor, order, shipping, key):
    tick(client, order, key)
    save(client, f"/sales/orders/{order['id']}/lines/prepare",
         {'lines': [{'product_id': shipping['products']['bulk'], 'quantity': 40, 'unit': 'lb', 'unit_price': 1, 'amount': 40}]}, key)
    assert f"Added: Bulk coconut {shipping['suffix']}, 40 lb" in rows(db_cursor, kind='ready_order_changed')[-1]['body']
    save(client, f"/sales/orders/{order['id']}/lines/{order['line']['id']}/cancel/prepare", {'reason': 'customer asked'}, key)
    assert f"Cancelled: Granola {shipping['suffix']}, 50 lb (2 cases)" in rows(db_cursor, kind='ready_order_changed')[-1]['body']


@pytest.mark.parametrize('direct', [True, False])
def test_arturo_is_told_when_a_ready_order_is_cancelled(client, db_cursor, order, key, direct):
    tick(client, order, key)
    if direct:
        r = client.post(f"/sales/orders/{order['id']}/cancel", headers={'X-API-Key': key},
                        json={'reason': 'customer_cancelled', 'mode': 'preview'})
        assert r.status_code == 200, r.text
        assert rows(db_cursor, kind='ready_order_cancelled') == []       # a preview changes nothing
        r = client.post(f"/sales/orders/{order['id']}/cancel", headers={'X-API-Key': key},
                        json={'reason': 'customer_cancelled', 'mode': 'commit'})
        assert r.status_code == 200, r.text
    else:
        save(client, f"/sales/orders/{order['id']}/cancel/prepare", {'reason': 'customer_cancelled'}, key)
    note = only(db_cursor, 'ready_order_cancelled')
    assert note['recipient_name'] == 'Arturo' and 'It was marked Ready. Do not load it.' in note['body'] and 'Estaba marcado listo. No lo cargues.' in note['body_es']
    assert rows(db_cursor, kind='ready_order_changed') == []


def test_a_refused_cancel_tells_nobody(client, db_cursor, order, shipping, key):
    tick(client, order, key)
    ship(client, order, shipping, key, 25)
    r = client.post(f"/sales/orders/{order['id']}/cancel", headers={'X-API-Key': key},
                    json={'reason': 'customer_cancelled', 'mode': 'commit'})
    assert r.status_code == 409
    assert rows(db_cursor, kind='ready_order_cancelled') == []


def test_a_shipped_order_that_kept_its_tick_is_not_ready(client, db_cursor, order, shipping, key):
    tick(client, order, key)
    save(client, f"/sales/orders/{order['id']}/ship/prepare", ship_body(shipping, ship_all=True), key)
    r = client.patch(f"/sales/orders/{order['id']}", headers={'X-API-Key': key}, json={'notes': 'thanks'})
    assert rows(db_cursor, kind='ready_order_changed') == [], r.text
    save(client, f"/sales/orders/{order['id']}/close/prepare", {'reason': 'shipped_recorded'}, key)
    assert [n['recipient_name'] for n in rows(db_cursor)] == ['Luz', 'Luz']


# ── Reminder after 3 working days: Luz ───────────────────────────────────────

def ready_since(cur, order, when):
    cur.execute('UPDATE sales_order_flags SET ready_at=%s WHERE so_number=%s', (when, order['number']))


def test_luz_is_reminded_every_weekday_after_three_working_days(client, db_cursor, order, shipping, key):
    tick(client, order, key)
    ready_since(db_cursor, order, datetime(2026, 12, 14, 10, 0, tzinfo=main.PLANT_TIMEZONE))       # a Monday
    rule = [notice_reminders.READY_RULE]
    run = lambda day: person_notices.run_reminders(None, db_cursor, day, rule)['ready_waiting']
    assert [run(date(2026, 12, d)) for d in (15, 16, 17)] == [0, 0, 0]
    assert run(date(2026, 12, 18)) == 1 and run(date(2026, 12, 18)) == 0
    assert run(date(2026, 12, 21)) == 1
    note = rows(db_cursor, kind='ready_waiting')[-1]
    assert note['recipient_name'] == 'Luz' and order['number'] in note['body'] and '2026-12-14' in note['body']
    assert note['body'].startswith('These orders are marked Ready and nothing more was recorded:\n')
    assert note['body_es'].startswith('Estos pedidos están marcados listos y no se registró nada más:\n')
    ship(client, order, shipping, key, 50)
    assert run(date(2026, 12, 22)) == 0                            # settled: no more reminders


def test_the_weekend_does_not_count(client, db_cursor, order, key):
    tick(client, order, key)
    ready_since(db_cursor, order, datetime(2026, 12, 17, 16, 0, tzinfo=main.PLANT_TIMEZONE))       # a Thursday
    assert order_notices.ready_reminders(db_cursor, date(2026, 12, 22)) == []                       # Fri, Mon, Tue
    assert len(order_notices.ready_reminders(db_cursor, date(2026, 12, 23))) == 1


def test_nothing_is_read_or_told_before_109(client, db_cursor, people, shipping, key):
    oid = new_order(client, shipping, key)
    db_cursor.execute('SELECT order_number FROM sales_orders WHERE id=%s', (oid,))
    order = {'id': oid, 'number': db_cursor.fetchone()['order_number']}
    assert tick(client, order, key)['ready'] is True


# ── Codex round 1 ────────────────────────────────────────────────────────────

def test_a_voided_shipment_does_not_count_as_shipped(client, db_cursor, order, shipping, key):
    tick(client, order, key)
    first = ship(client, order, shipping, key, 25)
    r = client.post(f"/void/{first['lines_shipped'][0]['transaction_id']}", headers=headers(), json={'reason': 'wrong truck'})
    assert r.status_code == 200, r.text
    ship(client, order, shipping, key, 25)
    assert f"on this order:\n- Granola {shipping['suffix']}: 25 lb (1 case)" in rows(db_cursor, kind='order_shipped')[-1]['body']
    ready_since(db_cursor, order, datetime(2026, 12, 14, 10, 0, tzinfo=main.PLANT_TIMEZONE))
    assert len(order_notices.ready_reminders(db_cursor, date(2026, 12, 18))) == 1       # 25 lb never really left


def test_cases_use_the_weight_saved_on_the_order(client, db_cursor, order, shipping, key):
    db_cursor.execute('UPDATE products SET case_size_lb=50 WHERE id=%s', (shipping['products']['food'],))
    tick(client, order, key)
    assert '50 lb (2 cases)' in only(db_cursor, 'order_ready')['body']
    ship(client, order, shipping, key, 50)
    assert '50 lb (2 cases)' in only(db_cursor, 'order_shipped')['body']


def test_direct_shipping_routes_tell_luz_once_and_a_resend_does_not(client, db_cursor, order, shipping, key):
    body = {'lines': [{'line_id': order['line']['id'], 'quantity_lb': 25}]}
    r = client.post(f"/sales/orders/{order['id']}/ship/commit", headers={'X-API-Key': key}, json=body)
    assert r.status_code == 200, r.text
    note = only(db_cursor, 'order_shipped')
    assert note['link'] is None and '25 lb (1 case)' in note['body'] and 'Receipt' not in note['body']
    again = client.post(f"/sales/orders/{order['id']}/ship/commit", headers={'X-API-Key': key}, json=body)
    assert again.status_code == 200 and len(rows(db_cursor, kind='order_shipped')) == (1 if again.json().get('idempotent_replay') else 2)
    db_cursor.execute('SELECT c.name, p.name AS product FROM customers c, products p WHERE c.id=%s AND p.id=%s',
                      (shipping['customer'], shipping['products']['food']))
    names = db_cursor.fetchone()
    before = len(rows(db_cursor))
    body = {'product_name': names['product'], 'customer_name': names['name'], 'quantity_lb': 25, 'order_reference': 'x',
            'lot_code': shipping['lot_code'], 'force_standalone': True}
    assert client.post('/ship/preview', headers={'X-API-Key': key}, json=body).status_code == 200
    assert len(rows(db_cursor)) == before
    r = client.post('/ship/commit', headers={'X-API-Key': key}, json=body)
    assert r.status_code == 200, r.text
    assert len(rows(db_cursor)) == before + 1


def test_the_first_reading_takes_no_lock(client, db_cursor, order):
    """A cancel as duplicate locks two orders in its own order; a lock here first could deadlock with it."""
    class Spy:
        def __init__(self, cur):
            self.cur, self.seen = cur, []

        def execute(self, sql, args=None):
            self.seen.append(sql)
            return self.cur.execute(sql, args)

        def __getattr__(self, name):
            return getattr(self.cur, name)
    spy = Spy(db_cursor)
    with order_notices.watch(main, spy, None, order_id=order['id']):
        pass
    assert spy.seen and not any('FOR ' in s and ('UPDATE' in s or 'SHARE' in s) for s in spy.seen)


def test_a_tick_saved_just_before_a_cancel_still_reaches_arturo(client, db_cursor, order, key):
    with order_notices.watch(main, db_cursor, None, order_id=order['id']):       # read before the tick
        db_cursor.execute("INSERT INTO sales_order_flags(so_number,ready,ready_at) VALUES (%s,true,now())", (order['number'],))
        db_cursor.execute("UPDATE sales_orders SET state='cancelled', state_reason='customer_cancelled', status='cancelled' WHERE id=%s", (order['id'],))
    assert only(db_cursor, 'ready_order_cancelled')['recipient_name'] == 'Arturo'


# ── Codex round 2 ────────────────────────────────────────────────────────────

@pytest.mark.parametrize('route,reason', [('cancel', 'customer_cancelled'), ('close', 'short_closed')])
def test_a_preview_tells_nobody_even_when_someone_else_changes_the_order_meanwhile(
        client, db_cursor, order, shipping, key, monkeypatch, route, reason):
    tick(client, order, key)
    if route == 'close':
        ship(client, order, shipping, key, 25)      # a short close needs a shipment
    real = main._load_so_for_state_change

    def other_save_first(cur, order_id, *args, **kwargs):
        cur.execute("UPDATE sales_orders SET requested_ship_date='2027-02-03' WHERE id=%s", (order_id,))
        return real(cur, order_id, *args, **kwargs)
    monkeypatch.setattr(main, '_load_so_for_state_change', other_save_first)
    before = len(rows(db_cursor))
    r = client.post(f"/sales/orders/{order['id']}/{route}", headers={'X-API-Key': key}, json={'mode': 'preview', 'reason': reason})
    assert r.status_code == 200, r.text
    assert len(rows(db_cursor)) == before


def test_a_tick_renewed_after_someone_took_it_off_reaches_luz(client, db_cursor, order):
    db_cursor.execute("INSERT INTO sales_order_flags(so_number,ready,ready_at) VALUES (%s,true,now()-interval '2 hours')", (order['number'],))
    with order_notices.watch(main, db_cursor, None, order_id=order['id']):       # reads: Ready since two hours ago
        db_cursor.execute("UPDATE sales_order_flags SET ready_at=now() WHERE so_number=%s", (order['number'],))
    assert only(db_cursor, 'order_ready')['recipient_name'] == 'Luz'
