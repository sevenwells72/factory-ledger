"""Pallet entry for an order (migration 125, pallet_entry.py; B28), LOCAL test database only."""
import inspect
from datetime import timedelta
from pathlib import Path
from uuid import uuid4

import pytest

import main
from tests.test_actor_attribution import client, actors  # noqa: F401  (fixtures)
from tests.test_order_tickets import create_order, line_rows
from tests.test_ready_check import named, ship
from tests.test_ship_tickets import shipping, storage  # noqa: F401
from tests.test_trusted_browsers import migrated, people  # noqa: F401
from tests.test_write_tickets import headers  # noqa: F401

pytestmark = pytest.mark.db
ROOT = Path(__file__).resolve().parents[1]
UP = ROOT / 'migrations/125_order_pallets.sql'
DOWN = ROOT / 'migrations/down/125_order_pallets_down.sql'
TABLES = ('order_pallet_entries', 'order_pallet_removals', 'order_pallet_confirmations')


@pytest.fixture
def on(db_cursor, people):
    db_cursor.execute(UP.read_text())


@pytest.fixture
def key(actors):
    return actors['owner']['key']


def make_order(client, db_cursor, shipping, key, cases=4, bulk_lb=None):
    """Granola by the 25 lb case, a pallet charge (a service line) and, when asked, coconut by the pound."""
    p = shipping['products']
    lines = [{'product_id': p['food'], 'quantity': cases, 'unit': 'cases', 'unit_price': 30, 'amount': 30 * cases},
             {'product_id': p['pallet'], 'quantity': 3, 'unit': 'each', 'unit_price': 12.5, 'amount': 37.5}]
    if bulk_lb:
        lines.append({'product_id': p['bulk'], 'quantity': bulk_lb, 'unit': 'lb', 'unit_price': 2, 'amount': 2 * bulk_lb})
    oid = create_order(client, shipping, key, lines=lines)['order_id']
    rows = line_rows(db_cursor, oid)
    return {'id': oid, 'food': p['food'], 'bulk': p['bulk'], 'pallet': p['pallet'],
            'line': next(l for l in rows if l['product_id'] == p['food']), 'lines': rows}


@pytest.fixture
def order(client, db_cursor, shipping, key):
    return make_order(client, db_cursor, shipping, key)


def look(client, order, who='Arturo'):
    r = client.get(f"/sales/orders/{order['id']}/pallets", headers=named(who))
    assert r.status_code == 200, r.text
    return r.json()


def add(client, order, quantity=1, who='Arturo', request_id=None, **over):
    body = {'pallet_number': 1, 'product_id': order['food'], 'label_date': main.get_plant_now().date().isoformat(),
            'quantity': quantity, 'client_request_id': request_id or uuid4().hex, **over}
    if 'unit' not in body:                                   # what the page shows for this product now
        page = client.get(f"/sales/orders/{order['id']}/pallets", headers=named('Arturo'))
        shown = [p for p in (page.json().get('products', []) if page.status_code == 200 else []) if p['product_id'] == body['product_id']]
        body |= {'unit': shown[0]['unit'], 'case_size_lb': shown[0]['case_size_lb']} if shown else {'unit': 'cases', 'case_size_lb': 25}
    return client.post(f"/sales/orders/{order['id']}/pallets", headers=named(who), json=body)


def remove(client, order, entry_id, reason='Wrong count on the label', who='Arturo', request_id=None):
    return client.post(f"/sales/orders/{order['id']}/pallets/{entry_id}/remove", headers=named(who),
                       json={'reason': reason, 'client_request_id': request_id or uuid4().hex})


def confirm(client, order, note=None, who='Arturo', request_id=None, version=None):
    """Confirms what the page shows now, unless a test passes the version of an older page."""
    return client.post(f"/sales/orders/{order['id']}/pallets/confirm-short", headers=named(who),
                       json={'note': note, 'version': version or look(client, order).get('version', 'none'),
                             'client_request_id': request_id or uuid4().hex})


def code(response):
    return response.json()['detail']['error_code']


def product(view, product_id):
    return next(p for p in view['products'] if p['product_id'] == product_id)


def test_off_without_the_migration(client, people, order):
    assert look(client, order) == {'available': False, 'message': 'Pallet entry is not switched on yet.',
                                   'message_es': 'El registro de tarimas aún no está activado.'}
    for refused in (add(client, order), remove(client, order, 1), confirm(client, order)):
        assert refused.status_code == 409 and code(refused) == 'PALLETS_UNAVAILABLE'
        assert refused.json()['detail']['message_es']


def test_an_entry_is_kept_with_name_and_time_and_compared_with_the_order(client, db_cursor, on, order):
    start = look(client, order)
    assert (start['status'], start['pallets'], start['next_pallet_number'], start['can_write']) == ('none', [], 1, True)
    assert start['order']['id'] == order['id'] and start['order']['state'] == 'open'
    # The service line (pallet charge) is not compared.
    assert [(p['product_id'], p['unit'], p['ordered'], p['on_pallets'], p['difference']) for p in start['products']] == [
        (order['food'], 'cases', 4, 0, -4)]
    saved = add(client, order, 3)
    assert saved.status_code == 201, saved.text
    now = saved.json()
    assert now['replayed'] is False and now['status'] == 'short' and now['short_confirmed'] is None and now['next_pallet_number'] == 2
    [pallet] = now['pallets']
    [line] = pallet['lines']
    assert (pallet['pallet_number'], line['product_id'], line['quantity'], line['unit'], line['no_label_date']) == (1, order['food'], 3, 'cases', False)
    assert line['label_date'] == main.get_plant_now().date().isoformat()
    assert product(now, order['food'])['difference'] == -1
    db_cursor.execute('SELECT e.id FROM order_pallet_entries e')
    [row] = db_cursor.fetchall()
    assert line['entered_by'] == 'Arturo' and line['id'] == row['id']       # the name on the name screen, not the account name
    db_cursor.execute("SELECT count(*) n FROM actor_write_audit WHERE target_table='order_pallet_entries' AND target_id=%s", (row['id'],))
    assert db_cursor.fetchone()['n'] == 1
    assert add(client, order, 1, pallet_number=2).json()['status'] == 'matches'


def test_anyone_signed_in_may_look_and_only_arturo_and_michael_enter(client, on, order):
    first = add(client, order, 1).json()['pallets'][0]['lines'][0]['id']
    for who in ('Luz', 'Miriam'):
        seen = look(client, order, who)
        assert seen['can_write'] is False and seen['status'] == 'short' and len(seen['pallets']) == 1
        for refused in (add(client, order, who=who), remove(client, order, first, who=who), confirm(client, order, who=who)):
            assert refused.status_code == 403 and code(refused) == 'PALLETS_ARTURO_MICHAEL_ONLY'
    assert look(client, order, 'Michael')['can_write'] is True
    assert add(client, order, 1, who='Michael').status_code == 201
    assert client.get(f"/sales/orders/{order['id']}/pallets", headers={'X-API-Key': 'not-a-key'}).status_code in (401, 403)
    assert client.get('/sales/orders/999999999/pallets', headers=named('Arturo')).status_code == 404
    assert add(client, {**order, 'id': 999999999}).status_code == 404


def test_the_same_save_twice_is_one_entry_and_a_reused_number_is_refused(client, db_cursor, on, order):
    request_id = uuid4().hex
    assert add(client, order, 2, request_id=request_id).json()['replayed'] is False
    again = add(client, order, 2, request_id=request_id)
    assert again.status_code == 201 and again.json()['replayed'] is True
    for other in (add(client, order, 3, request_id=request_id), add(client, order, 2, request_id=request_id, pallet_number=2),
                  add(client, order, 2, request_id=request_id, who='Michael')):
        assert other.status_code == 409 and code(other) == 'REQUEST_ID_USED'
    db_cursor.execute('SELECT count(*) n FROM order_pallet_entries')
    assert db_cursor.fetchone()['n'] == 1


def test_whole_cases_and_pounds_with_decimals(client, db_cursor, on, shipping, key):
    order = make_order(client, db_cursor, shipping, key, bulk_lb=100)
    half = add(client, order, 1.5)
    assert half.status_code == 422 and code(half) == 'WHOLE_CASES_ONLY'
    for bad in (0, -1, 100000):
        refused = add(client, order, bad)
        assert refused.status_code == 422 and code(refused) == 'QUANTITY_INVALID'
    for number in (0, 100):
        refused = add(client, order, pallet_number=number)
        assert refused.status_code == 422 and code(refused) == 'PALLET_NUMBER_INVALID'
    pounds = add(client, order, 60.5, product_id=order['bulk'])
    assert pounds.status_code == 201, pounds.text
    found = product(pounds.json(), order['bulk'])
    assert (found['unit'], found['ordered'], found['on_pallets'], found['difference']) == ('lb', 100, 60.5, -39.5)
    assert look(client, order)['status'] == 'short'


def test_the_label_date_or_no_date_on_label(client, db_cursor, on, order):
    today = main.get_plant_now().date()
    future = add(client, order, label_date=(today + timedelta(days=1)).isoformat())
    assert future.status_code == 422 and code(future) == 'LABEL_DATE_IN_FUTURE'
    old = add(client, order, label_date=(today - timedelta(days=800)).isoformat())
    assert old.status_code == 422 and code(old) == 'LABEL_DATE_TOO_OLD'
    for body in ({'label_date': None}, {'no_label_date': True}):          # neither, and both
        refused = add(client, order, **body)
        assert refused.status_code == 422 and code(refused) == 'LABEL_DATE_REQUIRED'
    assert add(client, order, label_date=(today - timedelta(days=700)).isoformat()).status_code == 201
    none = add(client, order, label_date=None, no_label_date=True)
    assert none.status_code == 201, none.text
    lines = none.json()['pallets'][0]['lines']
    assert [(l['label_date'], l['no_label_date']) for l in lines] == [((today - timedelta(days=700)).isoformat(), False), (None, True)]
    db_cursor.execute('SAVEPOINT rule')
    with pytest.raises(Exception, match='order_pallet_entries_date_or_none'):
        db_cursor.execute('''INSERT INTO order_pallet_entries(sales_order_id,pallet_number,product_id,quantity,unit,case_size_lb,entered_by_actor_id,client_request_id)
                             SELECT sales_order_id,1,product_id,1,'cases',25,entered_by_actor_id,'neither-date-nor-none' FROM order_pallet_entries LIMIT 1''')
    db_cursor.execute('ROLLBACK TO SAVEPOINT rule')


def test_a_product_that_is_not_waiting_on_this_order_is_refused(client, db_cursor, on, shipping, key):
    order = make_order(client, db_cursor, shipping, key, bulk_lb=100)
    for other in (order['pallet'], 999999999):                              # the service charge; no such product
        refused = add(client, order, product_id=other)
        assert refused.status_code == 409 and code(refused) == 'PRODUCT_NOT_ON_ORDER'
    db_cursor.execute("UPDATE sales_order_lines SET line_status='cancelled' WHERE sales_order_id=%s AND product_id=%s", (order['id'], order['bulk']))
    cancelled = add(client, order, 10, product_id=order['bulk'])
    assert cancelled.status_code == 409 and code(cancelled) == 'PRODUCT_NOT_ON_ORDER'
    assert [p['product_id'] for p in look(client, order)['products']] == [order['food']]


def test_over_the_order_is_saved_and_shown(client, on, order):
    over = add(client, order, 5)
    assert over.status_code == 201, over.text
    assert over.json()['status'] == 'over' and product(over.json(), order['food'])['difference'] == 1
    refused = confirm(client, order)
    assert refused.status_code == 409 and code(refused) == 'PALLETS_OVER_ORDER'


def test_a_wrong_line_is_removed_with_a_reason_and_stays_on_record(client, db_cursor, on, order, shipping, key):
    entry = add(client, order, 5).json()['pallets'][0]['lines'][0]['id']
    short = remove(client, order, entry, reason='  x ')
    assert short.status_code == 422 and code(short) == 'REMOVE_REASON_REQUIRED'
    request_id = uuid4().hex
    gone = remove(client, order, entry, reason=' Counted 5, the pallet holds 4 ', request_id=request_id)
    assert gone.status_code == 201, gone.text
    now = gone.json()
    assert (now['status'], now['pallets'], now['next_pallet_number']) == ('none', [], 1)
    [was] = now['removed']
    assert (was['id'], was['reason'], was['quantity']) == (entry, 'Counted 5, the pallet holds 4', 5) and was['removed_by'] and was['removed_at']
    assert remove(client, order, entry, reason='Counted 5, the pallet holds 4', request_id=request_id).json()['replayed'] is True
    assert code(remove(client, order, entry, reason='Another reason', request_id=request_id)) == 'REQUEST_ID_USED'
    twice = remove(client, order, entry)
    assert twice.status_code == 409 and code(twice) == 'PALLET_ENTRY_ALREADY_REMOVED'
    assert remove(client, order, 999999999).status_code == 404
    other = make_order(client, db_cursor, shipping, key, cases=6)
    theirs = add(client, other, 1).json()['pallets'][0]['lines'][0]['id']
    wrong = remove(client, order, theirs)
    assert wrong.status_code == 409 and code(wrong) == 'PALLET_ENTRY_OTHER_ORDER'
    assert len(look(client, other)['pallets']) == 1
    db_cursor.execute("SELECT count(*) n FROM actor_write_audit WHERE target_table='order_pallet_removals'")
    assert db_cursor.fetchone()['n'] == 1
    assert add(client, order, 4).json()['status'] == 'matches'


def test_only_what_is_still_to_ship_is_compared(client, db_cursor, on, shipping, key):
    order = make_order(client, db_cursor, shipping, key, bulk_lb=100)
    assert sorted((p['unit'], p['ordered']) for p in look(client, order)['products']) == [('cases', 4), ('lb', 100)]
    ship(client, order, shipping, key, 25)                                   # one case really left
    db_cursor.execute("UPDATE sales_order_lines SET line_status='cancelled' WHERE sales_order_id=%s AND product_id=%s", (order['id'], order['bulk']))
    seen = look(client, order)
    assert [(p['product_id'], p['ordered']) for p in seen['products']] == [(order['food'], 3)]
    assert add(client, order, 3).json()['status'] == 'matches'
    # A voided shipment did not leave: the case is to ship again.
    db_cursor.execute('SELECT transaction_id FROM sales_order_shipments WHERE sales_order_line_id=%s', (order['line']['id'],))
    void = client.post(f"/void/{db_cursor.fetchone()['transaction_id']}", json={'reason': 'TEST wrong truck'}, headers=headers(key))
    assert void.status_code == 200, void.text
    after = look(client, order)
    assert product(after, order['food'])['ordered'] == 4 and after['status'] == 'short'


def test_going_out_short_is_confirmed_only_when_short(client, db_cursor, on, order):
    nothing = confirm(client, order)
    assert nothing.status_code == 409 and code(nothing) == 'NO_PALLETS_ENTERED'
    add(client, order, 3)
    request_id = uuid4().hex
    done = confirm(client, order, note='  Customer agreed to 3 cases ', request_id=request_id)
    assert done.status_code == 201, done.text
    said = done.json()['short_confirmed']
    assert said['note'] == 'Customer agreed to 3 cases' and said['by'] and said['at'] and done.json()['status'] == 'short'
    assert confirm(client, order, note='Customer agreed to 3 cases', request_id=request_id).json()['replayed'] is True
    assert code(confirm(client, order, note='Something else', request_id=request_id)) == 'REQUEST_ID_USED'
    twice = confirm(client, order)
    assert twice.status_code == 409 and code(twice) == 'SHORT_ALREADY_CONFIRMED'
    db_cursor.execute('SELECT differences FROM order_pallet_confirmations')
    [row] = db_cursor.fetchall()
    assert row['differences']['products'] == [{'product_id': order['food'], 'unit': 'cases', 'ordered': '4', 'on_pallets': '3', 'difference': '-1'}]
    assert len(row['differences']['entries']) == 1
    db_cursor.execute("SELECT count(*) n FROM actor_write_audit WHERE target_table='order_pallet_confirmations'")
    assert db_cursor.fetchone()['n'] == 1
    add(client, order, 1, pallet_number=2)
    matches = confirm(client, order)
    assert matches.status_code == 409 and code(matches) == 'PALLETS_MATCH_ORDER'


def test_a_repeated_confirmation_is_only_the_comparison_that_was_confirmed(client, db_cursor, on, order):
    add(client, order, 2)
    a, request_id = look(client, order)['version'], uuid4().hex
    assert confirm(client, order, note='Customer agreed', request_id=request_id, version=a).status_code == 201
    add(client, order, 1, pallet_number=2)                                    # still short, another comparison
    b = look(client, order)
    assert b['status'] == 'short' and b['version'] != a and b['short_confirmed'] is None
    # The exact Confirm sent again (a lost answer) is still the one confirmation, and it confirms nothing new.
    again = confirm(client, order, note='Customer agreed', request_id=request_id, version=a)
    assert again.status_code == 201 and again.json()['replayed'] is True and again.json()['short_confirmed'] is None
    # The same number with the comparison of today was never confirmed.
    other = confirm(client, order, note='Customer agreed', request_id=request_id, version=b['version'])
    assert other.status_code == 409 and code(other) == 'REQUEST_ID_USED'
    assert look(client, order)['short_confirmed'] is None
    fresh = confirm(client, order, note='Customer agreed', version=b['version'])
    assert fresh.status_code == 201 and fresh.json()['replayed'] is False and fresh.json()['short_confirmed']['note'] == 'Customer agreed'
    db_cursor.execute('SELECT count(*) n FROM order_pallet_confirmations WHERE sales_order_id=%s', (order['id'],))
    assert db_cursor.fetchone()['n'] == 2


def test_a_confirmation_is_old_after_the_pallets_or_the_order_change(client, db_cursor, on, order):
    first = add(client, order, 2).json()['pallets'][0]['lines'][0]['id']
    assert confirm(client, order).json()['short_confirmed']
    more = add(client, order, 1, pallet_number=2).json()
    assert more['status'] == 'short' and more['short_confirmed'] is None      # still short, by another amount
    assert confirm(client, order).json()['short_confirmed']
    # The office changes the order: the confirmation was for the old quantity.
    db_cursor.execute('UPDATE sales_order_lines SET quantity_lb=quantity_lb+25 WHERE id=%s', (order['line']['id'],))
    assert look(client, order)['short_confirmed'] is None
    db_cursor.execute('UPDATE sales_order_lines SET quantity_lb=quantity_lb-25 WHERE id=%s', (order['line']['id'],))
    assert look(client, order)['short_confirmed']                             # back to exactly what was confirmed
    assert remove(client, order, first).json()['short_confirmed'] is None


def test_nothing_else_changes(client, db_cursor, on, order, key):
    r = client.post(f"/sales-orders/{look(client, order)['order']['order_number']}/ready", headers={'X-API-Key': key}, json={'ready': False})
    assert r.status_code == 200, r.text

    def state():
        found = {}
        for table in ('transactions', 'transaction_lines', 'lots', 'sales_order_shipments', 'shipments', 'sales_order_lines', 'write_tickets'):
            db_cursor.execute(f'SELECT count(*) n FROM {table}')
            found[table] = db_cursor.fetchone()['n']
        db_cursor.execute('SELECT state, status, updated_at FROM sales_orders WHERE id=%s', (order['id'],))
        found['order'] = dict(db_cursor.fetchone())
        db_cursor.execute('SELECT id, quantity_lb, quantity_shipped_lb, line_status FROM sales_order_lines WHERE sales_order_id=%s ORDER BY id', (order['id'],))
        found['lines'] = [dict(l) for l in db_cursor.fetchall()]
        db_cursor.execute('SELECT f.ready, f.ready_at, f.note, f.updated_at FROM sales_order_flags f JOIN sales_orders so ON so.order_number=f.so_number WHERE so.id=%s', (order['id'],))
        found['ready'] = [dict(f) for f in db_cursor.fetchall()]
        db_cursor.execute('SELECT COALESCE(SUM(quantity_lb),0) lb FROM transaction_lines')
        found['stock'] = db_cursor.fetchone()['lb']
        return found

    before = state()
    entry = add(client, order, 5).json()['pallets'][0]['lines'][0]['id']
    assert remove(client, order, entry).status_code == 201
    assert add(client, order, 3).status_code == 201
    assert confirm(client, order).status_code == 201
    assert state() == before


def test_a_closed_order_takes_no_more_entries(client, db_cursor, on, order):
    entry = add(client, order, 3).json()['pallets'][0]['lines'][0]['id']
    db_cursor.execute("UPDATE sales_orders SET state='closed', state_reason='short_closed' WHERE id=%s", (order['id'],))
    for refused in (add(client, order), remove(client, order, entry), confirm(client, order)):
        assert refused.status_code == 409 and code(refused) == 'ORDER_NOT_OPEN'
    seen = look(client, order)
    assert seen['can_write'] is False and len(seen['pallets']) == 1


@pytest.mark.parametrize('table', TABLES)
@pytest.mark.parametrize('change', ['UPDATE {} SET client_request_id=client_request_id', 'DELETE FROM {}'])
def test_rows_cannot_be_changed_or_deleted(client, db_cursor, on, order, table, change):
    entry = add(client, order, 5).json()['pallets'][0]['lines'][0]['id']
    assert remove(client, order, entry).status_code == 201
    add(client, order, 3)
    assert confirm(client, order).status_code == 201
    db_cursor.execute(f'SELECT count(*) n FROM {table}')
    assert db_cursor.fetchone()['n'] >= 1
    db_cursor.execute('SAVEPOINT keep')
    with pytest.raises(Exception, match='append-only|append only'):
        db_cursor.execute(change.format(table))
    db_cursor.execute('ROLLBACK TO SAVEPOINT keep')


def test_migration_reruns_and_the_way_back_refuses_with_entries(client, db_cursor, on, order):
    db_cursor.execute(UP.read_text())
    db_cursor.execute("SELECT pg_get_constraintdef(oid) d FROM pg_constraint WHERE conname='actor_write_audit_target_table_check'")
    definition = db_cursor.fetchone()['d']
    assert all(definition.count(f"'{t}'") == 1 for t in TABLES)
    db_cursor.execute(DOWN.read_text())
    db_cursor.execute(DOWN.read_text())
    assert look(client, order)['available'] is False
    db_cursor.execute("SELECT count(*) n FROM pg_tables WHERE tablename = ANY(%s)", (list(TABLES),))
    assert db_cursor.fetchone()['n'] == 0
    db_cursor.execute(UP.read_text())
    assert add(client, order).status_code == 201
    db_cursor.execute('SAVEPOINT back')
    with pytest.raises(Exception, match='keep it'):
        db_cursor.execute(DOWN.read_text())
    db_cursor.execute('ROLLBACK TO SAVEPOINT back')
    db_cursor.execute("SELECT relrowsecurity FROM pg_class WHERE relname = ANY(%s)", (list(TABLES),))
    assert [r['relrowsecurity'] for r in db_cursor.fetchall()] == [True, True, True]


def test_the_way_back_locks_the_pallet_tables_before_the_audit_table_and_checks_after():
    """A pallet save writes its own row first and the audit row second; the way back must lock in that order."""
    sql = DOWN.read_text()
    code = '\n'.join(line for line in sql.splitlines() if not line.lstrip().startswith('--'))
    own, audit = code.index("LOCK TABLE %I IN ACCESS EXCLUSIVE MODE"), code.index('LOCK TABLE actor_write_audit IN ACCESS EXCLUSIVE MODE')
    assert code.count('LOCK TABLE') == 2 and own < audit < code.index('SELECT EXISTS') < code.index('RAISE EXCEPTION')
    assert code.count("ARRAY['order_pallet_entries', 'order_pallet_removals', 'order_pallet_confirmations']") == 2
    assert audit < code.index('FROM actor_write_audit') < code.index('DELETE FROM migration_markers')


def test_pallet_lines_from_before_a_shipment_that_stands_no_longer_count(client, db_cursor, on, shipping, key):
    order = make_order(client, db_cursor, shipping, key)                      # 4 cases
    assert add(client, order, 2).json()['status'] == 'short'
    assert confirm(client, order).status_code == 201
    ship(client, order, shipping, key, 50)                                    # those two cases left
    seen = look(client, order)
    assert product(seen, order['food']) | {'name': '', 'case_size_lb': 0} == {'case_size_lb': 0, 'product_id': order['food'], 'name': '', 'unit': 'cases',
                                                          'ordered': 2, 'on_pallets': 0, 'difference': -2}
    assert seen['status'] == 'none' and seen['pallets'] == [] and seen['short_confirmed'] is None
    assert [(e['pallet_number'], e['quantity']) for e in seen['shipped']] == [(1, 2)] and seen['next_pallet_number'] == 1
    # The rest goes on a new pallet and is compared with what is still to ship.
    assert add(client, order, 2).json()['status'] == 'matches'
    # A voided shipment did not leave: its pallet lines count again.
    db_cursor.execute('SELECT transaction_id FROM sales_order_shipments WHERE sales_order_line_id=%s', (order['line']['id'],))
    void = client.post(f"/void/{db_cursor.fetchone()['transaction_id']}", json={'reason': 'TEST wrong truck'}, headers=headers(key))
    assert void.status_code == 200, void.text
    after = look(client, order)
    assert after['shipped'] == [] and product(after, order['food'])['on_pallets'] == 4 and after['status'] == 'matches'


def test_a_confirmation_must_carry_the_comparison_the_person_saw(client, db_cursor, on, order):
    first = add(client, order, 2, request_id='three-of-four-a').json()        # pallet 1: 2 cases
    add(client, order, 1, pallet_number=2)                                    # Arturo's page shows 3 of 4
    seen = look(client, order)['version']
    entry = first['pallets'][0]['lines'][0]['id']
    assert remove(client, order, entry, who='Michael').status_code == 201     # Michael takes 2 cases out: 1 of 4
    late = confirm(client, order, version=seen)                               # Arturo's unchanged page
    assert late.status_code == 409 and code(late) == 'PALLETS_CHANGED'
    db_cursor.execute('SELECT count(*) AS n FROM order_pallet_confirmations')
    assert db_cursor.fetchone()['n'] == 0
    assert confirm(client, order).status_code == 201                          # after looking again


def test_a_confirmation_does_not_pass_to_other_pallet_lines_with_the_same_totals(client, on, order):
    first = add(client, order, 2).json()
    assert confirm(client, order).json()['short_confirmed']
    assert remove(client, order, first['pallets'][0]['lines'][0]['id']).status_code == 201
    again = add(client, order, 2, pallet_number=2, label_date=None, no_label_date=True).json()
    assert again['status'] == 'short' and again['short_confirmed'] is None    # same numbers, other pallet: ask again


def test_an_entered_case_keeps_its_weight_when_the_product_changes(client, db_cursor, on, order):
    assert add(client, order, 4).json()['status'] == 'matches'                # four 25 lb cases against 100 lb
    db_cursor.execute('SELECT case_size_lb FROM order_pallet_entries')
    assert db_cursor.fetchone()['case_size_lb'] == 25
    db_cursor.execute('UPDATE products SET case_size_lb=0 WHERE id=%s', (order['food'],))
    now = look(client, order)
    assert product(now, order['food']) | {'name': '', 'case_size_lb': 0} == {'case_size_lb': 0, 'product_id': order['food'], 'name': '', 'unit': 'lb', 'ordered': 100,
                                                          'on_pallets': 100, 'difference': 0} and now['status'] == 'matches'
    db_cursor.execute('UPDATE products SET case_size_lb=50 WHERE id=%s', (order['food'],))
    assert product(look(client, order), order['food'])['on_pallets'] == 2     # 100 lb is two 50 lb cases


def test_a_part_shipment_takes_only_what_it_shipped_from_the_oldest_pallet_lines(client, db_cursor, on, shipping, key):
    order = make_order(client, db_cursor, shipping, key)                      # 4 cases
    add(client, order, 2)
    assert add(client, order, 2, pallet_number=2).json()['status'] == 'matches'
    ship(client, order, shipping, key, 50)                                    # only two cases left
    seen = look(client, order)
    assert product(seen, order['food'])['ordered'] == 2 and product(seen, order['food'])['on_pallets'] == 2
    assert seen['status'] == 'matches' and [p['pallet_number'] for p in seen['pallets']] == [2]
    assert [(e['pallet_number'], e['quantity']) for e in seen['shipped']] == [(1, 2)]


def test_a_shipment_of_part_of_a_pallet_line_leaves_the_rest_on_the_floor(client, db_cursor, on, shipping, key):
    order = make_order(client, db_cursor, shipping, key)
    add(client, order, 3)
    ship(client, order, shipping, key, 25)                                    # one of the three cases left
    seen = look(client, order)
    [line] = seen['pallets'][0]['lines']
    assert (line['quantity'], line['on_floor']) == (3, 2) and seen['shipped'] == []
    assert product(seen, order['food']) | {'name': ''} == {
        'product_id': order['food'], 'name': '', 'case_size_lb': 25, 'unit': 'cases', 'ordered': 3, 'on_pallets': 2, 'difference': -1}


def test_the_count_means_what_the_form_showed(client, db_cursor, on, shipping, key):
    order = make_order(client, db_cursor, shipping, key, bulk_lb=100)         # coconut by the pound
    db_cursor.execute('UPDATE products SET case_size_lb=25 WHERE id=%s', (order['bulk'],))   # it gets a case size meanwhile
    late = add(client, order, 50, product_id=order['bulk'], unit='lb', case_size_lb=None)    # the page still said pounds
    assert late.status_code == 409 and code(late) == 'PRODUCT_PACKING_CHANGED'
    other = add(client, order, 1, unit='cases', case_size_lb=20)              # the page showed 20 lb cases, today 25
    assert other.status_code == 409 and code(other) == 'PRODUCT_PACKING_CHANGED'
    db_cursor.execute('SELECT count(*) AS n FROM order_pallet_entries')
    assert db_cursor.fetchone()['n'] == 0
    assert add(client, order, 2, product_id=order['bulk']).status_code == 201  # after a refresh: 2 cases


def test_removing_a_line_that_left_in_part_does_not_move_its_shipment_to_another_pallet(client, db_cursor, on, shipping, key):
    order = make_order(client, db_cursor, shipping, key, cases=5)
    first = add(client, order, 3).json()                                      # pallet 1: 3 cases
    add(client, order, 2, pallet_number=2)                                    # pallet 2: 2 cases
    ship(client, order, shipping, key, 25)                                    # one case of pallet 1 left
    assert remove(client, order, first['pallets'][0]['lines'][0]['id']).status_code == 201   # wrong label on pallet 1
    seen = add(client, order, 2, pallet_number=1, label_date=None, no_label_date=True).json()   # its 2 cases again
    assert product(seen, order['food'])['ordered'] == 4 and product(seen, order['food'])['on_pallets'] == 4
    assert seen['status'] == 'matches' and all(l['on_floor'] == l['quantity'] for p in seen['pallets'] for l in p['lines'])


def test_a_repeated_save_with_another_unit_is_not_the_same_save(client, db_cursor, on, order):
    assert add(client, order, 3, request_id='lost-answer-b28').status_code == 201      # 3 cases of 25 lb; the answer is lost
    again = add(client, order, 3, request_id='lost-answer-b28', unit='lb', case_size_lb=None)   # the page now says pounds
    assert again.status_code == 409 and code(again) == 'REQUEST_ID_USED'
    other = add(client, order, 3, request_id='lost-answer-b28', unit='cases', case_size_lb=20)
    assert other.status_code == 409 and code(other) == 'REQUEST_ID_USED'
    same = add(client, order, 3, request_id='lost-answer-b28')
    assert same.status_code == 201 and same.json()['replayed'] is True


def test_the_pages_are_told_whether_pallet_entry_is_on(client, db_cursor, people, order, key, monkeypatch):
    """The Ready check list and the order answer carry `pallet_entry`: false without migration 125 (the pages
    then show no link to the Pallets page), true with it, false on a fault."""
    import pallet_entry
    import ready_check
    from tests.test_ready_check import UP as UP_117, look as ready_list
    db_cursor.execute(UP_117.read_text())                                   # the Ready check page is on; pallet entry is not
    r = client.post(f"/sales-orders/{look_number(db_cursor, order)}/ready", headers={'X-API-Key': key}, json={'ready': True})
    assert r.status_code == 200, r.text
    detail = lambda: client.get(f"/sales/orders/{order['id']}", headers=named('Luz')).json()
    answer = lambda: client.post(f"/ready-check/{order['id']}", headers=named('Arturo'),
                                 json={'answer': 'in_ready_area', 'client_request_id': uuid4().hex})
    assert pallet_entry.entry_on(db_cursor) is False
    listed = ready_list(client)
    assert listed['available'] is True and len(listed['orders']) == 1 and listed['pallet_entry'] is False
    assert detail()['pallet_entry'] is False and answer().json()['pallet_entry'] is False
    db_cursor.execute(UP.read_text())                                        # 125
    assert pallet_entry.entry_on(db_cursor) is True
    assert ready_list(client)['pallet_entry'] is True and detail()['pallet_entry'] is True
    saved = answer()
    assert saved.status_code == 201 and saved.json()['pallet_entry'] is True
    # A fault while asking never fails either answer: the flag is false and the rest is there.
    monkeypatch.setattr(pallet_entry, 'active', lambda cur: 1 / 0)
    listed = ready_list(client)
    assert listed['pallet_entry'] is False and len(listed['orders']) == 1
    assert detail()['pallet_entry'] is False and detail()['order_id'] == order['id']
    # Asked through `api`: ready_check never imports pallet_entry (pallet_entry imports ready_check).
    assert 'api.pallet_entry.entry_on(cur)' in inspect.getsource(ready_check.register_routes)
    assert 'import pallet_entry' not in inspect.getsource(ready_check)


def look_number(cur, order):
    cur.execute('SELECT order_number FROM sales_orders WHERE id=%s', (order['id'],))
    return cur.fetchone()['order_number']
