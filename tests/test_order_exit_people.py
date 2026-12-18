"""Card A53 (Michael, 2026-12-16): Arturo cannot cancel, close or reopen a whole order, and lowering
a line to exactly what already shipped asks for a reason, kept and shown like a cancelled line's."""
import pytest

import assistant_intents
import permissions
from tests.test_actor_attribution import client, actors  # noqa: F401
from tests.test_write_tickets import headers, commit, error
from tests.test_order_tickets import catalog, create_order, create_body, prepare, prepare_raw, line_rows, order_row  # noqa: F401
from tests.test_ship_tickets import storage, shipping, ship_body, new_order  # noqa: F401
from tests.test_trusted_browsers import migrated, people  # noqa: F401
from tests.test_luz_office_limits import correction, mailed  # noqa: F401
from tests.test_order_page_edit import by_name, post, commit_as, ship_part, three_case_order, code_of

pytestmark = pytest.mark.db
ARTURO = by_name('Arturo')
WHO = 'Luz, Miriam or Michael can'
WHO_ES = 'Luz, Miriam o Michael pueden hacerlo'


def food_line(db_cursor, shipping, oid):
    return next(l for l in line_rows(db_cursor, oid) if l['product_id'] == shipping['products']['food'])


def shown(client, oid, line_id, who):
    detail = client.get(f'/sales/orders/{oid}', headers=who).json()
    return next(l for l in detail['lines'] if l['line_id'] == line_id)


# --- 1. Who ends a whole order ------------------------------------------------------------------
@pytest.mark.parametrize('path,body', [
    ('/cancel/prepare', {'reason': 'customer_cancelled'}),
    ('/cancel/prepare', {'reason': 'duplicate'}),
    ('/close/prepare', {'reason': 'short_closed'}),
    ('/close/prepare', {'reason': 'shipped_recorded'}),
    ('/close/prepare', {'reason': 'shipped_not_recorded'}),
    ('/status/prepare', {'status': 'cancelled'}),
    ('/status/prepare', {'status': 'invoiced'}),
])
def test_arturo_cannot_end_an_order(client, db_cursor, catalog, actors, people, path, body):
    oid = create_order(client, catalog, actors['office']['key'])['order_id']
    before = order_row(db_cursor, oid)
    r = post(client, f'/sales/orders/{oid}{path}', body, ARTURO)
    error(r, 403, 'PERSON_NOT_ALLOWED')
    assert WHO in r.json()['detail']['message'] and WHO_ES in r.json()['detail']['message_es']
    assert order_row(db_cursor, oid) == before


def test_arturo_cannot_reopen_an_order_and_only_michael_can(client, db_cursor, catalog, actors, people):
    oid = create_order(client, catalog, actors['office']['key'])['order_id']
    luz = by_name('Luz')
    commit_as(client, post(client, f'/sales/orders/{oid}/cancel/prepare', {'reason': 'customer_cancelled'}, luz).json(), luz)
    r = post(client, f'/sales/orders/{oid}/reopen/prepare', {}, ARTURO)
    error(r, 403, 'ROLE_NOT_ALLOWED')
    assert 'Only Michael can' in r.json()['detail']['message'] and 'Solo Michael' in r.json()['detail']['message_es']
    michael = by_name('Michael')
    commit_as(client, post(client, f'/sales/orders/{oid}/reopen/prepare', {}, michael).json(), michael)
    assert order_row(db_cursor, oid)['state'] == 'open'


def test_the_direct_routes_and_his_own_key_are_refused_too(client, db_cursor, catalog, actors, people):
    oid = create_order(client, catalog, actors['office']['key'])['order_id']
    before = order_row(db_cursor, oid)
    floor = headers(actors['floor']['key'])
    for method, path, body in [('post', '/cancel', {'reason': 'customer_cancelled', 'mode': 'commit'}),
                               ('post', '/close', {'reason': 'short_closed', 'mode': 'commit'}),
                               ('post', '/reopen', {'mode': 'commit'}), ('patch', '/status', {'status': 'cancelled'})]:
        for who in (ARTURO, floor):
            assert getattr(client, method)(f'/sales/orders/{oid}{path}', json=body, headers=who).status_code == 403, (path, who)
    r = client.patch(f'/sales/orders/{oid}/status', json={'status': 'cancelled'}, headers=floor)
    assert WHO in r.json()['detail']['message'] and WHO_ES in r.json()['detail']['message_es']
    for path, body in (('/cancel/prepare', {'reason': 'customer_cancelled'}), ('/close/prepare', {'reason': 'short_closed'}),
                       ('/status/prepare', {'status': 'cancelled'}), ('/status/prepare', {'status': 'invoiced'})):
        r = client.post(f'/sales/orders/{oid}{path}', json=body, headers=floor)
        error(r, 403, 'ROLE_NOT_ALLOWED')
        assert WHO in r.json()['detail']['message'] and WHO_ES in r.json()['detail']['message_es']
    assert order_row(db_cursor, oid) == before


def test_a_cancel_drafted_before_the_rule_cannot_be_recorded(client, db_cursor, catalog, actors, people, monkeypatch):
    oid = create_order(client, catalog, actors['office']['key'])['order_id']
    with monkeypatch.context() as before_the_rule:
        before_the_rule.setattr(permissions, 'ORDER_EXIT_ACTIONS', frozenset())
        drafts = [post(client, f'/sales/orders/{oid}{path}', body, ARTURO).json() for path, body in
                  (('/cancel/prepare', {'reason': 'customer_cancelled'}), ('/status/prepare', {'status': 'cancelled'}))]
    for draft in drafts:
        r = client.post('/tickets/' + draft['ticket'] + '/commit', headers=ARTURO,
                        json={'payload_hash': draft['payload_hash'], 'acknowledged_warnings': []})
        error(r, 403, 'PERSON_NOT_ALLOWED')
    assert order_row(db_cursor, oid)['state'] == 'open'


def test_what_the_office_page_offers_each_person(client, catalog, actors, people):
    oid = create_order(client, catalog, actors['office']['key'])['order_id']
    options = {n: client.get(f'/sales/orders/{oid}/office-options', headers=by_name(n)).json() for n in ('Arturo', 'Luz', 'Miriam', 'Michael')}
    assert 'cancelled' not in options['Arturo']['statuses'] and options['Arturo']['statuses'] == ['in_production']
    assert options['Arturo']['close_reasons'] == []
    for name in ('Arturo', 'Luz', 'Miriam', 'Michael'):
        grants = client.get('/auth/whoami', headers=by_name(name)).json()['permissions']
        may = name != 'Arturo'
        assert (grants['cancel_order'], grants['close_order'], grants['reopen_order']) == (may, may, name == 'Michael'), name
        assert grants['create_order'] and grants['mark_order_ready'] and grants['ship_order'], name
        assert ('cancelled' in options[name]['statuses']) is may


@pytest.mark.parametrize('name', ['Luz', 'Miriam', 'Michael'])
def test_luz_miriam_and_michael_still_end_an_order(client, db_cursor, shipping, actors, people, name):
    who, key = by_name(name), actors['office']['key']
    for path, body, state in (('/cancel/prepare', {'reason': 'customer_cancelled'}, 'cancelled'),
                              ('/close/prepare', {'reason': 'short_closed'}, 'closed'),
                              ('/status/prepare', {'status': 'cancelled'}, 'cancelled')):
        oid = three_case_order(client, shipping, key, path + state)
        if state == 'closed':       # closing needs a recorded shipment
            ship_part(client, shipping, key, oid, food_line(db_cursor, shipping, oid)['id'], 25)
            assert 'short_closed' in client.get(f'/sales/orders/{oid}/office-options', headers=who).json()['close_reasons']
            assert client.get(f'/sales/orders/{oid}/office-options', headers=ARTURO).json()['close_reasons'] == []
        r = post(client, f'/sales/orders/{oid}{path}', body, who)
        assert r.status_code == 200 and r.json()['can_commit'], r.text
        commit_as(client, r.json(), who)
        assert order_row(db_cursor, oid)['state'] == state


def test_arturo_creates_marks_ready_and_ships_an_order_to_completion(client, db_cursor, shipping, people):
    r = post(client, '/sales/orders/prepare', create_body(shipping, cases=3), ARTURO)
    assert r.status_code == 200, r.text
    done = client.post('/tickets/' + r.json()['ticket'] + '/commit', headers=ARTURO, json={
        'payload_hash': r.json()['payload_hash'], 'acknowledged_warnings': [w['code'] for w in r.json()['warnings'] if w.get('requires_ack')]})
    assert done.status_code == 200, done.text
    oid = done.json()['order_id']
    commit_as(client, post(client, f'/sales/orders/{oid}/ready/prepare', {'ready': True}, ARTURO).json(), ARTURO)
    db_cursor.execute('SELECT ready FROM sales_order_flags WHERE so_number=%s', (done.json()['order_number'],))
    assert db_cursor.fetchone()['ready'] is True
    draft = client.post(f'/sales/orders/{oid}/ship/prepare', json=ship_body(shipping, ship_all=True), headers=ARTURO)
    assert draft.status_code == 200 and draft.json()['can_commit'], draft.text
    shipped = client.post('/tickets/' + draft.json()['ticket'] + '/commit', headers=ARTURO, json={
        'payload_hash': draft.json()['payload_hash'],
        'acknowledged_warnings': [w['code'] for w in draft.json()['warnings'] if w.get('requires_ack')]})
    assert shipped.status_code == 200, shipped.text
    db_cursor.execute('SELECT status FROM sales_orders WHERE id=%s', (oid,))
    assert db_cursor.fetchone()['status'] == 'shipped'


@pytest.mark.parametrize('text,action', [
    ('Cancel order SO-261015-001', 'cancel_order'), ('cancela el pedido SO-261015-001', 'cancel_order'),
    ('anula el pedido 412', 'cancel_order'), ('please close the order SO-261015-001', 'close_order'),
    ('cierra el pedido de Setton', 'close_order'), ('cerrar SO-261015-001', 'close_order'),
    ('close order SO-261015-001 as shipped', 'close_order'),
    ('reopen order SO-261015-001', 'reopen_order'), ('reabre el pedido SO-261015-001', 'reopen_order'),
    ('ship SO-261015-001 and close the order', None), ('envía el pedido SO-261015-001 y cierra el pedido', None),
    ('ship order SO-261015-001', None), ('mark order SO-261015-001 ready', None),
    ('New order for Setton: 5 cases', None), ('received 5 bags of oats', None), ('cancel that', None),
])
def test_the_assistant_knows_when_a_message_ends_an_order(text, action):
    assert assistant_intents.order_end_request(text) == action


# --- 2. Dropping the rest of a line ---------------------------------------------------------------
@pytest.fixture
def partly(client, db_cursor, shipping, actors, people):
    """75 lb ordered (3 cases of 25), 50 lb shipped."""
    key = actors['office']['key']
    oid = three_case_order(client, shipping, key)
    food = food_line(db_cursor, shipping, oid)
    ship_part(client, shipping, key, oid, food['id'], 50)
    return {'oid': oid, 'line': food['id'], 'path': f"/sales/orders/{oid}/lines/{food['id']}/update/prepare"}


@pytest.mark.parametrize('name', ['Luz', 'Miriam', 'Michael'])
def test_dropping_the_rest_needs_a_reason_and_shows_it(client, db_cursor, partly, name):
    who, before = by_name(name), line_rows(db_cursor, partly['oid'])
    for body in ({}, {'reason': None}, {'reason': ''}, {'reason': '  \n '}):
        r = post(client, partly['path'], {'quantity_lb': 50, **body}, who)
        error(r, 422, 'DROP_REASON_REQUIRED')
        assert '50 lb' in r.json()['detail']['message'] and r.json()['detail']['message_es']
    assert post(client, partly['path'], {'quantity_lb': 50, 'reason': 'x' * 501}, who).status_code == 422
    assert line_rows(db_cursor, partly['oid']) == before
    draft = post(client, partly['path'], {'quantity_lb': 50, 'reason': '  Customer took two cases  '}, who).json()
    assert draft['can_commit'] and draft['draft']['dropped_rest']['dropped_lb'] == 25
    receipt = commit_as(client, draft, who)
    line = shown(client, partly['oid'], partly['line'], who)
    assert line['quantity_lb'] == 50 and line['remaining_lb'] == 0
    assert line['dropped_rest'] == {'by': name, 'reason': 'Customer took two cases', 'dropped_lb': 25,
                                    'receipt_number': receipt['receipt_number'], 'at': line['dropped_rest']['at']}
    assert line['dropped_rest']['at']
    week = client.get('/reports/weekly', headers=by_name('Michael')).json()
    change = next(r for r in week['rows'] if r['receipt_number']==receipt['receipt_number'])
    assert change['highlighted'] and change['why'][0]['code']=='DROPPED_REST'
    assert change['note']=='Customer took two cases'


def test_other_quantity_changes_ask_for_nothing_and_keep_no_reason(client, db_cursor, partly):
    luz = by_name('Luz')
    for pounds in (125, 100, 75):
        draft = post(client, partly['path'], {'quantity_lb': pounds}, luz).json()
        assert draft['can_commit'] and 'dropped_rest' not in draft['draft'], draft
        commit_as(client, draft, luz)
    receipt = commit_as(client, post(client, partly['path'], {'quantity_lb': 100, 'reason': 'typed by mistake'}, luz).json(), luz)
    db_cursor.execute('SELECT payload FROM write_tickets WHERE receipt_number=%s', (receipt['receipt_number'],))
    assert 'reason' not in db_cursor.fetchone()['payload']
    assert 'dropped_rest' not in shown(client, partly['oid'], partly['line'], luz)
    # Below what shipped is still refused, with or without a reason.
    r = post(client, partly['path'], {'quantity_lb': 25, 'reason': 'less'}, luz)
    assert code_of(r) == 'QTY_BELOW_SHIPPED_EFFECTIVE'


def test_a_line_with_nothing_shipped_never_asks(client, db_cursor, catalog, actors, people):
    order = create_order(client, catalog, actors['office']['key'], cases=3)
    r = post(client, f"/sales/orders/{order['order_id']}/lines/{order['lines'][0]['line_id']}/update/prepare", {'quantity_lb': 25}, by_name('Luz'))
    assert r.status_code == 200 and r.json()['can_commit']


def test_the_direct_route_cannot_drop_the_rest_for_anyone(client, db_cursor, partly, actors):
    before = line_rows(db_cursor, partly['oid'])
    url = f"/sales/orders/{partly['oid']}/lines/{partly['line']}/update?quantity_lb=50"
    for who in (by_name('Luz'), by_name('Michael'), headers(actors['office']['key']), headers(actors['owner']['key'])):
        r = client.patch(url, headers=who)
        error(r, 422, 'DROP_REASON_REQUIRED')
    assert line_rows(db_cursor, partly['oid']) == before
    assert client.patch(url.replace('=50', '=100'), headers=by_name('Luz')).status_code == 200


def test_a_shipment_after_the_draft_makes_it_a_drop_and_is_refused(client, db_cursor, shipping, actors, people):
    luz, key = by_name('Luz'), actors['office']['key']
    oid = three_case_order(client, shipping, key)
    line = food_line(db_cursor, shipping, oid)['id']
    draft = post(client, f'/sales/orders/{oid}/lines/{line}/update/prepare', {'quantity_lb': 50}, luz).json()
    assert draft['can_commit']
    ship_part(client, shipping, key, oid, line, 50)
    before = line_rows(db_cursor, oid)
    r = client.post('/tickets/' + draft['ticket'] + '/commit', headers=luz, json={'payload_hash': draft['payload_hash'], 'acknowledged_warnings': []})
    assert r.status_code == 409 and 'DROP_REASON_REQUIRED' in r.text, r.text
    assert line_rows(db_cursor, oid) == before


def test_saving_the_same_quantity_again_keeps_the_reason(client, db_cursor, partly):
    luz, miriam = by_name('Luz'), by_name('Miriam')
    commit_as(client, post(client, partly['path'], {'quantity_lb': 50, 'reason': 'Enough'}, luz).json(), luz)
    first = shown(client, partly['oid'], partly['line'], luz)['dropped_rest']
    for same in (50, 49.99995, 50.00004):      # all are kept as 50
        r = post(client, partly['path'], {'quantity_lb': same}, miriam)
        assert r.status_code == 200 and r.json()['can_commit'], r.text
        commit_as(client, r.json(), miriam)
        assert shown(client, partly['oid'], partly['line'], luz)['dropped_rest'] == first, same
    assert (first['by'], first['reason']) == ('Luz', 'Enough')


def test_a_correction_after_shipping_shows_only_when_it_ends_at_what_shipped(client, db_cursor, partly, mailed):
    luz, michael = by_name('Luz'), by_name('Michael')
    where = {'order_id': partly['oid'], 'line': {'id': partly['line']}}
    note = lambda: shown(client, partly['oid'], partly['line'], luz).get('dropped_rest')
    def correct(pounds, who, reason):
        r = correction(client, where, who, pounds, reason=reason)
        assert r.status_code == 200 and r.json()['can_commit'], r.text
        commit_as(client, r.json(), who)
    correct(25, luz, 'The paper says 25 lb')
    assert note() is None
    correct(50, michael, 'The paper says 50 lb after all')      # raised to what shipped: nothing dropped
    assert note() is None
    correct(75, luz, 'The paper says 75 lb'); correct(50, michael, 'The customer keeps what shipped')
    assert (note()['by'], note()['reason'], note()['dropped_lb']) == ('Michael', 'The customer keeps what shipped', 25)


def test_pounds_that_round_to_what_shipped_ask_for_the_reason_too(client, db_cursor, shipping, actors, people):
    luz, key = by_name('Luz'), actors['office']['key']
    oid = three_case_order(client, shipping, key)
    line = food_line(db_cursor, shipping, oid)['id']
    ship_part(client, shipping, key, oid, line, 50.0001)
    before = line_rows(db_cursor, oid)
    for pounds in (50.0001, 50.00005, 50.00014):       # all are kept as 50.0001
        error(post(client, f'/sales/orders/{oid}/lines/{line}/update/prepare', {'quantity_lb': pounds}, luz), 422, 'DROP_REASON_REQUIRED')
        error(client.patch(f'/sales/orders/{oid}/lines/{line}/update?quantity_lb={pounds}', headers=luz), 422, 'DROP_REASON_REQUIRED')
    assert line_rows(db_cursor, oid) == before


def test_raising_the_line_again_takes_the_note_away(client, db_cursor, partly):
    luz = by_name('Luz')
    commit_as(client, post(client, partly['path'], {'quantity_lb': 50, 'reason': 'Enough'}, luz).json(), luz)
    assert shown(client, partly['oid'], partly['line'], luz)['dropped_rest']['reason'] == 'Enough'
    r = post(client, partly['path'], {'quantity_lb': 75}, luz)
    assert r.status_code == 200 and r.json()['can_commit'], r.text
    commit_as(client, r.json(), luz)
    assert 'dropped_rest' not in shown(client, partly['oid'], partly['line'], luz)


def test_a_direct_change_after_the_drop_never_brings_the_old_note_back(client, db_cursor, partly, actors):
    luz = by_name('Luz')
    commit_as(client, post(client, partly['path'], {'quantity_lb': 50, 'reason': 'Enough'}, luz).json(), luz)
    assert shown(client, partly['oid'], partly['line'], luz)['dropped_rest']['reason'] == 'Enough'
    url = f"/sales/orders/{partly['oid']}/lines/{partly['line']}/update?quantity_lb="
    assert client.patch(url + '75', headers=luz).status_code == 200
    assert 'dropped_rest' not in shown(client, partly['oid'], partly['line'], luz)
    db_cursor.execute('SELECT transaction_id FROM sales_order_shipments WHERE sales_order_line_id=%s', (partly['line'],))
    void = client.post(f"/void/{db_cursor.fetchone()['transaction_id']}", headers=headers(actors['owner']['key']), json={'reason': 'Wrong lot on the truck'})
    assert void.status_code == 409, void.text
    assert void.json()['detail']['error_code'] == 'SHIP_ORDER_REVIEW'
    assert 'dropped_rest' not in shown(client, partly['oid'], partly['line'], luz)
    # Historical data can already contain a void after a direct edit.
    # Seed that past event to retain the original note regression check.
    db_cursor.execute("""INSERT INTO ledger_corrections
        (target_table,target_id,event_type,previous_values,replacement_values,reason,operator_id)
        SELECT 'transactions',t.id,'void',t.effective_record,
               t.effective_record || '{"status":"voided"}'::jsonb,'Legacy correction','Test owner'
        FROM ledger_current_transactions t JOIN sales_order_shipments s ON s.transaction_id=t.id
        WHERE s.sales_order_line_id=%s AND t.effective_status='posted'""",(partly['line'],))
    assert db_cursor.rowcount == 1
    r = post(client, partly['path'], {'quantity_lb': 50}, luz)     # nothing is shipped now: an ordinary change
    assert r.status_code == 200 and r.json()['can_commit'] and 'dropped_rest' not in r.json()['draft'], r.text
    commit_as(client, r.json(), luz)
    assert 'dropped_rest' not in shown(client, partly['oid'], partly['line'], luz)


def test_lines_cancelled_before_reasons_still_say_none_was_recorded(client, db_cursor, catalog, actors):
    order = create_order(client, catalog, actors['office']['key'])
    line = order['lines'][1]['line_id']
    db_cursor.execute("UPDATE sales_order_lines SET line_status='cancelled' WHERE id=%s", (line,))
    row = shown(client, order['order_id'], line, headers(actors['office']['key']))
    assert row['cancelled'] is None and 'dropped_rest' not in row
