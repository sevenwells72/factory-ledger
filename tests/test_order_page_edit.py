"""Order page editing (Michael, 2026-12-15): add a product, cancel one line with a required reason,
only the unshipped part of a partly shipped order may change, and only Luz, Miriam and Michael
may change an order. Arturo views only. Enforced on the server."""
import pytest

import main
import permissions
from tests.test_actor_attribution import client, actors  # noqa: F401
from tests.test_write_tickets import headers, commit, error
from tests.test_order_tickets import catalog, create_order, prepare, prepare_raw, line_rows, order_row  # noqa: F401
from tests.test_ship_tickets import storage, shipping, ship_body, new_order  # noqa: F401
from tests.test_trusted_browsers import migrated, people  # noqa: F401

pytestmark = pytest.mark.db


def by_name(name):
    return {'X-FL-Person': name}


def post(client, path, body, who):
    return client.post(path, json=body, headers=who)


def commit_as(client, prepared, who):
    r = client.post('/tickets/' + prepared['ticket'] + '/commit',
                    json={'payload_hash': prepared['payload_hash'], 'acknowledged_warnings': []}, headers=who)
    assert r.status_code == 200, r.text
    return r.json()


def test_arturo_by_name_views_but_cannot_change_an_order(client, db_cursor, catalog, actors, people):
    order = create_order(client, catalog, actors['office']['key'])
    oid, line = order['order_id'], order['lines'][0]['line_id']
    arturo = by_name('Arturo')
    assert client.get(f'/sales/orders/{oid}', headers=arturo).status_code == 200
    grants = client.get('/auth/whoami', headers=arturo).json()['permissions']
    for action in permissions.ORDER_EDIT_ACTIONS:
        assert grants[action] is False, action
    before = line_rows(db_cursor, oid)
    for path, body in [('/lines/prepare', {'lines': [{'product_id': catalog['products']['bulk'], 'quantity': 5, 'unit': 'lb'}]}),
                       (f'/lines/{line}/update/prepare', {'quantity_lb': 75}),
                       (f'/lines/{line}/cancel/prepare', {'reason': 'not wanted'}),
                       ('/header/prepare', {'notes': 'x'})]:
        r = post(client, f'/sales/orders/{oid}' + path, body, arturo)
        error(r, 403, 'PERSON_NOT_ALLOWED')
        detail = r.json()['detail']
        assert detail['message'].startswith('Arturo can view orders but not change them.') and detail['message_es']
    # The direct routes the Assistant uses already refuse every name-button sign-in.
    assert client.patch(f'/sales/orders/{oid}/lines/{line}/cancel', headers=arturo).status_code == 403
    assert client.patch(f'/sales/orders/{oid}/lines/{line}/update?quantity_lb=75', headers=arturo).status_code == 403
    assert line_rows(db_cursor, oid) == before


@pytest.mark.parametrize('name', ['Luz', 'Miriam', 'Michael'])
def test_luz_miriam_and_michael_by_name_change_an_order(client, db_cursor, catalog, actors, people, name):
    order = create_order(client, catalog, actors['office']['key'], cases=3)
    oid, first, pallet = order['order_id'], order['lines'][0]['line_id'], order['lines'][1]['line_id']
    who = by_name(name)
    grants = client.get('/auth/whoami', headers=who).json()['permissions']
    assert all(grants[action] for action in permissions.ORDER_EDIT_ACTIONS)
    p = post(client, f'/sales/orders/{oid}/lines/prepare',
             {'lines': [{'product_id': catalog['products']['bulk'], 'quantity': 40, 'unit': 'lb', 'unit_price': 2.5}]}, who)
    assert p.status_code == 200, p.text
    added = commit_as(client, p.json(), who)
    assert added['lines_added'][0]['amount'] == 100
    p = post(client, f'/sales/orders/{oid}/lines/{first}/update/prepare', {'quantity_lb': 100}, who)
    assert p.status_code == 200, p.text
    commit_as(client, p.json(), who)
    p = post(client, f'/sales/orders/{oid}/lines/{pallet}/cancel/prepare', {'reason': '  Customer brings own pallets  '}, who)
    assert p.status_code == 200, p.text
    receipt = commit_as(client, p.json(), who)
    assert receipt['line_status'] == 'cancelled'
    detail = client.get(f'/sales/orders/{oid}', headers=who).json()
    cancelled = next(l for l in detail['lines'] if l['line_id'] == pallet)
    assert cancelled['line_status'] == 'cancelled'
    # Who: the tapped name, as on every receipt.
    assert cancelled['cancelled']['by'] == name and cancelled['cancelled']['reason'] == 'Customer brings own pallets'
    assert cancelled['cancelled']['receipt_number'] == receipt['receipt_number'] and cancelled['cancelled']['at']


def test_cancel_reason_is_required_and_shown_with_who_and_when(client, db_cursor, catalog, actors):
    key = actors['office']['key']
    order = create_order(client, catalog, key)
    oid, food, pallet = order['order_id'], order['lines'][0]['line_id'], order['lines'][1]['line_id']
    for body in ({}, {'reason': ''}, {'reason': '   '}):
        r = prepare_raw(client, f'/sales/orders/{oid}/lines/{pallet}/cancel/prepare', body, key)
        error(r, 422, 'CANCEL_REASON_REQUIRED')
        assert r.json()['detail']['message_es']
    assert prepare_raw(client, f'/sales/orders/{oid}/lines/{pallet}/cancel/prepare', {'reason': 'x' * 501}, key).status_code == 422
    before = client.get(f'/sales/orders/{oid}', headers=headers(key)).json()
    assert before['totals']['total_value'] == pytest.approx(60 + 37.5) and before['totals']['total_ordered_lb'] == 50
    prepared = prepare(client, f'/sales/orders/{oid}/lines/{pallet}/cancel/prepare', {'reason': 'Not needed'}, key)
    receipt = commit(client, prepared, key).json()
    detail = client.get(f'/sales/orders/{oid}', headers=headers(key)).json()
    line = next(l for l in detail['lines'] if l['line_id'] == pallet)
    assert line['line_status'] == 'cancelled'
    assert line['cancelled'] == {'by': actors['office']['name'], 'reason': 'Not needed',
                                 'receipt_number': receipt['receipt_number'], 'at': line['cancelled']['at']}
    # The cancelled line stays on the order and no longer counts in the totals.
    assert len(detail['lines']) == 2 and detail['totals']['total_value'] == pytest.approx(60)
    assert next(l for l in detail['lines'] if l['line_id'] == food).get('cancelled') is None


def test_line_cancelled_before_reasons_shows_no_reason(client, db_cursor, catalog, actors):
    key = actors['office']['key']
    order = create_order(client, catalog, key)
    oid, pallet = order['order_id'], order['lines'][1]['line_id']
    db_cursor.execute("UPDATE sales_order_lines SET line_status='cancelled' WHERE id=%s", (pallet,))
    line = next(l for l in client.get(f'/sales/orders/{oid}', headers=headers(key)).json()['lines'] if l['line_id'] == pallet)
    assert line['line_status'] == 'cancelled' and 'cancelled' in line and line['cancelled'] is None


def test_lines_of_an_order_no_longer_open_cannot_change(client, db_cursor, catalog, actors):
    key = actors['office']['key']
    order = create_order(client, catalog, key)
    oid, food = order['order_id'], order['lines'][0]['line_id']
    commit(client, prepare(client, f'/sales/orders/{oid}/cancel/prepare', {'reason': 'customer_cancelled'}, key), key)
    assert order_row(db_cursor, oid)['state'] == 'cancelled'
    for path, body in [(f'/lines/{food}/update/prepare', {'quantity_lb': 75}), (f'/lines/{food}/cancel/prepare', {'reason': 'late'})]:
        r = prepare_raw(client, f'/sales/orders/{oid}' + path, body, key)
        assert r.status_code in (200, 409), r.text
        if r.status_code == 200:
            assert r.json()['blockers'][0]['code'] == 'ORDER_NOT_OPEN'
        else:
            assert r.json()['detail']['error_code'] == 'ORDER_NOT_OPEN'


def ship_part(client, shipping, key, oid, line_id, pounds):
    r = client.post(f'/sales/orders/{oid}/ship/prepare',
                    json=ship_body(shipping, lines=[{'line_id': line_id, 'quantity_lb': pounds}]), headers=headers(key))
    assert r.status_code == 200, r.text
    done = commit(client, r.json(), key, acknowledged_warnings=[w['code'] for w in r.json()['warnings'] if w.get('requires_ack')])
    assert done.status_code == 200, done.text


def three_case_order(client, shipping, key, po=None):
    """An order of 3 cases (25 lb each, $30 a case) plus pallets, on the shipping fixture."""
    from tests.test_order_tickets import create_body
    r = client.post('/sales/orders/prepare', json=create_body(shipping, cases=3, **({'customer_po': po} if po else {})), headers=headers(key))
    assert r.status_code == 200, r.text
    done = commit(client, r.json(), key, acknowledged_warnings=[w['code'] for w in r.json()['warnings'] if w.get('requires_ack')])
    assert done.status_code == 200, done.text
    return done.json()['order_id']


def code_of(r):
    """The refusal code of a prepare (a blocker) or of a refused request (detail)."""
    body = r.json()
    if r.status_code == 200:
        return (body.get('blockers') or [{}])[0].get('code')
    detail = body.get('detail')
    return detail.get('error_code') if isinstance(detail, dict) else detail


def test_partly_shipped_line_only_the_unshipped_part_changes(client, db_cursor, shipping, actors):
    key = actors['office']['key']
    oid = three_case_order(client, shipping, key)
    lines = line_rows(db_cursor, oid)
    food = next(l for l in lines if l['product_id'] == shipping['products']['food'])
    other = next(l for l in lines if l['id'] != food['id'])
    ship_part(client, shipping, key, oid, food['id'], 30)
    base = f'/sales/orders/{oid}'
    # The shipped line cannot be cancelled; the message says how to stop the rest.
    r = prepare_raw(client, base + f"/lines/{food['id']}/cancel/prepare", {'reason': 'customer changed mind'}, key)
    assert code_of(r) == 'LINE_PARTLY_SHIPPED'
    message = r.json()['blockers'][0]['message'] if r.status_code == 200 else r.json()['detail']['message']
    assert '30 lb' in message and 'whole cases' in message
    # Its price is locked; its quantity may go down to whole cases covering what shipped, not below.
    r = prepare_raw(client, base + f"/lines/{food['id']}/update/prepare", {'unit_price': 99}, key)
    assert code_of(r) == 'LINE_PRICE_LOCKED_SHIPPED'
    r = prepare_raw(client, base + f"/lines/{food['id']}/update/prepare", {'quantity_lb': 25}, key)
    assert code_of(r) == 'QTY_BELOW_SHIPPED_EFFECTIVE', r.text   # 1 whole case, below the 30 lb shipped
    same_price = prepare(client, base + f"/lines/{food['id']}/update/prepare",
                         {'quantity_lb': 50, 'unit_price': float(food['unit_price'])}, key)
    assert same_price['can_commit'], same_price
    receipt = commit(client, same_price, key).json()
    assert receipt['quantity_lb'] == 50
    # A line with nothing shipped on the same order can still be cancelled, and products can be added.
    prepared = prepare(client, base + f"/lines/{other['id']}/cancel/prepare", {'reason': 'no pallets'}, key)
    assert commit(client, prepared, key).json()['line_status'] == 'cancelled'
    prepared = prepare(client, base + '/lines/prepare',
                       {'lines': [{'product_id': shipping['products']['bulk'], 'quantity': 10, 'unit': 'lb', 'unit_price': 3}]}, key)
    assert commit(client, prepared, key).status_code == 200


def test_a_shipment_between_prepare_and_commit_is_caught_at_commit(client, db_cursor, shipping, actors):
    key = actors['office']['key']
    oid = three_case_order(client, shipping, key)
    food = next(l for l in line_rows(db_cursor, oid) if l['product_id'] == shipping['products']['food'])
    base = f'/sales/orders/{oid}'
    cancel = prepare(client, base + f"/lines/{food['id']}/cancel/prepare", {'reason': 'customer changed mind'}, key)
    reprice = prepare(client, base + f"/lines/{food['id']}/update/prepare", {'unit_price': 31}, key)
    assert cancel['can_commit'] and reprice['can_commit']
    ship_part(client, shipping, key, oid, food['id'], 30)
    before = line_rows(db_cursor, oid)
    for prepared, code in [(cancel, 'LINE_PARTLY_SHIPPED'), (reprice, 'LINE_PRICE_LOCKED_SHIPPED')]:
        r = commit(client, prepared, key)
        assert r.status_code == 409 and code in r.text, r.text
    assert line_rows(db_cursor, oid) == before


def test_direct_routes_follow_the_same_rules(client, db_cursor, shipping, actors, people):
    key = actors['office']['key']
    oid = three_case_order(client, shipping, key)
    lines = line_rows(db_cursor, oid)
    food = next(l for l in lines if l['product_id'] == shipping['products']['food'])
    other = next(l for l in lines if l['id'] != food['id'])
    ship_part(client, shipping, key, oid, food['id'], 30)
    before = line_rows(db_cursor, oid)
    base = f'/sales/orders/{oid}'
    # Luz by name reaches the direct update route: the price of a partly shipped line stays.
    r = client.patch(base + f"/lines/{food['id']}/update?unit_price=99", headers=by_name('Luz'))
    assert r.status_code == 409 and code_of(r) == 'LINE_PRICE_LOCKED_SHIPPED', r.text
    r = client.patch(base + f"/lines/{food['id']}/update?quantity_lb=25", headers=by_name('Luz'))
    assert r.status_code == 422 and code_of(r) == 'QTY_BELOW_SHIPPED_EFFECTIVE', r.text
    # A person cancels a line where the reason is kept; the direct route has no reason.
    for line in (food, other):
        r = client.patch(base + f"/lines/{line['id']}/cancel", headers=by_name('Michael'))
        assert r.status_code == 422 and code_of(r) == 'CANCEL_REASON_REQUIRED', r.text
    # With a key (the Assistant and scripts) the partly shipped line still cannot be cancelled.
    r = client.patch(base + f"/lines/{food['id']}/cancel", headers=headers(key))
    assert r.status_code == 409 and code_of(r) == 'LINE_PARTLY_SHIPPED', r.text
    assert line_rows(db_cursor, oid) == before


def test_staff_key_and_owner_key_rules_are_unchanged(client, catalog, actors):
    # With a key, the actor's own role decides, as before: office may change orders, floor may not.
    order = create_order(client, catalog, actors['office']['key'])
    oid, line = order['order_id'], order['lines'][0]['line_id']
    error(prepare_raw(client, f'/sales/orders/{oid}/lines/{line}/update/prepare', {'quantity_lb': 75}, actors['floor']['key']),
          403, 'ROLE_NOT_ALLOWED')
    assert prepare(client, f'/sales/orders/{oid}/lines/{line}/update/prepare', {'quantity_lb': 75}, actors['office']['key'])['can_commit']


def test_person_rule_unit():
    selected = lambda name: {'id': 1, 'name': name, 'role': 'staff_selected', 'key_kind': 'actor', 'via': 'selection',
                             'trusted_browser_id': None}
    for action in permissions.ORDER_EDIT_ACTIONS:
        assert permissions.person_allowed(action, selected('Arturo')) is False
        for name in ('Luz', 'Miriam', 'Michael'):
            assert permissions.person_allowed(action, selected(name)) is True
    assert permissions.person_allowed('mark_order_ready', selected('Arturo')) is True
    # Not name-only (a key or an approved browser): the person rule does not apply.
    keyed = {'id': 1, 'name': 'Arturo', 'role': 'floor', 'key_kind': 'actor'}
    assert permissions.person_allowed('update_order_line', keyed) is True


def test_order_detail_sends_the_exact_stored_quantity(client, db_cursor, catalog, actors):
    """Codex 290-g: 1/3 of a bag stored to 28 digits reaches the page whole, as text."""
    key = actors['office']['key']
    order = create_order(client, catalog, key)
    oid, first = order['order_id'], order['lines'][0]['line_id']
    db_cursor.execute("UPDATE sales_order_lines SET ordered_quantity=1::numeric/3 WHERE id=%s RETURNING ordered_quantity", (first,))
    stored = db_cursor.fetchone()['ordered_quantity']
    line = next(l for l in client.get(f'/sales/orders/{oid}', headers=headers(key)).json()['lines'] if l['line_id'] == first)
    assert line['quantity_exact'] == str(stored) and len(line['quantity_exact']) > 18
