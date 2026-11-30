"""New direct shipments cannot bypass the ticket BOL rule."""
import pytest
import main
import ship_tickets
from tests.test_sales_order_state_model import client, _seed_customer, _seed_product, _seed_order, _add_line


@pytest.mark.parametrize('bol', [None, '', ' \t ', 'NO BOL', 'no bol', 'N/A', 'n/a', 'NA', 'NONE', '-'])
def test_bol_placeholder_predicate(bol):
    assert not ship_tickets.valid_bol(bol)


@pytest.mark.db
@pytest.mark.parametrize('route', ['order', 'order_alias', 'standalone', 'standalone_alias'])
@pytest.mark.parametrize('bol', [None, '', 'NO BOL', 'n/a', 'na', 'None', '-'])
def test_direct_routes_refuse_placeholders_without_posting(client, db_cursor, route, bol):
    customer, token = _seed_customer(db_cursor)
    product, _ = _seed_product(db_cursor, token, with_lot=True, stock=100)
    order, line = _seed_order(db_cursor, customer, token, status='ready')[0], None
    _add_line(db_cursor, order, product, 20)
    if route.startswith('order'):
        path = f'/sales/orders/{order}/ship' + ('/commit' if route == 'order_alias' else '')
        body = {'ship_all': True}
    else:
        db_cursor.execute('SELECT name FROM products WHERE id=%s', (product,))
        name = db_cursor.fetchone()['name']
        db_cursor.execute('SELECT name FROM customers WHERE id=%s', (customer,))
        body = {'product_name': name, 'customer_name': db_cursor.fetchone()['name'],
                'quantity_lb': 20, 'order_reference': 'TEST-ORDER', 'force_standalone': True}
        path = '/ship' + ('/commit' if route == 'standalone_alias' else '')
    if not route.endswith('alias'):
        body['mode'] = 'commit'
    if bol is not None:
        body['bol_reference'] = bol
    db_cursor.execute('SELECT count(*) AS n FROM shipments')
    before = db_cursor.fetchone()['n']
    response = client.post(path, json=body)
    assert response.status_code == 422, response.text
    assert response.json()['detail']['error_code'] == 'BOL_REQUIRED'
    assert 'real BOL number' in response.text
    db_cursor.execute('SELECT count(*) AS n FROM shipments')
    assert db_cursor.fetchone()['n'] == before


@pytest.mark.parametrize('bol', ['BOL-20261130-17', '000123', 'NA-123', 'none-42', '  A/1  '])
def test_real_bols_are_preserved(bol):
    assert ship_tickets.require_bol(bol) == bol.strip()


@pytest.mark.db
@pytest.mark.parametrize('route', ['order', 'standalone'])
def test_valid_direct_bol_is_saved_without_changing_historical_placeholder(client, db_cursor, route):
    customer, token = _seed_customer(db_cursor)
    product, _ = _seed_product(db_cursor, token, with_lot=True, stock=100)
    db_cursor.execute("INSERT INTO shipments(customer_id,shipped_at,bol_reference) VALUES (%s,clock_timestamp(),'NO BOL') RETURNING id", (customer,))
    historical = db_cursor.fetchone()['id']
    if route == 'order':
        order, _ = _seed_order(db_cursor, customer, token, status='ready')
        _add_line(db_cursor, order, product, 20)
        path = f'/sales/orders/{order}/ship/commit'
        body = {'ship_all': True}
    else:
        path = '/ship/commit'
        db_cursor.execute('SELECT name FROM products WHERE id=%s', (product,))
        name = db_cursor.fetchone()['name']
        db_cursor.execute('SELECT name FROM customers WHERE id=%s', (customer,))
        body = {'product_name': name, 'customer_name': db_cursor.fetchone()['name'],
                'quantity_lb': 20, 'order_reference': 'ORDER-REAL-BOL'}
    response = client.post(path, json=body | {'bol_reference': '  BOL-000123  '})
    assert response.status_code == 200, response.text
    data = response.json()
    db_cursor.execute('SELECT bol_reference FROM shipments WHERE id=%s', (data['shipment_id'],))
    assert db_cursor.fetchone()['bol_reference'] == 'BOL-000123'
    transaction = data['transaction_id'] if route == 'standalone' else data['lines_shipped'][0]['transaction_id']
    db_cursor.execute('SELECT bol_reference FROM transactions WHERE id=%s', (transaction,))
    assert db_cursor.fetchone()['bol_reference'] == 'BOL-000123'
    db_cursor.execute('SELECT bol_reference FROM shipments WHERE id=%s', (historical,))
    assert db_cursor.fetchone()['bol_reference'] == 'NO BOL'


def test_historical_bolless_retry_hash_still_matches_and_new_bols_are_distinct():
    old = main.ShipOrderRequest(ship_all=True)
    # Golden hash produced by the pre-BOL API, so an old receipt can still replay.
    assert main._ship_order_request_hash(7, old) == 'fd46470efe902af956bbc29727901524face4d9209c77b8966ed2bd24dd218b7'
    first = main.ShipOrderRequest(ship_all=True, bol_reference='BOL-FIRST')
    second = main.ShipOrderRequest(ship_all=True, bol_reference='BOL-SECOND')
    assert main._ship_order_request_hash(7, first) != main._ship_order_request_hash(7, second)


def test_gpt_shipping_sources_can_supply_the_real_bol():
    from pathlib import Path
    import yaml
    root = Path(__file__).resolve().parents[1]
    for file in ['openapi-gpt-v3.yaml', 'gpt-configs/schemas/openapi-floor.yaml']:
        schema = yaml.safe_load((root / file).read_text())
        for name in ['ShipRequest', 'ShipOrderRequest', 'CommitShipOrderRequest']:
            model = schema['components']['schemas'].get(name)
            if model:
                field = model['properties']['bol_reference']
                assert field['type'] == 'string' and field['maxLength'] == 200
                assert 'real BOL number' in field['description']
        if file == 'openapi-gpt-v3.yaml':
            assert sum(method in {'get','post','put','patch','delete'} for path in schema['paths'].values() for method in path) == 30
