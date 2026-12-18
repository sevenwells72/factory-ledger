from pathlib import Path
from uuid import uuid4
import pytest
from tests.test_person_notices import actors, client, headers, items, migrated, notices_on, people, rows

pytestmark = pytest.mark.db
UP = Path('migrations/180_stock_levels.sql').read_text()
DOWN = Path('migrations/down/180_stock_levels_down.sql').read_text()


def test_dashboard_availability_follows_180_for_every_person(client, people, db_cursor):
    for migration, installed in ((DOWN, False), (UP, True), (DOWN, False)):
        db_cursor.execute(migration)
        for name in ('Michael', 'Luz', 'Arturo', 'Miriam'):
            response = client.get('/supplies/inventory', headers={'X-FL-Person': name})
            assert response.status_code == 200, response.text
            assert response.json()['stock_levels_available'] is installed
        if not installed:
            response = client.get('/stock-levels', headers={'X-FL-Person': 'Arturo'})
            assert response.status_code == 409
            assert response.json()['detail']['message'] == 'Low stock review is not available yet.'


def test_migration_can_run_down_twice(db_cursor):
    for migration in (UP, DOWN, DOWN, UP):
        db_cursor.execute(migration)
    db_cursor.execute("SELECT to_regclass('public.stock_level_proposals') AS table_name")
    assert db_cursor.fetchone()['table_name'] == 'stock_level_proposals'
    db_cursor.execute("SELECT 1 FROM migration_markers WHERE name='180_stock_levels'")
    assert db_cursor.fetchone()


def test_list_and_independent_approvals(client, actors, items, notices_on, db_cursor):
    for migration in (UP, DOWN, UP, UP):
        db_cursor.execute(migration)
        db_cursor.execute("SELECT reloptions FROM pg_class WHERE oid='public.low_stock_alerts'::regclass")
        assert "security_invoker=true" in db_cursor.fetchone()["reloptions"]
    key = lambda role: headers(actors[role]['key'])
    pid = items['ingredient']['id']
    db_cursor.execute("UPDATE products SET low_stock_threshold=30 WHERE id=%s", (pid,))
    db_cursor.execute("INSERT INTO products(name,type,uom) VALUES (%s,'packaging','each') RETURNING id",
                      (str(uuid4()),))
    box = db_cursor.fetchone()['id']
    url = '/stock-levels'
    data = dict(list_id=str(uuid4()), items=[dict(product_id=pid, amount='150'),dict(product_id=box, amount=15)])
    assert client.get(url,headers=key('office')).status_code == 403
    assert client.post(url,headers=key('owner'),json=data).status_code == 403
    for _ in range(2):
        response = client.post(url,headers=key('floor'),json=data)
        assert response.status_code == 200, response.text
    notice, = rows(db_cursor,kind='stock_levels')
    assert notice['recipient_name'] == 'Michael'
    assert client.post(url,headers=key('floor'),json=dict(data,list_id=str(uuid4()))).status_code == 409

    def read():
        return {r['id']:r for r in client.get(url,headers=key('owner')).json()['items']}

    waiting = read()
    assert waiting[pid]['current'] == 30 and waiting[box]['current'] is None
    assert waiting[box]['unit'] == 'each'
    db_cursor.execute("SELECT 1 FROM low_stock_alerts WHERE id=%s", (pid,))
    assert not db_cursor.fetchone()
    approve = url+f"/{waiting[pid]['proposal']}/approve"
    for role in ('floor','office'):
        assert client.post(approve,headers=key(role),json={'amount':123}).status_code == 403
    assert client.post(approve,headers=key('owner'),json={'amount':-1}).status_code == 422
    assert client.post(approve,headers=key('owner'),json={'amount':123}).status_code == 200
    assert client.post(approve,headers=key('owner'),json={'amount':0}).status_code == 409
    after = read()
    assert after[pid]['current'] == 123 and after[pid]['proposal'] is None
    assert after[box]['current'] is None and after[box]['proposed'] == 15
    db_cursor.execute("SELECT 1 FROM low_stock_alerts WHERE id=%s", (pid,))
    assert db_cursor.fetchone()
    assert len(rows(db_cursor,kind='stock_levels')) == 1


def test_proposal_saves_when_notices_are_off(client, actors, people, items, db_cursor):
    db_cursor.execute(UP)
    db_cursor.execute("SELECT 1 FROM migration_markers WHERE name='109_person_notices'")
    assert not db_cursor.fetchone()
    list_id = str(uuid4())
    product_id = items['ingredient']['id']
    response = client.post('/stock-levels', headers=headers(actors['floor']['key']), json={
        'list_id': list_id, 'items': [dict(product_id=product_id, amount=150)]})
    assert response.status_code == 200, response.text
    assert response.json()['saved'] == 1
    db_cursor.execute("SELECT product_id,proposed,submitted_by FROM stock_level_proposals WHERE list_id=%s",
                      (list_id,))
    assert db_cursor.fetchall() == [dict(product_id=product_id, proposed=150, submitted_by=actors['floor']['id'])]


def test_unavailable_and_invalid_lists(client, actors, notices_on, db_cursor, items):
    key = headers(actors['floor']['key'])
    assert client.get('/stock-levels',headers=key).status_code == 409
    db_cursor.execute(UP)
    for name, expected in [('batch',409), ('finished',409), ('ingredient',200)]:
        product = items[name]['id']
        result = client.post('/stock-levels',headers=key,json={
            'list_id':str(uuid4()), 'items':[dict(product_id=product,amount=0)]})
        assert result.status_code == expected
    assert len(rows(db_cursor,kind='stock_levels')) == 1
