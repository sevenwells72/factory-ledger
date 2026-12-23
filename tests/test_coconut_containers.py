"""Coconut paperwork and ordinary receipt tickets on a disposable database."""
from pathlib import Path
from uuid import uuid4

import pytest
import main
from tests.test_purchase_orders import po, delivery, actors, client, headers, migrated, oats, on, people, storage
from tests.test_write_tickets import commit

pytestmark = pytest.mark.db
PATH = '/coconut-containers'


@pytest.fixture
def paperwork(client, db_cursor, po, actors, on, delivery):
    db_cursor.execute(Path('migrations/163_coconut_containers.sql').read_text())
    db_cursor.execute("UPDATE products SET name='Coconut '||name WHERE id=%s",(delivery['product_id'],))
    response = client.post('/purchase-orders',json=dict(po,finish=True),headers=headers(actors['office']['key']))
    assert response.status_code == 200, response.text
    return dict(request_id=str(uuid4()),expected_id=response.json()['expected'][0],reference='BOX-'+uuid4().hex,
                pounds=50,labels=[dict(code='ABC01',bags=2),dict(code='009')])


def test_paperwork_only(client, actors, paperwork, db_cursor):
    office, floor = [headers(actors[r]['key']) for r in ('office','floor')]
    assert client.post(PATH,json=paperwork,headers=floor).status_code == 403
    for labels in [[],[dict(code='A'),dict(code=' a ')],[dict(code='A',bags=0)]]:
        assert client.post(PATH,json=paperwork|dict(labels=labels),headers=office).status_code == 422
    first = client.post(PATH,json=paperwork,headers=office)
    assert first.status_code == 200, first.text
    assert client.post(PATH,json=paperwork,headers=office).json()['replayed']
    assert client.post(PATH,json=paperwork|dict(pounds=42),headers=office).status_code == 409
    assert client.post(PATH,json=paperwork|dict(request_id=str(uuid4())),headers=office).status_code == 409
    data = client.get(PATH,headers=floor).json()
    assert data['pending'][0]['labels'] == [{'code':'ABC01','bags':2},{'code':'009','bags':None}]
    assert len(data['orders']) == 1
    db_cursor.execute("SELECT 1 FROM transactions WHERE expected_receipt_id=%s",(paperwork['expected_id'],))
    assert not db_cursor.fetchone()


def arrival(client, actors, paperwork):
    office = headers(actors['office']['key'])
    key = actors['floor']['key']
    saved = client.post(PATH,json=paperwork,headers=office)
    assert saved.status_code == 200, saved.text
    path = PATH+f"/{saved.json()['id']}/prepare"
    assert client.post(path,json={},headers=office).status_code == 403
    ticket = client.post(path,json={},headers=headers(key))
    assert ticket.status_code == 200, ticket.text
    draft = ticket.json()
    assert draft['can_commit'], draft
    result = commit(client,draft,key,acknowledged_warnings=[w['code'] for w in draft['warnings'] if w['requires_ack']])
    assert result.status_code == 200, result.text
    assert commit(client,draft,key).json()['replayed']
    assert client.post(path,json={},headers=headers(key)).status_code == 409
    return result.json()


def test_arrival_one_receipt(client, actors, paperwork, db_cursor):
    result = arrival(client,actors,paperwork)
    db_cursor.execute('SELECT * FROM coconut_arrivals WHERE transaction_id=%s',(result['transaction_id'],))
    row = db_cursor.fetchone()
    assert main.lot_on_hand(db_cursor,row['lot_id']) == 50
    db_cursor.execute('SELECT supplier_lot_code FROM lot_supplier_codes WHERE lot_id=%s',(row['lot_id'],))
    assert {r['supplier_lot_code'] for r in db_cursor.fetchall()} == {'ABC01','009'}
    assert not client.get(PATH,headers=headers(actors['floor']['key'])).json()['pending']


def test_arrival_two_prepared_tickets_cannot_double_post(client, actors, paperwork, db_cursor):
    saved = client.post(PATH,json=paperwork,headers=headers(actors['office']['key'])).json()
    path = PATH+f"/{saved['id']}/prepare"
    key = actors['floor']['key']
    drafts = [client.post(path,json={},headers=headers(key)).json() for _ in range(2)]
    assert drafts[0]['ticket'] != drafts[1]['ticket']
    results = [commit(client,t,key,acknowledged_warnings=[w['code'] for w in t['warnings'] if w['requires_ack']])
               for t in drafts]
    assert results[0].status_code == 200
    assert results[1].status_code == 409
    db_cursor.execute('SELECT count(*) AS n FROM transactions WHERE expected_receipt_id=%s',(paperwork['expected_id'],))
    assert db_cursor.fetchone()['n'] == 1


from tests.test_supplier_joins import pair, record


def test_supplier_join_after_paperwork(client, paperwork, actors, pair):
    assert client.post(PATH,json=paperwork,headers=headers(actors['office']['key'])).status_code == 200
    result = record(client,pair)
    assert result.status_code == 200, result.text
    arrival(client,actors,paperwork)


def test_void_keeps_prior_link_and_allows_replacement(client, paperwork, actors, db_cursor):
    first = arrival(client,actors,paperwork)
    response = client.post('/void/'+str(first['transaction_id']),json={'reason':'Arrival recorded in error'},
                           headers=headers(actors['owner']['key']))
    assert response.status_code == 200, response.text
    db_cursor.execute("UPDATE expected_receipts SET status='open' WHERE id=%s",(paperwork['expected_id'],))
    second = arrival(client,actors,paperwork)
    assert first['transaction_id'] != second['transaction_id']
    db_cursor.execute('SELECT count(*) AS n FROM coconut_arrivals')
    assert db_cursor.fetchone()['n'] == 2
    from fastapi import HTTPException
    with pytest.raises(HTTPException,match='replacement receipt'):
        main._append_transaction_correction(db_cursor,first['transaction_id'],'restore','Restore',None,'Tester')


def test_staging_warns_arturo_only_and_keeps_work_moving(client, actors, paperwork, db_cursor):
    import ingredient_staging
    for name in ('096_adjust_destinations','116_stock_counts','160_ingredient_staging','161_staging_counts','162_staged_coconut','164_coconut_bag_checks'):
        db_cursor.execute(Path('migrations',name+'.sql').read_text())
    done = arrival(client,actors,paperwork)
    db_cursor.execute('SELECT lot_id FROM coconut_arrivals WHERE transaction_id=%s',(done['transaction_id'],))
    lot = db_cursor.fetchone()['lot_id']
    def move(label,bags,kind='stage'):
        data = dict(lot_id=lot,kind=kind,pounds=3,bag_label=label,request_id=str(uuid4()),bags=bags)
        def send(data):
            return client.post('/ingredient-staging',headers=headers(actors['floor']['key']),json=data)
        saved = send(data)
        assert saved.status_code == 200, saved.text
        assert send(data).json() == saved.json() | {'replayed':True}
        assert send(data|dict(bags=(bags or 0)+1)).status_code == 409
        return saved.json()['bag_warning']
    assert not move('ABC01',2)
    assert not move(' abc01 ',None,'return')
    assert not ingredient_staging.layers(db_cursor,lot_id=lot)
    assert not move('ABC01',2)
    assert not move('ABC01',1,'return')
    assert not move('ABC01',1)
    assert not move('009',30)
    assert move('abc01',1) == 'excess'
    assert move('NOT-LISTED',None) == 'unlisted'
    assert main.lot_on_hand(db_cursor,lot) == 50
    assert sum(r['remaining'] for r in ingredient_staging.layers(db_cursor,lot_id=lot)) == 12
    db_cursor.execute("SELECT recipient_name,body FROM notices WHERE kind='coconut_bag_check' ORDER BY id")
    warnings = db_cursor.fetchall()
    assert [r['recipient_name'] for r in warnings] == ['Arturo','Arturo']
    assert '3 bags staged, 2 arrived' in warnings[0]['body']
    assert 'NOT-LISTED' in warnings[1]['body']


def test_all_staging_undos_disable_and_preserve_populated_history(client, actors, paperwork, db_cursor):
    import ingredient_staging as stage
    names = ['160_ingredient_staging', '161_staging_counts', '162_staged_coconut',
             '163_coconut_containers', '164_coconut_bag_checks']
    for name in ['096_adjust_destinations', '116_stock_counts', *names]:
        db_cursor.execute(Path('migrations', name+'.sql').read_text())
    done = arrival(client, actors, paperwork)
    db_cursor.execute('SELECT lot_id FROM coconut_arrivals WHERE transaction_id=%s', (done['transaction_id'],))
    lot = db_cursor.fetchone()['lot_id']
    auth = headers(actors['floor']['key'])
    data = dict(lot_id=lot, kind='stage', pounds=60, bag_label='ABC01', bags=3, request_id=str(uuid4()))
    assert client.post('/ingredient-staging', headers=auth, json=data).status_code == 200
    db_cursor.execute("INSERT INTO transactions(type) VALUES ('make') RETURNING id")
    stage.consume(db_cursor, db_cursor.fetchone()['id'], [(lot, 'input', -2)])
    count = dict(request_id=str(uuid4()), snapshot=stage.snapshot(stage.layers(db_cursor)),
                 differences=[dict(lot_id=lot, bag_label='ABC01', counted_lb=8, reason='Open bag counted')])
    result = client.post('/ingredient-staging/count', headers=auth, json=count)
    assert result.status_code == 200, result.text
    tables = ['ingredient_staging', 'staging_differences', 'staging_counts', 'staging_corrections',
              'staging_exposure', 'coconut_containers', 'coconut_arrivals', 'coconut_bag_checks']
    def history():
        rows = {}
        for table in tables:
            db_cursor.execute(f'SELECT * FROM {table}')
            rows[table] = db_cursor.fetchall()
        return rows
    before = history()
    assert all(before.values())
    for name in reversed(names):
        for _ in range(2):
            db_cursor.execute(Path('migrations/down', name+'_down.sql').read_text())
        db_cursor.execute('SELECT 1 FROM migration_markers WHERE name=%s', (name,))
        assert not db_cursor.fetchone()
        assert history() == before
    for name in names:
        db_cursor.execute(Path('migrations', name+'.sql').read_text())
    assert history() == before


def test_waiting_container_cancel(client, actors, paperwork, po):
    from tests.test_purchase_orders import change, read_order
    office = headers(actors['office']['key'])
    row = read_order(client, po, office)
    assert client.post(PATH, json=paperwork, headers=office).status_code == 200
    assert client.post('/purchase-orders', json=change(row, operation='cancel'), headers=office).status_code == 409
    latest = read_order(client, po, office)
    assert latest['form']['items'][0]['containers'] == [paperwork['reference']]
    assert client.post('/purchase-orders', json=change(latest, operation='cancel'), headers=office).status_code == 200
    assert not client.get(PATH, headers=office).json()['pending']
