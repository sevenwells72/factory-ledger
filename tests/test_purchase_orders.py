from pathlib import Path
from uuid import uuid4

import pytest
from tests.test_receive_po_matching import (actors, client, delivery, headers, migrated, oats,
                                            on, people, receive, seed, storage)

pytestmark = pytest.mark.db
UP = Path('migrations/122_purchase_orders.sql').read_text()
DOWN = Path('migrations/down/122_purchase_orders_down.sql').read_text()
PATH = '/purchase-orders'


@pytest.fixture
def po(db_cursor, oats, delivery):
    db_cursor.execute(UP)
    return dict(id=str(uuid4()), revision=0, form=dict(
        supplier=delivery['supplier_id'], buyer='Avery Lake', channel='phone', number='QP-9401',
        expected='2027-03-02', note='Test order', items=[
            dict(product=delivery['product_id'], quantity='50', unit='lb'),
            dict(product=oats['product_id'], quantity='800', unit='oz', oats='yoshon')]))


def test_draft_access_blank_unmatched_and_stale(client, po, actors, db_cursor):
    office, floor = [headers(actors[r]['key']) for r in ('office','floor')]
    empty = dict(po, form={})
    assert client.post(PATH, json=empty, headers=floor).status_code == 403
    assert client.post(PATH, json=empty, headers=office).status_code == 200
    assert client.get(PATH, headers=floor).json() == dict(edit=False,orders=[])
    assert client.post(PATH, json=empty, headers=office).status_code == 409
    empty.update(revision=1, form={'name':'Unresolved sample','items':[{'quantity':'ask'}]})
    assert client.post(PATH, json=empty, headers=office).status_code == 200
    response = client.get(PATH, headers=headers(actors['owner']['key'])).json()
    assert response['orders'][0]['form']['items'][0]['quantity'] == 'ask'
    db_cursor.execute('SELECT count(*) AS n FROM purchase_order_items')
    assert db_cursor.fetchone()['n'] == 0
    db_cursor.execute(DOWN)
    assert client.get(PATH, headers=office).status_code == 409
    db_cursor.execute(UP)
    assert len(client.get(PATH, headers=office).json()['orders']) == 1


@pytest.mark.parametrize('bad', ['supplier','buyer','quantity','product','unit','oats','repeat','items'])
def test_requirements_roll_back_first_line(client, actors, db_cursor, bad, po):
    f = po['form']
    if bad in f:
        del f[bad]
    elif bad == 'repeat':
        f['items'].append(f['items'][0])
    else:
        del f['items'][1][bad]
    result = client.post(PATH, json=dict(po,finish=True), headers=headers(actors['office']['key']))
    assert result.status_code == 422, result.text
    db_cursor.execute('SELECT id FROM expected_receipts WHERE reference_number=%s',(f['number'],))
    assert not db_cursor.fetchall()


def test_finish_once_receive_one_only(client, db_cursor, delivery, actors, po):
    owner = headers(actors['owner']['key'])
    assert client.post(PATH, json=po, headers=owner).status_code == 200
    po.update(revision=1,finish=True)
    r = client.post(PATH, json=po, headers=owner)
    assert r.status_code == 200, r.text
    assert client.post(PATH, json=po, headers=owner).status_code == 409
    ids = r.json()['expected']
    db_cursor.execute('SELECT expected_qty,oats_kind FROM expected_receipts WHERE id=ANY(%s) ORDER BY id',(ids,))
    assert [(r['expected_qty'],r['oats_kind']) for r in db_cursor.fetchall()] == [(50,None),(50,'yoshon')]
    key = actors['floor']['key']
    receive(client, delivery, key, po_number=po['form']['number'])
    result = client.get(PATH,headers=headers(key)).json()
    assert not result['edit']
    assert result['orders'][0]['states'] == ['closed','open']
    assert result['orders'][0]['form']['items'][1]['unit'] == 'oz'
    db_cursor.execute(DOWN)
    db_cursor.execute(UP)
    assert client.get(PATH,headers=owner).json()['orders'][0]['states'] == ['closed','open']


@pytest.mark.parametrize('first,pick', [('regular',False),('yoshon',False),('regular',True)])
def test_oats_match_only_their_own_row(client, db_cursor, actors, po, oats, first, pick):
    from tests.test_receive_po_matching import notices, er_txn
    form = po['form']
    item = form['items'][1]
    form['items'] = [item, dict(item, oats='regular', quantity='25',unit='lb'),
                     dict(item, oats='regular', quantity='400')]
    if pick:
        form['number'] = ''
    r = client.post(PATH,json=dict(po,finish=True),headers=headers(actors['office']['key']))
    assert r.status_code == 200, r.text
    y, reg = r.json()['expected']
    key = actors['floor']['key']
    lines = client.get(PATH,headers=headers(key)).json()['orders'][0]['form']['items']
    assert [i['oats'] for i in lines] == ['yoshon','regular']
    assert float(lines[1]['quantity']) == 50 and lines[1]['unit']=='lb'
    by = dict(order_id=y) if pick else dict(po_number=form['number'])
    data = dict(oats,supplier_id=form['supplier'])
    _,saved = receive(client,data,key,oats_kind=first,**by)
    assert er_txn(db_cursor,saved['transaction_id']) == (reg if first=='regular' else y)
    def states():
        return client.get(PATH,headers=headers(key)).json()['orders'][0]['states']
    expected = ['open','closed'] if first=='regular' else ['closed','open']
    assert states() == expected
    assert not notices(db_cursor,'order_oats_mismatch')
    p, extra = receive(client, data, key, oats_kind=first, lot_code='LAKE-202',bol_reference='LK-410',**by)
    assert 'ORDER_OATS_DIFFERENT' in {w['code'] for w in p['warnings']}
    assert er_txn(db_cursor,extra['transaction_id']) is None
    assert states()==expected
    assert {r['recipient_name'] for r in notices(db_cursor,'order_oats_mismatch')} == {'Luz','Michael'}
    receive(client,data,key,oats_kind='regular' if first=='yoshon' else 'yoshon',
            lot_code='LAKE-203',bol_reference='LK-411',**by)
    assert states()==['closed','closed']

@pytest.mark.parametrize('case',['quantity','number','received','privacy'])
def test_current_purchase(client,db_cursor,actors,po,delivery,case):
    h=headers(actors['office']['key'])
    floor=headers(actors['floor']['key'])
    po.update(finish=True)
    ids=client.post(PATH,json=po,headers=h).json()['expected']
    if case=='privacy':
        assert 'note' not in client.get(PATH,headers=floor).json()['orders'][0]['form']
        assert client.get(PATH,headers=h).json()['orders'][0]['form']['note']=='Test order'
        db_cursor.execute("SELECT notes FROM expected_receipts WHERE id=ANY(%s)",(ids,))
        assert not any(r['notes'] for r in db_cursor.fetchall())
        return
    db_cursor.execute("UPDATE expected_receipts SET expected_qty=40 WHERE id=ANY(%s)",(ids,))
    db_cursor.execute("UPDATE expected_receipts SET status='cancelled' WHERE id=%s",(ids[1],))
    if case=='quantity':
        row=client.get(PATH,headers=h).json()['orders'][0]
        assert row['states']==['open','cancelled']
        assert [(l['quantity'],l['unit']) for l in row['form']['items']]==[('40','lb'),('640','oz')]
        return
    if case=='received':
        receive(client,delivery,actors['floor']['key'],po_number=po['form']['number'])
    new=dict(po,id=str(uuid4()))
    assert client.post(PATH,json=new,headers=h).status_code==409
    db_cursor.execute("UPDATE expected_receipts SET status='cancelled' WHERE id=ANY(%s)",(ids,))
    assert client.post(PATH,json=new,headers=h).status_code==(409 if case=='received' else 200)


def test_discard_keeps_draft(client,db_cursor,actors,po):
    h=headers(actors['office']['key'])
    assert client.post(PATH,json=po,headers=h).status_code==200
    request=dict(po,revision=1,discard_reason='   ')
    assert client.post(PATH,json=request,headers=h).status_code==422
    request.update(discard_reason='Duplicate request',form={})
    assert client.post(PATH,json=request,headers=h).status_code==200
    assert not client.get(PATH,headers=h).json()['orders']
    db_cursor.execute("SELECT form FROM purchase_orders WHERE id=%s",(po['id'],))
    form=db_cursor.fetchone()['form']
    assert form['discard_reason']=='Duplicate request' and form['number']=='QP-9401'
    assert client.post(PATH,json=dict(po,revision=2,finish=True),headers=h).status_code==409


def test_purchase_limits(client,db_cursor,actors,po):
    h=headers(actors['office']['key'])
    for field in ('buyer','note','channel','number','name'):
        assert client.post(PATH,json=dict(po,form={field:'x'*3001}),headers=h).status_code==422
    assert client.post(PATH,json=dict(po,form={'items':[{'quantity':'2'*101}]}),headers=h).status_code==422


def test_purchase_page_limit(client,db_cursor,actors,po):
    h=headers(actors['office']['key'])
    db_cursor.execute("""INSERT INTO purchase_orders(id,revision,form,saved_by)
        SELECT gen_random_uuid(),1,'{"items":[]}'::jsonb,%s FROM generate_series(1,102)""",(actors['office']['id'],))
    a=client.get(PATH,headers=h).json()
    b=client.get(PATH+'?offset=100',headers=h).json()
    assert len(a['orders'])==100 and len(b['orders'])==2
    assert len({o['id'] for o in a['orders']+b['orders']})==102


def test_print_includes_status():
    js=Path('dashboard/purchase-orders.js').read_text()
    assert "row.lastChild.className = 'noprint'" not in js
    assert "[record.states[i]],tr).className = 'noprint'" not in js


@pytest.mark.parametrize('choice', ['', 'regular'])
def test_off_season_purchase_and_match(client, db_cursor, actors, po, oats, choice):
    from tests.test_yashan_season import MIGRATION, _off_season
    db_cursor.execute(MIGRATION.read_text())
    _off_season(client, actors)
    po['form']['items'][1]['oats'] = choice
    result = client.post(PATH, json=dict(po, finish=True), headers=headers(actors['office']['key']))
    assert result.status_code == 200, result.text
    expected = result.json()['expected'][1]
    db_cursor.execute('SELECT oats_kind FROM expected_receipts WHERE id=%s', (expected,))
    assert db_cursor.fetchone()['oats_kind'] == 'yoshon'
    _, saved = receive(client, oats | {'supplier_id': po['form']['supplier']}, actors['floor']['key'],
                       po_number=po['form']['number'], oats_kind='regular')
    assert saved['order_match']['expected_receipt_id'] == expected
