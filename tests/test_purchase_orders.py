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

def finish(client, po, h):
    result = client.post(PATH, json={'purchase': dict(po, finish=True)}, headers=h)
    assert result.status_code == 200, result.text
    return read_order(client, po, h)


def read_order(client, po, h):
    response = client.get(PATH, params={'order': po['id'], 'batch': 1}, headers=h)
    assert response.status_code == 200, response.text
    return response.json()['orders'][0]


def change(row, **kwargs):
    return dict(id=row['id'], version=row['version'], operation='edit', number=row['form']['number'],
                expected=row['form']['expected'],
                quantities={str(i['id']): i['quantity'] for i in row['form']['items'] if i['status']=='open'}) | kwargs


def test_cancel_mixed_stale_retry_history(client, po, actors, delivery, db_cursor):
    office, floor = [headers(actors[r]['key']) for r in ('office','floor')]
    po['form']['items'][0]['quantity'] = '100'
    third = seed(db_cursor)
    po['form']['items'].append(dict(product=third['product_id'], unit='lb', quantity='50'))
    original = finish(client, po, office)
    assert original['status'] == 'open'
    stale = change(original, operation='cancel')
    assert client.post(PATH, json=stale, headers=floor).status_code == 403
    receive(client, delivery, actors['floor']['key'], po_number=po['form']['number'])
    assert client.post(PATH, json=stale, headers=office).status_code == 409
    partial = read_order(client, po, office)
    assert partial['status'] == 'partial' and partial['states'] == ['open']*3
    receive(client, third | {'supplier_id': delivery['supplier_id']}, actors['floor']['key'],
            po_number=po['form']['number'])
    latest = read_order(client, po, office)
    assert latest['states'] == ['open','open','closed']
    request = change(latest, operation='cancel', note='Truck was short')
    assert client.post(PATH, json=request, headers=office).status_code == 200
    assert client.post(PATH, json=request, headers=office).status_code == 409
    result = read_order(client, po, office)
    assert result['states'] == ['closed','cancelled','closed'] and result['status'] == 'closed'
    assert [result[k] for k in ('saved_at','finished_at')] == [original[k] for k in ('saved_at','finished_at')]
    event, = result['form']['history']
    assert event['actor_id'] == actors['office']['id'] and event['note'] == request['note']
    assert len(event['changes']) == 2
    assert 'history' not in read_order(client, po, floor)['form']
    db_cursor.execute('SELECT auto_closed_at FROM expected_receipts WHERE id=%s',(result['form']['items'][0]['id'],))
    assert db_cursor.fetchone()['auto_closed_at'] is None


def test_edit_and_old_routes(client, po, actors, delivery, db_cursor):
    from tests.test_receive_po_matching import order
    h = headers(actors['office']['key'])
    po['form']['items'][0]['quantity'] = '100'
    first = finish(client, po, h)
    a,b = [i['id'] for i in first['form']['items']]
    receive(client, delivery, actors['floor']['key'], order_id=a)
    old = f'/expected-receipts/{a}'
    assert client.get(old,headers=h).json()['purchase_id'] == po['id']
    for bad in [dict(reference_number='Different'),dict(expected_qty=49),dict(status='cancelled')]:
        assert client.patch(old,json=bad,headers=h).status_code in (409,422)
    assert client.patch(f'/expected-receipts/{b}',json=dict(status='cancelled'),headers=h).status_code==200
    current = read_order(client,po,h)
    edit = change(current,expected='2027-04-05',number='QP-9402')
    for too_small in ('0', '49'):
        edit['quantities'][str(a)] = too_small
        refused = client.post(PATH, json=edit, headers=h)
        assert refused.status_code == 422 and '50 lb' in refused.text
    edit['quantities'][str(a)]='70'
    order(db_cursor,delivery,'DUPLICATE')
    assert client.post(PATH,json=edit|dict(number=' duplicate '),headers=h).status_code==409
    assert client.post(PATH,json=edit,headers=h).status_code==200
    assert client.post(PATH,json=edit,headers=headers(actors['owner']['key'])).status_code==409
    after=read_order(client,po,h)
    one,two=after['form']['items']
    assert one['number']==two['number']=='QP-9402'
    assert one['expected']=='2027-04-05' and two['expected']=='2027-03-02'
    assert one['total']=='70' and two['status']=='cancelled'
    assert client.post(PATH,json=change(after,quantities={str(a):'50'}),headers=h).status_code==200
    assert read_order(client,po,h)['states']==['closed','cancelled']


@pytest.mark.parametrize('undo',['undo','void','keep'])
def test_late_delivery(client, db_cursor, po, actors, delivery, undo):
    from tests.test_purchase_requests import void
    h = headers(actors['office']['key'])
    po['form']['items'][0]['quantity']='120'
    before=finish(client,po,h)
    er=before['form']['items'][0]['id']
    _,saved=receive(client,delivery,actors['floor']['key'])
    txn=saved['transaction_id']
    link=client.post(f'/receive/{txn}/link',json={'expected_receipt_id':er},headers=h).json()
    assert read_order(client,po,h)['status']=='partial'
    if undo=='undo':
        assert client.post(f"/receive/links/{link['link_id']}/undo",json={'note':'Wrong order'},headers=h).status_code==200
    elif undo=='void':
        assert void(client,txn).status_code==200
    current=read_order(client,po,h)
    assert client.post(PATH,json=change(current,operation='cancel'),headers=h).status_code==200
    assert read_order(client,po,h)['status']==('closed' if undo=='keep' else 'cancelled')


def test_pack_weight_proof_and_conflict(client,po,actors,delivery,db_cursor):
    from tests.test_purchase_requests import void
    h=headers(actors['office']['key'])
    item=po['form']['items'][0]
    product=item['product']
    def options():
        return client.get(PATH,params={'product':product},headers=h).json()
    def deliver(weight):
        return receive(client,delivery,actors['floor']['key'],case_size_lb=weight,lot_code=uuid4().hex[:12],
                       bol_reference=uuid4().hex[:12])[1]['transaction_id']
    assert options()['suggestions']=={}
    deliver(1)
    txn=deliver(25)
    assert options()['suggestions']['cases']['weight']=='25'
    assert void(client,txn).status_code==200
    assert options()['suggestions']=={}
    db_cursor.execute('UPDATE products SET case_size_lb=10,bags_per_case=2 WHERE id=%s',(product,))
    assert options()['suggestions']['boxes']==dict(weight='10',source='product')
    assert 'bags' not in options()['suggestions']
    deliver(30)
    proof=options()['suggestions']['cases']
    assert proof['weight']=='30' and proof['source'].startswith('delivery:')
    item.update(unit='cases',quantity='10',weight='30')
    assert client.post(PATH,json=dict(po,finish=True),headers=h).status_code==422
    item['confirmation']=dict(proof,product=product,unit='boxes')
    assert client.post(PATH,json=dict(po,finish=True),headers=h).status_code==422
    item['confirmation']['unit']='cases'
    deliver(20)
    assert options()['suggestions']=={}
    stale = client.post(PATH, json=dict(po, finish=True), headers=h)
    assert stale.status_code == 422
    detail = stale.json()['detail']
    assert detail['error_code'] == 'PURCHASE_WEIGHT_CHANGED' and detail['line'] == 1
    assert 'Line 1' in detail['message'] and 'Línea 1' in detail['message_es']
    item['confirmation']['source']='typed'
    row=finish(client,po,h)
    line=row['form']['items'][0]
    assert line['total']=='300' and line['confirmation']==item['confirmation']
    edit=change(row)
    edit['quantities'][str(line['id'])]='3'
    assert client.post(PATH,json=edit,headers=h).status_code==200
    assert read_order(client,po,h)['form']['items'][0]['total']=='90'


def test_purchase_request_returns_after_cancellation(client,po,actors,db_cursor,delivery,monkeypatch):
    from tests.test_purchase_requests import MIGRATION, made, one
    monkeypatch.setenv('PERSON_SELECT_ENABLED','1')
    db_cursor.execute(MIGRATION.read_text())
    request=made(client,delivery)
    h=headers(actors['office']['key'])
    row=finish(client,po,h)
    assert one(client,request['id'])['status']=='ordered'
    assert client.post(PATH,json=change(row,operation='cancel'),headers=h).status_code==200
    assert one(client,request['id'])['status']=='not_ordered'


def test_by_product_confirmation_cannot_cancel_an_edited_line(client, po, actors):
    from tests.test_receive_po_matching import office_ticket, commit
    key = actors['office']['key']
    h = headers(key)
    row = finish(client, po, h)
    line = row['form']['items'][0]
    path = f"/expected-receipts/{line['id']}/cancel/prepare"
    ticket = office_ticket(client, path, {}, key)
    assert ticket['can_commit']
    draft = ticket['draft']
    assert draft['single_product'] is True
    assert 'status' not in draft['expected_receipt']
    assert draft['summary'] == 'This product will be cancelled when you click the button below.'
    assert client.post(PATH, json=change(row, number='NEW-PO'), headers=headers(actors['owner']['key'])).status_code == 200
    assert commit(client, ticket, key).status_code == 409
    assert read_order(client, po, h)['states'] == ['open', 'open']
    assert commit(client, office_ticket(client, path, {}, key), key).status_code == 200
    updated = read_order(client, po, h)
    assert updated['states'] == ['cancelled', 'open']
    assert len(updated['form']['history']) == 2


@pytest.mark.parametrize('number', ['TEST-PO-GROUP4', 'TEST-DEC23'])
def test_old_draft_and_finished_order(client, po, db_cursor, actors, number):
    from psycopg2.extras import Json
    h = headers(actors['office']['key'])
    form = po['form']
    form.update(number=number)
    item = form['items'][0]
    item.update(quantity='2', unit='cases')
    db_cursor.execute("""INSERT INTO purchase_orders(id,revision,form,saved_by)
                         VALUES (%s,1,%s,%s)""", (po['id'], Json(form), actors['office']['id']))
    po['revision'] = 1
    assert read_order(client, po, h)['form'] == form
    assert client.post(PATH, json=dict(po, finish=True), headers=h).status_code == 422
    item.update(weight='30', confirmation=dict(weight='30', source='typed', product=item['product'], unit='cases'))
    finish(client, po, h)
    # A finished order saved by the previous server has the original conversion only.
    db_cursor.execute("""UPDATE purchase_orders SET form=form #- '{items,0,weight}' #- '{items,0,confirmation}'
                         WHERE id=%s""", (po['id'],))
    row = read_order(client, po, h)
    assert row['form']['items'][0]['factor'] == '30'
    db_cursor.execute('UPDATE expected_receipts SET expected_qty=55 WHERE id=%s',
                      (row['form']['items'][0]['id'],))
    row = read_order(client, po, h)
    assert client.post(PATH, json=change(row, expected='2027-05-05'), headers=h).status_code == 200
    row = read_order(client, po, h)
    assert row['form']['items'][0]['total'] == '55'
    assert client.post(PATH, json=change(row, operation='cancel'), headers=h).status_code == 200
    listed = client.get(PATH, headers=headers(actors['floor']['key'])).json()['orders'][0]
    assert listed['form']['number'] == number and listed['status'] == 'cancelled'
    assert not {'note','history'}.intersection(listed['form'])


def test_closed_line_gets_new_number_only(client, po, db_cursor, actors, delivery):
    h = headers(actors['owner']['key'])
    row = finish(client, po, h)
    receive(client, delivery, actors['floor']['key'], order_id=row['form']['items'][0]['id'])
    current = read_order(client, po, h)
    assert current['states'] == ['closed','open']
    edit = change(current, number='NEW-PO', expected='2027-04-01')
    assert client.post(PATH, json=edit, headers=h).status_code == 200
    closed, opened = read_order(client, po, h)['form']['items']
    assert closed == current['form']['items'][0] | {'number': 'NEW-PO'}
    assert opened['number'] == 'NEW-PO' and opened['expected'] == '2027-04-01'


def test_each_has_no_weight_or_pack_choices(client, po, db_cursor, actors):
    h = headers(actors['office']['key'])
    item = po['form']['items'][0]
    db_cursor.execute("UPDATE products SET uom='each' WHERE id=%s", (item['product'],))
    options = client.get(PATH, params={'product': item['product']}, headers=h).json()
    assert options == dict(units=['each'], suggestions={})
    assert client.post(PATH, json=dict(po, finish=True), headers=h).status_code == 422
    item.update(unit='each', quantity='10')
    row = finish(client, po, h)
    saved = row['form']['items'][0]
    assert saved['unit'] == 'each' and saved['total'] == '10' and not saved['confirmation']
    choices = client.get('/receive/open-orders', params=dict(
        product_id=item['product'], supplier_id=po['form']['supplier']), headers=headers(actors['floor']['key']))
    assert choices.json()['orders'][0]['each'] is True
