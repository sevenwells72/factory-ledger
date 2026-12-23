from datetime import date
from pathlib import Path
from uuid import uuid4

import pytest
import receiving_form
from tests.test_receive_po_matching import (actors, client, delivery, headers, migrated, oats, on, order,
                                            people, prepare, upload, storage, photo_items)
from tests.test_receiving_form import day, match, form_row, line
from tests.test_write_tickets import commit
from tests.test_several_supplier_lots import several, listed

pytestmark = pytest.mark.db
UP = Path('migrations/123_receive_delivery.sql').read_text()
DOWN = Path('migrations/down/123_receive_delivery_down.sql').read_text()


@pytest.fixture
def truck(client, actors, oats, delivery, db_cursor):
    db_cursor.execute(UP)
    key = actors['floor']['key']
    po = 'QP-741'
    common = dict(supplier_id=delivery['supplier_id'],bol_reference='TR-503',po_number=po)
    goods = [several(delivery,'AX-34','AX-35') | common,
             oats | common | dict(oats_kind='regular',cases=3)]
    items = []
    for data in goods:
        order(db_cursor, data, po, qty=data['cases']*25)
        p = prepare(client,data,key)
        assert p['can_commit'],p['blockers']
        items.append(dict(ticket=p['ticket'],payload_hash=p['payload_hash'],
                          acknowledged_warnings=[w['code'] for w in p['warnings'] if w['requires_ack']]))
    return dict(id=str(uuid4()),items=items)


def post(client, actors, truck, status=200, role='floor'):
    r = client.post('/receive/delivery',json=truck,headers=headers(actors[role]['key']))
    assert r.status_code == status, r.text
    return r.json()


def test_one_receipt_shared_photo_independent_lots_and_void(client,actors,truck,db_cursor):
    key = actors['floor']['key']
    truck['attachment_ids'] = [upload(client,key)['id']]
    result = post(client,actors,truck)
    first, second = result['items']
    assert first['lot_id'] != second['lot_id']
    assert listed(db_cursor,first['lot_id']) == ['AX-34','AX-35']
    assert [float(r['total_lb']) for r in result['items']] == [50,75]
    assert len({r['order_match']['expected_receipt_id'] for r in result['items']}) == 2
    assert all(r['order_match']['matched'] for r in result['items'])
    again = post(client,actors,truck)
    assert again['replayed'] and again['receipt_number'] == first['receipt_number']
    rows = receiving_form.load_receipts(db_cursor,date(2026,1,1))
    group = [r for r in rows if r['bol_reference']=='TR-503']
    assert len(group)==2 and all(not r['repeated_bol'] and r['photo_owner']==first['transaction_id'] for r in group)
    def detail(item):
        return client.get('/receipts/'+item['receipt_number'],headers=headers(key)).json()
    for item in result['items']:
        receipt = detail(item)
        assert receipt['delivery']['receipt_number'] == first['receipt_number']
        assert len(receipt['delivery']['items']) == 2 and len(receipt['attachments'])==1
        assert not photo_items(db_cursor,item['transaction_id'])
    owner = actors['owner']['key']
    p = client.post(f"/void/{first['transaction_id']}/prepare",json={'reason':'Test wrong item'},headers=headers(owner))
    assert p.status_code==200,p.text
    r = commit(client,p.json(),owner,acknowledged_warnings=[w['code'] for w in p.json()['warnings']])
    assert r.status_code==200,r.text
    assert [i['effective_status'] for i in detail(second)['delivery']['items']] == ['voided','posted']
    db_cursor.execute(DOWN)
    assert len(detail(second)['delivery']['items']) == 2


def test_failed_second_line_rolls_back_stock_and_can_retry(client, actors, truck, db_cursor):
    post(client,actors,truck,409,'office')
    bad = dict(truck,items=[truck['items'][0],dict(truck['items'][1],payload_hash='0'*64)])
    assert post(client,actors,bad,409)['detail']['line'] == 2
    db_cursor.execute("SELECT id FROM transactions WHERE bol_reference='TR-503'")
    assert not db_cursor.fetchall()
    result = post(client,actors,truck)
    assert len(result['items']) == 2
    assert sum(len(photo_items(db_cursor,item['transaction_id'])) for item in result['items']) == 1
    post(client,actors,dict(truck,id=str(uuid4())),409)
    post(client,actors,dict(truck,items=list(reversed(truck['items']))),409)


@pytest.mark.parametrize('typed', ['','ZORA-001'])
def test_practice_recall_never_combines_separate_trucks(typed):
    a = dict(line(8,17,'ZORA-001',29,day(1)),bol_reference='QP-440',delivery_id='one')
    b = dict(line(9,18,'ZORA-002',30,day(1),name='Flour'),bol_reference='QP-440',delivery_id='one')
    row = form_row(day(1), typed, ['Sugar-50lbs-100','Flour-50lbs-100'], bol='QP-440',name='Sky')
    assert len(match(row,a,b)['links']) == 2
    if not typed:
        assert not match(row,a,dict(b,delivery_id='two'))['links']


@pytest.mark.parametrize('marks', [('regular','yoshon'),('yoshon','regular')])
def test_three_lines_one_purchase_two_oats_marks(client,actors,db_cursor,delivery,oats,marks):
    from tests.test_receive_po_matching import notices
    db_cursor.execute(Path('migrations/122_purchase_orders.sql').read_text())
    db_cursor.execute(UP)
    supplier = delivery['supplier_id']
    grain = dict(product=oats['product_id'],quantity='50',unit='lb')
    form = dict(supplier=supplier,buyer='River Vale',number='VL-204',items=[
        dict(grain,oats='regular'),dict(grain,oats='yoshon'),dict(grain,product=delivery['product_id'])])
    response = client.post('/purchase-orders',headers=headers(actors['office']['key']),
                           json=dict(id=str(uuid4()),revision=0,form=form,finish=True))
    assert response.status_code==200,response.text
    reg,yo,other = response.json()['expected']
    by_mark = dict(regular=reg,yoshon=yo)
    items = []
    key = actors['floor']['key']
    for i,product in enumerate([dict(oats,oats_kind=m) for m in marks]+[delivery]):
        data = dict(product,supplier_id=supplier,po_number='VL-204',bol_reference='BL-108',
                    lot_code=f'RV-{i+10}',supplier_lot_code=f'GRAIN-{i+20}',delivery_position=i)
        p = prepare(client,data,key)
        assert p['can_commit'],p['blockers']
        items.append(dict(ticket=p['ticket'],payload_hash=p['payload_hash'],
                          acknowledged_warnings=[w['code'] for w in p['warnings'] if w['requires_ack']]))
    body = dict(id=str(uuid4()),items=items)
    result = post(client,actors,body)
    assert [r['order_match']['expected_receipt_id'] for r in result['items']] == [
        by_mark[marks[0]],by_mark[marks[1]],other]
    assert not notices(db_cursor,'order_oats_mismatch')
    assert post(client,actors,body)['replayed']
    assert client.get('/purchase-orders',headers=headers(key)).json()['orders'][0]['states']==['closed']*3

def test_server_controls_add_product(client,actors,truck,db_cursor,delivery):
    for migration,active in [(UP,True),(DOWN,False)]:
        db_cursor.execute(migration)
        result=client.get('/receive/open-orders',params={'supplier_id':delivery['supplier_id']},
                          headers=headers(actors['floor']['key']))
        assert result.json()['delivery_available'] is active

@pytest.mark.parametrize('kind,no_paperwork_note', [
    ('bol', ''), ('lot_tag', ''), (None, ''), ('lot_tag', 'No paperwork came'),
])
def test_review_uses_the_actual_shared_delivery_photo(
        client,actors,db_cursor,delivery,oats,kind,no_paperwork_note):
    db_cursor.execute(UP)
    key=actors['floor']['key']
    refs=[upload(client,key,kind)['id']] if kind else []
    truck=dict(id=str(uuid4()),items=[],attachment_ids=refs)
    for i,product in enumerate([delivery,dict(oats,oats_kind='regular')]):
        data=dict(product,supplier_id=delivery['supplier_id'],bol_reference='BILL-946',
                  delivery_position=i,attachment_ids=refs,no_paperwork_note=no_paperwork_note)
        p=prepare(client,data,key)
        assert p['can_commit'],p['blockers']
        warnings={w['code'] for w in p['warnings']}
        assert ('RECEIVE_PHOTO_REQUIRED' in warnings)==(kind!='bol' and not no_paperwork_note)
        truck['items'].append(dict(ticket=p['ticket'],payload_hash=p['payload_hash'],
            acknowledged_warnings=[w['code'] for w in p['warnings'] if w['requires_ack']]))
    if refs:
        post(client,actors,dict(truck,attachment_ids=[]),409)
    result=post(client,actors,truck)
    assert post(client,actors,truck)['replayed']
    from tests.test_receive_po_matching import notices
    notice, = notices(db_cursor, 'unmatched_delivery')
    db_cursor.execute('SELECT name FROM suppliers WHERE id=%s', (delivery['supplier_id'],))
    supplier = db_cursor.fetchone()['name']
    for body in (notice['body'], notice['body_es']):
        assert supplier in body
        for product, item in zip([delivery, oats], result['items']):
            db_cursor.execute('SELECT name FROM products WHERE id=%s', (product['product_id'],))
            assert f"{db_cursor.fetchone()['name']} ({item['lot_code']})" in body
    photo_missing = kind != 'bol' and not no_paperwork_note
    assert bool(result['items'][0].get('photo_missing_exception_id')) == photo_missing
    if not photo_missing:
        assert 'Open the receipt to see the photo.' in notice['body']
        assert 'Abre el recibo para ver la foto.' in notice['body_es']
        assert notice['link'] == 'receipt.html?number=' + result['receipt_number']
    else:
        assert 'Photo due by 23:59.' in notice['body']
        assert 'Falta la foto para las 23:59.' in notice['body_es']
        assert notice['link'] == 'unmatched-deliveries.html'
    assert notice['recipient_name'] == 'Luz'
    assert sum(len(photo_items(db_cursor,item['transaction_id'])) for item in result['items'])==int(photo_missing)
    if refs:
        db_cursor.execute('SELECT transaction_id FROM attachments WHERE id=%s',(refs[0],))
        assert db_cursor.fetchone()['transaction_id']==result['items'][0]['transaction_id']


def test_same_number_on_distinct_purchases_does_not_split_truck(client, actors, truck, db_cursor):
    from tests.test_receive_po_matching import notices
    db_cursor.execute(Path('migrations/122_purchase_orders.sql').read_text())
    db_cursor.execute("SELECT id FROM expected_receipts WHERE reference_number='QP-741'")
    for line in db_cursor.fetchall():
        purchase = str(uuid4())
        db_cursor.execute("INSERT INTO purchase_orders(id,revision,form,saved_by) VALUES (%s,1,'{}',%s)",
                          (purchase, actors['office']['id']))
        db_cursor.execute("INSERT INTO purchase_order_items VALUES (%s,0,%s)", (purchase,line['id']))
    result = post(client, actors, truck)
    assert not any(row['order_match']['matched'] for row in result['items'])
    assert len(notices(db_cursor,'unmatched_delivery')) == 1


def test_two_lots_one_line_closes_on_first(client, actors, delivery, on, db_cursor):
    db_cursor.execute(UP)
    expected = order(db_cursor, delivery, 'TWO', qty=1)
    items = []
    for i in range(2):
        data = dict(delivery, delivery_position=i, po_number='TWO', lot_code=f'DEL-{i+1}')
        p = prepare(client, data, actors['floor']['key'])
        items.append(dict(ticket=p['ticket'], payload_hash=p['payload_hash'],
                          acknowledged_warnings=[w['code'] for w in p['warnings'] if w['requires_ack']]))
    result = post(client, actors, dict(id=str(uuid4()), items=items))
    assert [r['order_match']['expected_receipt_id'] for r in result['items']] == [expected, expected]


@pytest.mark.parametrize('marked,chosen', [('regular','yoshon'), ('yoshon','regular')])
@pytest.mark.parametrize('picked', [False, True])
def test_delivery_draft_keeps_oats_warning_without_pinning_match(
        client, actors, delivery, oats, db_cursor, marked, chosen, picked):
    db_cursor.execute(Path('migrations/122_purchase_orders.sql').read_text())
    db_cursor.execute(UP)
    form = dict(supplier=delivery['supplier_id'], buyer='River Vale', number='' if picked else 'OATS-204',
                items=[dict(product=oats['product_id'], quantity='50', unit='lb', oats=marked),
                       dict(product=delivery['product_id'], quantity='50', unit='lb')])
    response = client.post('/purchase-orders', headers=headers(actors['office']['key']),
                           json=dict(id=str(uuid4()), revision=0, form=form, finish=True))
    assert response.status_code == 200, response.text
    expected = response.json()['expected']
    truck = dict(id=str(uuid4()), items=[])
    for i, product in enumerate([dict(oats, oats_kind=chosen), delivery]):
        data = dict(product, supplier_id=delivery['supplier_id'], delivery_position=i,
                    bol_reference='OATS-204', po_number=form['number'])
        if picked and i == 0:
            data['order_id'] = expected[0]
        p = prepare(client, data, actors['floor']['key'])
        assert p['can_commit'], p['blockers']
        if i == 0:
            warnings = {w['code']: w for w in p['warnings']}
            warning = warnings['ORDER_OATS_DIFFERENT']
            assert warning['message'] == (f'The purchase order says {marked.title()}; the delivery says {chosen.title()}. '
                                          'FL keeps the choice and tells Luz and Michael.')
            assert warning['message_es'] == (f'El pedido de compra dice {marked.title()}; la entrega dice {chosen.title()}. '
                                             'FL guarda la elección y avisa a Luz y a Michael.')
            assert 'FL guardará la entrega sin vincular' in warnings['DELIVERY_UNMATCHED']['message_es']
            assert 'FL will save the delivery unmatched' in warnings['DELIVERY_UNMATCHED']['message']
            assert not warning['requires_ack']
            assert 'order_match' not in p['draft']
            db_cursor.execute("SELECT payload->>'expected_receipt_id' AS matched FROM write_tickets WHERE id=%s",
                              (p['ticket_id'],))
            assert db_cursor.fetchone()['matched'] is None
        truck['items'].append(dict(ticket=p['ticket'], payload_hash=p['payload_hash'],
                                   acknowledged_warnings=[w['code'] for w in p['warnings'] if w['requires_ack']]))
    result = post(client, actors, truck)
    assert [r['order_match']['expected_receipt_id'] for r in result['items']] == [None, expected[1]]


def test_picked_order_without_po_matches_both_products_on_same_purchase(client, actors, delivery, oats, db_cursor):
    db_cursor.execute(Path('migrations/122_purchase_orders.sql').read_text())
    db_cursor.execute(UP)
    form = dict(supplier=delivery['supplier_id'], buyer='River Vale', number='',
                items=[dict(product=delivery['product_id'], quantity='50', unit='lb'),
                       dict(product=oats['product_id'], quantity='50', unit='lb', oats='regular')])
    response = client.post('/purchase-orders', headers=headers(actors['office']['key']),
                           json=dict(id=str(uuid4()), revision=0, form=form, finish=True))
    assert response.status_code == 200, response.text
    expected = response.json()['expected']
    truck = dict(id=str(uuid4()), items=[])
    for i, product in enumerate([delivery, dict(oats, oats_kind='regular')]):
        data = dict(product, supplier_id=delivery['supplier_id'], delivery_position=i,
                    bol_reference='PICK-204')
        if i == 0:
            data['order_id'] = expected[0]
        p = prepare(client, data, actors['floor']['key'])
        assert p['can_commit'], p['blockers']
        truck['items'].append(dict(ticket=p['ticket'], payload_hash=p['payload_hash'],
                                   acknowledged_warnings=[w['code'] for w in p['warnings'] if w['requires_ack']]))
    result = post(client, actors, truck)
    assert [r['order_match']['expected_receipt_id'] for r in result['items']] == expected
    assert all(r['order_match']['how'] == 'picked' and r['order_match']['matched'] for r in result['items'])
    assert post(client, actors, truck)['replayed']


@pytest.mark.parametrize('closed_before_review', [False, True])
def test_closed_picked_order_saves_delivery_unmatched_with_one_notice(
        client, actors, delivery, oats, db_cursor, closed_before_review):
    from tests.test_receive_po_matching import notices
    db_cursor.execute(Path('migrations/122_purchase_orders.sql').read_text())
    db_cursor.execute(UP)
    form = dict(supplier=delivery['supplier_id'], buyer='River Vale', number='',
                items=[dict(product=delivery['product_id'], quantity='50', unit='lb'),
                       dict(product=oats['product_id'], quantity='50', unit='lb', oats='regular')])
    response = client.post('/purchase-orders', headers=headers(actors['office']['key']),
                           json=dict(id=str(uuid4()), revision=0, form=form, finish=True))
    assert response.status_code == 200, response.text
    expected = response.json()['expected']
    if closed_before_review:
        db_cursor.execute("UPDATE expected_receipts SET status='closed' WHERE id=%s", (expected[0],))
    key = actors['floor']['key']
    truck = dict(id=str(uuid4()), items=[], attachment_ids=[upload(client, key)['id']])
    for i, product in enumerate([delivery, dict(oats, oats_kind='regular')]):
        data = dict(product, supplier_id=delivery['supplier_id'], delivery_position=i,
                    bol_reference='PICK-CLOSED-204', attachment_ids=truck['attachment_ids'])
        if i == 0:
            data['order_id'] = expected[0]
        p = prepare(client, data, key)
        assert p['can_commit'], p['blockers']
        truck['items'].append(dict(ticket=p['ticket'], payload_hash=p['payload_hash'],
                                   acknowledged_warnings=[w['code'] for w in p['warnings'] if w['requires_ack']]))
    if not closed_before_review:
        db_cursor.execute("UPDATE expected_receipts SET status='closed' WHERE id=%s", (expected[0],))
    result = post(client, actors, truck)
    assert len(result['items']) == 2
    assert not any(r['order_match']['matched'] for r in result['items'])
    assert len(notices(db_cursor)) == 1
    assert notices(db_cursor)[0]['kind'] == 'unmatched_delivery'
    assert notices(db_cursor)[0]['recipient_name'] == 'Luz'
    assert post(client, actors, truck)['replayed']
    assert len(notices(db_cursor)) == 1
    db_cursor.execute('SELECT status FROM expected_receipts WHERE id=ANY(%s) ORDER BY id', (expected,))
    assert [r['status'] for r in db_cursor.fetchall()] == ['closed', 'open']


def test_late_shared_photo_for_unmatched_second_line(client, actors, truck, oats, db_cursor):
    from tests.test_receive_po_matching import notices
    db_cursor.execute("UPDATE expected_receipts SET status='closed' WHERE reference_number='QP-741' AND product_id=%s",
                      (oats['product_id'],))
    result = post(client, actors, truck)
    first, other = result['items']
    assert first['order_match']['matched'] and not other['order_match']['matched']
    item, = photo_items(db_cursor, first['transaction_id'])
    floor = actors['floor']['key']
    photo = upload(client, floor)
    response = client.post(f"/exceptions/{item['id']}/resolve",
                           json={'resolution_kind': 'photo_attached', 'note': 'photo now',
                                 'attachment_ref': photo['attachment_ref']}, headers=headers(floor))
    assert response.status_code == 200, response.text
    messages = notices(db_cursor, 'unmatched_delivery')
    assert len(messages) == 2
    assert messages[-1]['link'] == 'receipt.html?number=' + first['receipt_number']
