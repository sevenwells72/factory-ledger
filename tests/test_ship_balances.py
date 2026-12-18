"""Real reviewed shipments and voids, using only a synthetic local ledger."""
from pathlib import Path
import pytest
import main

from tests.test_ship_tickets import (actors, client, commit, headers, new_order, shipping,
                                     ship_body, storage, upload)
from tests.test_trusted_browsers import people, migrated

pytestmark = pytest.mark.db
UP = Path('migrations/124_ship_balances.sql').read_text()
DOWN = Path('migrations/down/124_ship_balances_down.sql').read_text()


@pytest.fixture
def ready(client, db_cursor, actors, shipping, people):
    db_cursor.execute(Path('migrations/109_person_notices.sql').read_text())
    db_cursor.execute(UP)
    oid = new_order(client,shipping,actors['office']['key'])
    db_cursor.execute("UPDATE sales_orders SET requested_ship_date='2027-03-22' WHERE id=%s",(oid,))
    return oid


def prepare(client,cur,actors,shipping,oid,qty=25):
    key=actors['floor']['key']
    cur.execute("SELECT id FROM sales_order_lines WHERE sales_order_id=%s AND product_id=%s",
                (oid,shipping['products']['food']))
    food=cur.fetchone()['id']
    photo=upload(client,key)
    body=ship_body(shipping,lines=[dict(line_id=food,quantity_lb=qty)],attachment_ids=[photo['id']])
    r=client.post(f'/sales/orders/{oid}/ship/prepare',json=body,headers=headers(key))
    assert r.status_code==200,r.text
    return r.json()


def record(client,actors,p):
    result=commit(client,p,actors['floor']['key'],
                  acknowledged_warnings=[w['code'] for w in p['warnings'] if w.get('requires_ack')])
    assert result.status_code==200,result.text
    return result.json()


def get(cur,oid):
    cur.execute('SELECT * FROM sales_orders WHERE id=%s',(oid,))
    return cur.fetchone()


def test_confirm_once_price_units_and_links(client,db_cursor,ready,actors,shipping):
    p=prepare(client,db_cursor,actors,shipping,ready)
    w=next(w for w in p['warnings'] if w['code']=='SHIP_SHORT_SPLIT')
    assert w['requires_ack'] and '25 lb' in w['message'] and '25 lb' in w['message_es']
    assert commit(client,p,actors['floor']['key']).status_code==409
    assert main.lot_on_hand(db_cursor,shipping['lot_id'])==2000
    result=record(client,actors,p)
    assert record(client,actors,p)==dict(result,replayed=True)
    child=result['balance_order']['id']
    a,b=get(db_cursor,ready),get(db_cursor,child)
    assert a['state']=='closed' and b['state']=='open' and b['status']=='confirmed'
    for key in ('requested_ship_date','customer_id','customer_po'):
        assert a[key]==b[key] and a[key]
    db_cursor.execute("SELECT * FROM sales_order_lines WHERE sales_order_id=%s",(child,))
    lines=db_cursor.fetchall()
    assert len(lines)==1
    l=lines[0]
    assert l['quantity_lb']==25 and l['ordered_quantity']==1 and l['ordered_unit']=='cases'
    assert l['unit_price']==30 and l['amount']==30
    assert main.lot_on_hand(db_cursor,shipping['lot_id'])==1975
    for oid,other in ((ready,child),(child,ready)):
        page=client.get(f'/sales/orders/{oid}',headers=headers(actors['office']['key'])).json()
        assert page['balance_links'][0]['id']==other
        if oid==ready:
            assert page['totals']['total_ordered_lb']==50
    db_cursor.execute("SELECT body FROM notices WHERE recipient_name='Luz' AND kind='ship_balance'")
    rows=db_cursor.fetchall()
    assert len(rows)==1 and b['order_number'] in rows[0]['body'] and '25 lb' in rows[0]['body']
    cancel=client.post(f'/sales/orders/{child}/cancel/prepare',json={'reason':'customer_cancelled','note':'Test only'},
                       headers=headers(actors['office']['key']))
    assert cancel.status_code==200,cancel.text
    assert commit(client,cancel.json(),actors['office']['key']).status_code==200
    assert get(db_cursor,child)['state']=='cancelled'


@pytest.mark.parametrize('change',['none','price','shipped','after_review'])
def test_void_with_balance(client,db_cursor,ready,actors,shipping,change):
    k=actors['owner']['key']
    r=record(client,actors,prepare(client,db_cursor,actors,shipping,ready))
    child=r['balance_order']['id']
    db_cursor.execute("SELECT transaction_id FROM shipment_lines WHERE shipment_id=%s",(r['shipment_id'],))
    txn=db_cursor.fetchone()['transaction_id']
    def review():
        return client.post(f'/void/{txn}/prepare',json={'reason':'Test correction'},headers=headers(k))
    if change=='after_review':
        ticket=review().json()
    if change in ('price','after_review'):
        db_cursor.execute("UPDATE sales_order_lines SET unit_price=12 WHERE sales_order_id=%s",(child,))
    if change=='shipped':
        record(client,actors,prepare(client,db_cursor,actors,shipping,child))
    if change=='shipped':
        result=commit(client,ticket,k) if change=='after_review' else review()
        assert result.status_code==409,result.text
        assert result.json()['detail']['message_es']
        assert main.lot_on_hand(db_cursor,shipping['lot_id'])==(1950 if change=='shipped' else 1975)
        assert get(db_cursor,ready)['state']=='closed'
        return
    if change=='after_review':
        result=commit(client,ticket,k)
        assert result.status_code==200,result.text
        assert get(db_cursor,child)['state']=='cancelled' and get(db_cursor,ready)['state']=='open'
        assert main.lot_on_hand(db_cursor,shipping['lot_id'])==2000
        return
    p=review()
    assert p.status_code==200,p.text
    result=commit(client,p.json(),k)
    assert result.status_code==200,result.text
    assert commit(client,p.json(),k).json()['replayed']
    assert get(db_cursor,child)['state']=='cancelled' and get(db_cursor,ready)['state']=='open'
    assert main.lot_on_hand(db_cursor,shipping['lot_id'])==2000
    db_cursor.execute('SELECT sum(quantity_shipped_lb) AS lb FROM sales_order_lines WHERE sales_order_id=%s',(ready,))
    assert db_cursor.fetchone()['lb']==0
    db_cursor.execute(DOWN)
    db_cursor.execute(UP)
    db_cursor.execute('SELECT undone_at FROM shipment_balances WHERE original_id=%s',(ready,))
    assert db_cursor.fetchone()['undone_at']


def test_old_partial_is_not_split(client,db_cursor,ready,actors,shipping):
    db_cursor.execute(DOWN)
    record(client,actors,prepare(client,db_cursor,actors,shipping,ready,10))
    db_cursor.execute(UP)
    p=prepare(client,db_cursor,actors,shipping,ready,5)
    assert not any(w['code']=='SHIP_SHORT_SPLIT' for w in p['warnings'])
    assert 'balance_order' not in record(client,actors,p)
    assert get(db_cursor,ready)['state']=='open'


def test_changed_after_preview_is_not_split(client,db_cursor,ready,actors,shipping):
    p=prepare(client,db_cursor,actors,shipping,ready)
    db_cursor.execute("UPDATE sales_orders SET customer_po='SAMPLE-872' WHERE id=%s",(ready,))
    r=commit(client,p,actors['floor']['key'],acknowledged_warnings=[w['code'] for w in p['warnings']])
    assert r.status_code==409
    assert main.lot_on_hand(db_cursor,shipping['lot_id'])==2000

def test_missing_product_and_service_are_kept_once(client,db_cursor,ready,actors,shipping):
    cur=db_cursor
    cur.execute("""INSERT INTO sales_order_lines(sales_order_id,product_id,quantity_lb,unit_price,
                ordered_unit,ordered_quantity,amount) VALUES (%s,%s,80,1.25,'lb',80,100)""",
                (ready,shipping['products']['bulk']))
    p=prepare(client,cur,actors,shipping,ready,50)
    assert '80 lb' in next(w for w in p['warnings'] if w['code']=='SHIP_SHORT_SPLIT')['message']
    child=record(client,actors,p)['balance_order']['id']
    cur.execute("SELECT * FROM sales_order_lines WHERE sales_order_id=%s",(child,))
    row,=cur.fetchall()
    assert row['product_id']==shipping['products']['bulk'] and row['quantity_lb']==80 and row['amount']==100
    cur.execute("SELECT count(*) AS n FROM sales_order_lines WHERE sales_order_id=ANY(%s) AND product_id=%s",
                ([ready,child],shipping['products']['pallet']))
    assert cur.fetchone()['n']==1
    response=client.post(f'/sales/orders/{ready}/reopen/prepare',json={'note':'Test duplicate demand'},
                         headers=headers(actors['owner']['key']))
    assert response.status_code==409 or not response.json()['can_commit']


def test_two_physical_ship_entries_can_be_voided_separately(client,db_cursor,ready,actors,shipping):
    cur=db_cursor
    pid=shipping['products']['bulk']
    cur.execute("INSERT INTO lots(product_id,lot_code) VALUES (%s,'QP-731') RETURNING id",(pid,))
    lot=cur.fetchone()['id']
    cur.execute("INSERT INTO transactions(type) VALUES('receive') RETURNING id")
    txn=cur.fetchone()['id']
    cur.execute('INSERT INTO transaction_lines(transaction_id,product_id,lot_id,quantity_lb) VALUES(%s,%s,%s,80)',
                (txn,pid,lot))
    cur.execute("INSERT INTO sales_order_lines(sales_order_id,product_id,quantity_lb) VALUES (%s,%s,80)",(ready,pid))
    cur.execute('SELECT id,product_id FROM sales_order_lines WHERE sales_order_id=%s ORDER BY id',(ready,))
    lines=[dict(line_id=l['id'],quantity_lb=25) for l in cur.fetchall() if l['product_id']!=shipping['products']['pallet']]
    k=actors['owner']['key']
    body=ship_body(shipping,lines=lines,attachment_ids=[upload(client,k)['id']])
    body['lot_confirmations'].append(dict(lot_id=lot,method='full_code',value='QP-731'))
    r=client.post(f'/sales/orders/{ready}/ship/prepare',json=body,headers=headers(k))
    assert r.status_code==200,r.text
    p=r.json()
    r=commit(client,p,k,acknowledged_warnings=[w['code'] for w in p['warnings']])
    assert r.status_code==200,r.text
    child=r.json()['balance_order']['id']
    cur.execute("SELECT transaction_id FROM shipment_lines WHERE shipment_id=%s",(r.json()['shipment_id'],))
    txns=cur.fetchall()
    assert len(txns)==2
    for i,item in enumerate(txns):
        p=client.post(f"/void/{item['transaction_id']}/prepare",json={'reason':'Test correction'},headers=headers(k))
        assert p.status_code==200,p.text
        result=commit(client,p.json(),k)
        assert result.status_code==200,result.text
        assert bool(result.json().get('shipment_remaining')) == (i == 0)
        cur.execute("SELECT count(*) AS n FROM notices WHERE kind='shipment_void' AND recipient_name='Luz'")
        assert cur.fetchone()['n'] == i+1
        assert get(cur,ready)['status']==('partial_ship' if not i else 'confirmed')
        assert get(cur,child)['state']=='cancelled'
    assert main.lot_on_hand(cur,lot)==80
    assert main.lot_on_hand(cur,shipping['lot_id'])==2000

@pytest.mark.parametrize('changed',[False,True])
def test_staff_split_uses_shared_reconciliation_only_when_safe(client,db_cursor,ready,actors,shipping,monkeypatch,changed):
    import order_shipment_sync
    calls=[]
    real=order_shipment_sync.apply
    def track(api,cur,ctx,result,**kwargs):
        calls.append(ctx['txn'])
        return real(api,cur,ctx,result,**kwargs)
    monkeypatch.setattr(order_shipment_sync,'apply',track)
    key=actors['floor']['key']
    shipment=record(client,actors,prepare(client,db_cursor,actors,shipping,ready))
    child=shipment['balance_order']['id']
    db_cursor.execute("SELECT transaction_id FROM shipment_lines WHERE shipment_id=%s",(shipment['shipment_id'],))
    txn=db_cursor.fetchone()['transaction_id']
    path=f'/void/{txn}/prepare'
    draft=client.post(path,json={'reason':'Test correction'},headers=headers(key))
    assert draft.status_code==200,draft.text
    if changed:
        db_cursor.execute("UPDATE sales_order_lines SET quantity_lb=27 WHERE sales_order_id=%s",(child,))
    result=commit(client,draft.json(),key)
    if changed:
        assert result.status_code==409 and result.json()['detail']['error_code']=='BALANCE_CHANGED'
        retry=client.post(path,json={'reason':'Test correction'},headers=headers(key))
        assert retry.status_code==409 and retry.json()['detail']['message_es']
        assert calls==[] and get(db_cursor,child)['state']=='open'
        assert main.lot_on_hand(db_cursor,shipping['lot_id'])==1975
        db_cursor.execute("SELECT 1 FROM notices WHERE kind='shipment_void'")
        assert not db_cursor.fetchall()
    else:
        assert result.status_code==200 and calls==[txn]
        assert get(db_cursor,child)['state']=='cancelled'
        assert main.lot_on_hand(db_cursor,shipping['lot_id'])==2000
        owner=headers(actors['owner']['key'])
        restore=client.post(path,json={'reason':'Test','event_type':'restore'},headers=owner)
        assert restore.status_code==409 and restore.json()['detail']['error_code']=='SPLIT_RESTORE'
        receipt=client.get('/receipts/'+shipment['receipt_number'],headers=owner).json()
        assert 'restore' not in receipt['transactions'][0]['allowed_actions']

@pytest.mark.parametrize('change',['note','column','cancel','shipped_then_void','owner'])
def test_recover_short_shipment(client,db_cursor,ready,actors,shipping,change):
    from tests.test_order_shipment_sync import preview,approve,review_text
    cur=db_cursor
    k=actors['owner']['key']
    def ship(oid):
        r=record(client,actors,prepare(client,cur,actors,shipping,oid))
        cur.execute('SELECT transaction_id FROM shipment_lines WHERE shipment_id=%s',(r['shipment_id'],))
        return r,cur.fetchone()['transaction_id']
    first,txn=ship(ready)
    child=first['balance_order']['id']
    if change=='note':
        cur.execute("UPDATE sales_orders SET notes='blue',requested_ship_date='2028-03-16' WHERE id=%s",(child,))
    if change=='column':
        cur.execute('ALTER TABLE sales_orders ADD COLUMN future_colour text')
    if change=='cancel':
        ticket=client.post(f'/sales/orders/{child}/cancel/prepare',json={'reason':'customer_cancelled','note':'Test only'},
                           headers=headers(k))
        assert commit(client,ticket.json(),k).status_code==200
    if change=='shipped_then_void':
        second,later=ship(child)
        denied=preview(client,txn,k)
        assert denied.status_code==409 and str(later) in denied.json()['detail']['message_es']
        assert approve(client,preview(client,later,k).json(),k).status_code==200
    if change=='owner':
        cur.execute("UPDATE sales_order_lines SET quantity_lb=19 WHERE sales_order_id=%s",(child,))
        assert preview(client,txn,actors['floor']['key']).status_code==409
    p=preview(client,txn,k)
    assert p.status_code==200,p.text
    if change=='owner':
        assert '19' in review_text(p.json())
        assert commit(client,p.json(),k).status_code!=200
    r=approve(client,p.json(),k)
    assert r.status_code==200,r.text
    assert get(cur,child)['state']=='cancelled' and get(cur,ready)['state']=='open'
    if change=='cancel':
        assert get(cur,child)['state_reason']=='customer_cancelled'
    assert main.lot_on_hand(cur,shipping['lot_id'])==2000


def test_no_penny_balance(client,db_cursor,ready,actors,shipping):
    p=prepare(client,db_cursor,actors,shipping,ready,49.99)
    assert not any(w['code']=='SHIP_SHORT_SPLIT' for w in p['warnings'])
    assert 'balance_order' not in record(client,actors,p)


def test_legacy_amount(client,db_cursor,ready,actors,shipping):
    db_cursor.execute("UPDATE sales_order_lines SET ordered_quantity=NULL,ordered_unit=NULL,ordered_case_weight_lb=NULL WHERE sales_order_id=%s AND product_id=%s",(ready,shipping['products']['food']))
    child=record(client,actors,prepare(client,db_cursor,actors,shipping,ready))['balance_order']['id']
    db_cursor.execute('SELECT amount FROM sales_order_lines WHERE sales_order_id=%s',(child,))
    assert db_cursor.fetchone()['amount'] is None


def test_retained_details_in_preview_and_notice(client,db_cursor,ready,actors,shipping):
    c=db_cursor
    c.execute("INSERT INTO purchase_documents(storage_path,mime_type,file_sha256,byte_size) VALUES('file-test','application/pdf',repeat('a',64),42) RETURNING id")
    doc=c.fetchone()['id']
    c.execute("UPDATE sales_orders SET external_order_reference='EXT-76',source_document_id=%s WHERE id=%s",(doc,ready))
    c.execute("""INSERT INTO production_runs(product_id,planned_qty_lb,planned_date)
                 VALUES (%s,35,'2027-03-20') RETURNING id""",(shipping['products']['food'],))
    run=c.fetchone()['id']
    c.execute("""INSERT INTO run_coverage(run_id,sales_order_line_id,qty_lb) SELECT %s,id,35 FROM sales_order_lines
                  WHERE sales_order_id=%s AND product_id=%s""",(run,ready,shipping['products']['food']))
    c.execute('SELECT name FROM products WHERE id=%s',(shipping['products']['pallet'],))
    service=c.fetchone()['name']
    p=prepare(client,c,actors,shipping,ready)
    w=next(w for w in p['warnings'] if w['code']=='SHIP_SHORT_SPLIT')
    record(client,actors,p)
    c.execute("SELECT body,body_es FROM notices WHERE kind='ship_balance'")
    n=c.fetchone()
    for text in [w['message'],w['message_es'],n['body'],n['body_es']]:
        assert all(v in text for v in ['EXT-76',f'#{doc}',f'#{run}',service]),text
