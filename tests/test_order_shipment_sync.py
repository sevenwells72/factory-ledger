"""Real reviewed shipments and voids, using only a synthetic local ledger."""
from pathlib import Path
import pytest
import main

from tests.test_ship_tickets import (actors, client, commit, headers, new_order, shipping,
                                     ship_body, storage, upload)
from tests.test_trusted_browsers import people, migrated
from tests.test_write_tickets import isolated_database

pytestmark = pytest.mark.db

@pytest.fixture
def ready(client, db_cursor, actors, shipping, people):
    db_cursor.execute(Path('migrations/109_person_notices.sql').read_text())
    oid = new_order(client,shipping,actors['office']['key'])
    db_cursor.execute("UPDATE sales_orders SET requested_ship_date='2027-03-22' WHERE id=%s",(oid,))
    return oid


def record(client,actors,p):
    result=commit(client,p,actors['floor']['key'],
                  acknowledged_warnings=[w['code'] for w in p['warnings'] if w.get('requires_ack')])
    assert result.status_code==200,result.text
    return result.json()


def get(cur,oid):
    cur.execute('SELECT * FROM sales_orders WHERE id=%s',(oid,))
    return cur.fetchone()



def full(client, actors, shipping, oid):
    k = actors['floor']['key']
    body = ship_body(shipping, ship_all=True, attachment_ids=[upload(client,k)['id']])
    r = client.post(f'/sales/orders/{oid}/ship/prepare', json=body, headers=headers(k))
    assert r.status_code == 200, r.text
    return record(client, actors, r.json())


def amounts(cur, oid):
    cur.execute("SELECT quantity_shipped_lb FROM sales_order_lines WHERE sales_order_id=%s ORDER BY id",(oid,))
    return [row['quantity_shipped_lb'] for row in cur.fetchall()]


def service(cur, oid):
    cur.execute("""SELECT line_status, ordered_quantity FROM sales_order_lines l JOIN products p ON p.id=l.product_id
                   WHERE sales_order_id=%s AND p.is_service""", (oid,))
    r=cur.fetchone()
    assert r['ordered_quantity']==3
    return r['line_status']


def transaction(cur, r):
    cur.execute("SELECT transaction_id FROM shipment_lines WHERE shipment_id=%s ORDER BY id",(r['shipment_id'],))
    return cur.fetchone()['transaction_id']


def test_ship_void_replay_restore_and_reship(client,db_cursor,ready,actors,shipping):
    k=actors['owner']['key']
    cur=db_cursor
    txn=transaction(cur,full(client,actors,shipping,ready))
    assert amounts(cur,ready)==[50,0] and service(cur,ready)=='fulfilled'
    for i in range(2):
        r=client.post(f'/void/{txn}/prepare',json={'reason':'Test correction'},headers=headers(k))
        assert r.status_code==200,r.text
        ticket=r.json()
        r=commit(client,ticket,k)
        assert r.status_code==200,r.text
        assert commit(client,ticket,k).json()['replayed']
        assert amounts(cur,ready)==[0,0] and service(cur,ready)=='pending'
        assert get(cur,ready)['status']=='confirmed'
        assert main.lot_on_hand(cur,shipping['lot_id'])==2000
        cur.execute("SELECT count(*) AS n FROM notices WHERE recipient_name='Luz' AND kind='shipment_void'")
        assert cur.fetchone()['n']==i+1
        if not i:
            main._append_transaction_correction(cur,txn,'restore','Mistaken void',None,'Tester')
            assert get(cur,ready)['status']=='shipped' and amounts(cur,ready)==[50,0] and service(cur,ready)=='fulfilled'
    assert transaction(cur,full(client,actors,shipping,ready))!=txn
    assert amounts(cur,ready)==[50,0] and service(cur,ready)=='fulfilled'
    assert main.lot_on_hand(cur,shipping['lot_id'])==1950


@pytest.mark.parametrize('change',['closed','cancelled','edited'])
def test_changed_order_stops_even_after_preview(client,db_cursor,ready,actors,shipping,change):
    k=actors['owner']['key']
    txn=transaction(db_cursor,full(client,actors,shipping,ready))
    r=client.post(f'/void/{txn}/prepare',json={'reason':'Test correction'},headers=headers(k))
    assert r.status_code==200,r.text
    if change=='edited':
        db_cursor.execute("""INSERT INTO actor_write_audit(actor_id,operator_id,method,route,target_table,target_id)
            SELECT id,name,'PATCH','/sales/orders/{order_id}/update','sales_orders',%s FROM actors LIMIT 1""",(ready,))
    else:
        main._apply_state_change(db_cursor,get(db_cursor,ready),state=change,
            reason='shipped_recorded' if change=='closed' else 'customer_cancelled',
            note='Test decision',related_so_id=None,changed_by='Tester')
    response=commit(client,r.json(),k)
    assert response.status_code==409,response.text
    assert response.json()['detail']['message_es']
    assert amounts(db_cursor,ready)==[50,0] and service(db_cursor,ready)=='fulfilled'
    assert main.lot_on_hand(db_cursor,shipping['lot_id'])==1950


def test_two_shipments_and_two_products(db_cursor, client):
    from tests.test_sales_order_readiness import _seed_customer, _seed_order, _seed_product, _post_ship, _add_line
    cur=db_cursor
    cid,_,tag=_seed_customer(cur)
    oid,_=_seed_order(cur,cid,tag,status='shipped')
    cur.execute('INSERT INTO shipments(sales_order_id,customer_id,shipped_at) VALUES (%s,%s,now()) RETURNING id',(oid,cid))
    sid=cur.fetchone()['id']
    lines=[]
    for i in range(2):
        pid,lid=_seed_product(cur,tag+str(i),with_lot=True,stock=100)
        line=_add_line(cur,oid,pid,50,shipped=50,status='fulfilled')
        lines.append((pid,lid,line))
    for i,(pid,lid,line) in enumerate(lines):
        if i==0:
            _post_ship(cur,line,pid,lid,15.3333)
        qty=50 if i else 34.6667
        txn=_post_ship(cur,line,pid,lid,qty)
        cur.execute("""INSERT INTO shipment_lines(shipment_id,transaction_id,sales_order_line_id,product_id,quantity_lb)
            VALUES (%s,%s,%s,%s,%s)""",(sid,txn,line,pid,qty))
        if not i:
            first=txn
    from decimal import Decimal
    r=main._append_transaction_correction(cur,first,'void','One product',None,'Tester')
    assert r['shipment_remaining']['message_es'] and r['shipment_remaining']['message']
    assert amounts(cur,oid)==[Decimal('15.3333'),50]
    assert get(cur,oid)['status']=='partial_ship'
    main._append_transaction_correction(cur,first,'restore','Restore',None,'Tester')
    assert amounts(cur,oid)==[50,50] and get(cur,oid)['status']=='shipped'


def test_two_people_correct_one_shipment_once(isolated_database):
    from concurrent.futures import ThreadPoolExecutor
    from contextlib import closing
    from threading import Barrier
    from fastapi import HTTPException
    import psycopg2
    from psycopg2.extras import RealDictCursor
    from tests.test_sales_order_readiness import _seed_customer, _seed_order, _seed_product, _post_ship, _add_line

    def connection():
        return closing(psycopg2.connect(isolated_database, cursor_factory=RealDictCursor,
                                        options='-c statement_timeout=10000'))
    with connection() as seed, seed, seed.cursor() as cur:
        cid,_,tag=_seed_customer(cur)
        oid,_=_seed_order(cur,cid,tag,status='shipped')
        pid,lid=_seed_product(cur,tag,with_lot=True,stock=100)
        line=_add_line(cur,oid,pid,50,shipped=50,status='fulfilled')
        txn=_post_ship(cur,line,pid,lid,50)

    def correct(person):
        try:
            with connection() as conn, conn, conn.cursor() as cur:
                barrier.wait(timeout=10)
                main._append_transaction_correction(cur,txn,action,'Test race',None,person)
            return 200
        except HTTPException as exc:
            return exc.status_code

    for action, expected in [('void',0),('restore',50)]:
        barrier=Barrier(2)
        with ThreadPoolExecutor(2) as pool:
            assert sorted(pool.map(correct,['Tester A','Tester B']))==[200,400]
        with connection() as conn, conn.cursor() as cur:
            assert amounts(cur,oid)==[expected]
            cur.execute("""SELECT count(*) AS n FROM ledger_corrections WHERE target_table='transactions'
                        AND target_id=%s AND event_type=%s""",(txn,action))
            assert cur.fetchone()['n']==1

def preview(client,txn,key,action='void'):
    return client.post(f'/void/{txn}/prepare',headers=headers(key),
                       json={'event_type':action,'reason':'data_entry_error'})


def approve(client,p,key,reason='The carrier returned these goods'):
    return commit(client,p,key,correction_reason=reason,
                  acknowledged_warnings=[w['code'] for w in p['warnings'] if w.get('requires_ack')])


def review_text(p):
    review=next(w for w in p['warnings'] if w['code']=='SHIP_OWNER_CONFIRM')
    assert review['requires_ack'] and 'Después de registrar' in review['message_es']
    return review['message']


@pytest.mark.parametrize('state',['closed','cancelled'])
def test_preserve_exit_on_owner_void_and_restore(client,db_cursor,ready,actors,shipping,state):
    cur=db_cursor
    owner=actors['owner']['key']
    shipped=full(client,actors,shipping,ready)
    txn=transaction(cur,shipped)
    main._apply_state_change(cur,get(cur,ready),state=state,
         reason='short_closed' if state=='closed' else 'customer_cancelled',
         note='Test decision',related_so_id=None,changed_by='Test operator')
    before=get(cur,ready)
    for action, pounds in [('void',0),('restore',50)]:
        for role in ('floor','office'):
            assert preview(client,txn,actors[role]['key'],action).status_code in (403,409)
        p=preview(client,txn,owner,action)
        assert p.status_code==200,p.text
        p=p.json()
        info=review_text(p)
        assert 'Test operator' in info and state in info
        assert commit(client,p,owner,correction_reason='Check').status_code==409
        assert approve(client,p,owner,'   ').status_code==422
        assert approve(client,p,actors['floor']['key']).status_code==403
        r=approve(client,p,owner)
        assert r.status_code==200,r.text
        assert approve(client,p,owner).json()['replayed']
        row=get(cur,ready)
        for name in ('state','state_changed_at','state_changed_by','state_reason','state_note','status'):
            assert row[name]==before[name]
        assert amounts(cur,ready)[0]==pounds and main.lot_on_hand(cur,shipping['lot_id'])==2000-pounds
        cur.execute('SELECT reason,entered_by_actor_id FROM ledger_corrections WHERE id=%s',(r.json()['correction_id'],))
        correction=cur.fetchone()
        assert correction['reason']=='The carrier returned these goods'
        assert correction['entered_by_actor_id']==actors['owner']['id']
        receipt=client.get('/receipts/'+r.json()['receipt_number'],headers=headers(owner)).json()
        assert receipt['action']==action
        original=client.get('/receipts/'+shipped['receipt_number'],headers=headers(owner)).json()
        assert original['transactions'][0]['allowed_actions']==(['restore'] if action=='void' else ['void'])


def three_products(cur,client,ready,actors,shipping,late):
    key=actors['floor']['key']
    if late:
        cur.execute(Path('migrations/107_ship_proof_required.sql').read_text())
    body=ship_body(shipping,ship_all=True)
    for i in range(2):
        cur.execute("""INSERT INTO products(name,type,active) VALUES (%s,'finished',true) RETURNING id""",
                    ('Sunny test mix '+str(i),))
        pid=cur.fetchone()['id']
        code=f'SM-48{i}'
        cur.execute('INSERT INTO lots(product_id,lot_code) VALUES (%s,%s) RETURNING id',(pid,code))
        lid=cur.fetchone()['id']
        cur.execute("INSERT INTO transactions(type) VALUES('receive') RETURNING id")
        cur.execute('INSERT INTO transaction_lines(transaction_id,product_id,lot_id,quantity_lb) VALUES(%s,%s,%s,80)',
                    (cur.fetchone()['id'],pid,lid))
        cur.execute("INSERT INTO sales_order_lines(sales_order_id,product_id,quantity_lb) VALUES (%s,%s,30)",(ready,pid))
        body['lot_confirmations'].append(dict(lot_id=lid,method='full_code',value=code))
    if late:
        body['no_signed_copy_note']='Driver kept both copies'
    else:
        body['attachment_ids']=[upload(client,key)['id']]
    p=client.post(f'/sales/orders/{ready}/ship/prepare',json=body,headers=headers(key))
    assert p.status_code==200,p.text
    shipment=record(client,actors,p.json())
    if late:
        a=client.post(f"/shipments/{shipment['shipment_id']}/attachments",
            json={'attachment_id':upload(client,key)['id']},headers=headers(key))
        assert a.status_code==200,a.text
    cur.execute('SELECT transaction_id,sales_order_line_id FROM shipment_lines WHERE shipment_id=%s ORDER BY sales_order_line_id',
                (shipment['shipment_id'],))
    rows=cur.fetchall()
    assert len(rows)==3
    return rows


@pytest.mark.parametrize('change',['plain','photo','ready','quantity'])
def test_three_entries_one_at_a_time(client,db_cursor,ready,actors,shipping,change,monkeypatch):
    import person_notices
    from tests.test_person_notices import ENV, Mailbox, cursor_transaction
    from tests.test_luz_office_limits import correction, LUZ, record as post_edit
    cur=db_cursor
    monkeypatch.setattr(person_notices,'kick',lambda api: None)
    box=Mailbox()
    cur.execute("UPDATE notice_people SET email='dispatch@example.test' WHERE display_name='Luz'")
    lines=three_products(cur,client,ready,actors,shipping,change=='photo')
    owner,floor=actors['owner']['key'],actors['floor']['key']
    first=lines[0]['sales_order_line_id']
    if change=='ready':
        k=actors['office']['key']
        for flag in (True,False,True):
            p=client.post(f'/sales/orders/{ready}/ready/prepare',json={'ready':flag},headers=headers(k))
            assert p.status_code==200,p.text
            r=commit(client,p.json(),k)
            assert r.status_code==200,r.text
    if change=='quantity':
        p=correction(client,{'order_id':ready,'line':{'id':first}},LUZ,25)
        assert p.status_code==200,p.text
        r=post_edit(client,p.json(),LUZ)
        assert r.status_code==200,r.text
    person_notices.deliver(cursor_transaction(cur),env=ENV,send=Mailbox())
    for i,line in enumerate(lines):
        txn=line['transaction_id']
        key=floor
        if change=='quantity' and i==0:
            for person in ('Arturo','Miriam','Luz'):
                denied=client.post(f'/void/{txn}/prepare',headers={'X-FL-Person':person},json={'reason':'Test'})
                assert denied.status_code in (403,409), denied.text
            key=owner
        if change=='quantity':
            key=owner
        p=preview(client,txn,key)
        assert p.status_code==200,p.text
        p=p.json()
        if change=='quantity' and i==0:
            text=review_text(p)
            assert 'Luz' in text and '50.0 → 25.0' in text and '25.0000 lb ordered' in text
        else:
            assert not any(w['code']=='SHIP_OWNER_CONFIRM' for w in p['warnings'])
        def save():
            return approve(client,p,key) if change=='quantity' else commit(client,p,key)
        r=save()
        assert r.status_code==200,r.text
        assert save().json()['replayed']
        assert bool(r.json().get('shipment_remaining'))==(i<2)
        assert amounts(cur,ready)==[[0,0,30,30],[0,0,0,30],[0,0,0,0]][i]
        assert service(cur,ready)==('pending' if i==2 else 'fulfilled')
        person_notices.deliver(cursor_transaction(cur),env=ENV,send=box)
        person_notices.deliver(cursor_transaction(cur),env=ENV,send=box)
        assert len(box.sent)==i+1
        cur.execute("SELECT count(*) AS n FROM notices WHERE kind='shipment_void' AND recipient_name='Luz' AND email_status='sent'")
        assert cur.fetchone()['n']==i+1
    assert main.lot_on_hand(cur,shipping['lot_id'])==2000
    cur.execute("SELECT id FROM lots WHERE lot_code IN ('SM-480','SM-481')")
    assert [main.lot_on_hand(cur,l['id']) for l in cur.fetchall()]==[80,80]
    if change=='ready':
        cur.execute("SELECT ready FROM sales_order_flags WHERE so_number=%s",(get(cur,ready)['order_number'],))
        assert cur.fetchone()['ready']
    if change=='quantity':
        txn=lines[0]['transaction_id']
        p=preview(client,txn,owner,'restore').json()
        assert 'exceed ordered' in review_text(p)
        r=approve(client,p,owner,'The original shipment was correct')
        assert r.status_code==200,r.text
        cur.execute('SELECT quantity_lb,quantity_shipped_lb FROM sales_order_lines WHERE id=%s',(first,))
        row=cur.fetchone()
        assert (row['quantity_lb'],row['quantity_shipped_lb'])==(25,50)
        assert len(box.sent)==3

def test_owner_preview_is_bound_to_the_reviewed_order(client,db_cursor,ready,actors,shipping):
    owner=actors['owner']['key']
    txn=transaction(db_cursor,full(client,actors,shipping,ready))
    main._apply_state_change(db_cursor,get(db_cursor,ready),state='closed',reason='short_closed',
                             note='Test decision',related_so_id=None,changed_by='Test office')
    p=preview(client,txn,owner).json()
    assert 'Closed short' in review_text(p)
    db_cursor.execute("UPDATE sales_order_lines SET quantity_lb=75 WHERE sales_order_id=%s AND product_id=%s",
                      (ready,shipping['products']['food']))
    stale=approve(client,p,owner)
    assert stale.status_code==409 and stale.json()['detail']['error_code']=='SHIP_ORDER_REVIEW'
    assert amounts(db_cursor,ready)[0]==50
    assert main.lot_on_hand(db_cursor,shipping['lot_id'])==1950
    db_cursor.execute("SELECT id FROM notices WHERE kind='shipment_void'")
    assert not db_cursor.fetchall()
    fresh=preview(client,txn,owner).json()
    assert '75.0000 lb ordered' in review_text(fresh)
    assert approve(client,fresh,owner).status_code==200

@pytest.mark.parametrize('decision',['closed','reopened','edited'])
def test_owner_direct_review_of_yesterdays_other_person_shipment(client,db_cursor,ready,actors,shipping,monkeypatch,decision):
    from datetime import timedelta
    cur=db_cursor
    txn=transaction(cur,full(client,actors,shipping,ready))
    if decision=='edited':
        cur.execute("""INSERT INTO actor_write_audit(actor_id,operator_id,method,route,target_table,target_id)
          VALUES (%s,'Test clerk','PATCH','/sales/orders/{order_id}/update','sales_orders',%s)""",
          (actors['office']['id'],ready))
        cur.execute("UPDATE sales_orders SET requested_ship_date='2027-04-01' WHERE id=%s",(ready,))
    else:
        main._apply_state_change(cur,get(cur,ready),state='closed',reason='shipped_recorded',
                                 note='Checked',related_so_id=None,changed_by='Test clerk')
        if decision=='reopened':
            main._apply_state_change(cur,get(cur,ready),state='open',reason=None,
                                 note='Recheck',related_so_id=None,changed_by='Test clerk')
    tomorrow=main.get_plant_now()+timedelta(days=1)
    monkeypatch.setattr(main,'get_plant_now',lambda:tomorrow)
    who={'X-FL-Person':'Michael'}
    path=f'/void/{txn}'
    p=client.post(path+'/prepare',json={'reason':'data_entry_error'},headers=who)
    assert p.status_code==200,p.text
    p=p.json()
    assert 'Test clerk' in review_text(p)
    body=dict(reason='Wrong product on truck',review_ticket=p['ticket'],payload_hash=p['payload_hash'],confirm=True)
    for name in ('Arturo','Miriam','Luz'):
        assert client.post(path,json=body,headers={'X-FL-Person':name}).status_code in (403,409)
    assert client.post(path,json=dict(body,confirm=False),headers=who).status_code>=400
    assert client.post(path,json=dict(body,reason=' '),headers=who).status_code>=400
    assert client.post('/void/9999912',json=body,headers=who).status_code>=400
    r=client.post(path,json=body,headers=who)
    assert r.status_code==200,r.text
    assert client.post(path,json=body,headers=who).json()['replayed']
    assert main.lot_on_hand(cur,shipping['lot_id'])==2000
    assert get(cur,ready)['state']==('closed' if decision=='closed' else 'open')
    if decision=='edited':
        assert str(get(cur,ready)['requested_ship_date'])=='2027-04-01'


@pytest.mark.parametrize('case',['over','missing','cancelled','other_charge'])
def test_only_correct_the_linked_line(client,db_cursor,ready,actors,shipping,case):
    from tests.test_sales_order_readiness import _seed_product,_add_line,_post_ship
    cur=db_cursor
    pid,lid=_seed_product(cur,'OTHER',with_lot=True,stock=100)
    target=_add_line(cur,ready,pid,50,shipped=50,status='cancelled' if case=='cancelled' else 'fulfilled')
    cur.execute("SELECT id FROM sales_order_lines WHERE sales_order_id=%s ORDER BY id",(ready,))
    other,charge,_=[r['id'] for r in cur.fetchall()]
    if case=='over':
        _post_ship(cur,other,shipping['products']['food'],shipping['lot_id'],70,recorded=70)
    if case=='missing':
        cur.execute("UPDATE sales_order_lines SET quantity_shipped_lb=35,line_status='partial' WHERE id=%s",(other,))
    if case=='other_charge':
        cur.execute("UPDATE sales_order_lines SET line_status='fulfilled' WHERE id=%s",(charge,))
        cur.execute("INSERT INTO shipments(sales_order_id,shipped_at) VALUES (%s,now()) RETURNING id",(ready,))
        sid=cur.fetchone()['id']
        old=_post_ship(cur,other,shipping['products']['food'],shipping['lot_id'],10,recorded=10)
        cur.execute("INSERT INTO shipment_lines(shipment_id,sales_order_line_id,transaction_id,product_id,quantity_lb) VALUES(%s,%s,%s,%s,10)",(sid,other,old,shipping['products']['food']))
        cur.execute("""INSERT INTO ship_order_commit_receipts(sales_order_id,shipment_id,request_hash,response_json)
           VALUES(%s,%s,repeat('a',64),jsonb_build_object('lines_shipped',jsonb_build_array(jsonb_build_object(
             'line_id',%s,'is_service',true,'shipped_lb',0))))""",(ready,sid,charge))
        cur.execute("UPDATE sales_order_lines SET line_status='pending' WHERE id=%s",(charge,))
    txn=_post_ship(cur,target,pid,lid,50)
    k=actors['owner']['key']
    p=preview(client,txn,k)
    assert p.status_code==200,p.text
    assert not any(w['code']=='SHIP_OWNER_CONFIRM' for w in p.json()['warnings'])
    r=commit(client,p.json(),k)
    assert r.status_code==200,r.text
    assert main.lot_on_hand(cur,lid)==100
    assert amounts(cur,ready)==[{'over':70,'missing':35,'cancelled':0,'other_charge':10}[case],0,0]
    if case=='missing':
        cur.execute("SELECT body,body_es FROM notices WHERE kind='shipment_void'")
        row=cur.fetchone()
        assert '35' in row['body'] and '35' in row['body_es']
    if case=='cancelled':
        cur.execute('SELECT line_status FROM sales_order_lines WHERE id=%s',(target,))
        assert cur.fetchone()['line_status']=='cancelled'
    if case=='other_charge':
        assert service(cur,ready)=='pending'

def test_unrelated_corrected_overage_does_not_block_staff(client,db_cursor,ready,actors,shipping):
    from tests.test_luz_office_limits import correction, LUZ, record as post_edit
    lines=three_products(db_cursor,client,ready,actors,shipping,False)
    edit=correction(client,{'order_id':ready,'line':{'id':lines[0]['sales_order_line_id']}},LUZ,25)
    assert post_edit(client,edit.json(),LUZ).status_code==200
    floor=actors['floor']['key']
    p=preview(client,lines[1]['transaction_id'],floor)
    assert p.status_code==200,p.text
    assert commit(client,p.json(),floor).status_code==200
    assert amounts(db_cursor,ready)==[50,0,0,30]

@pytest.mark.parametrize('path',['direct','ticket','review'])
def test_reopen_after_all_shipment_entries_voided(client,db_cursor,ready,actors,shipping,path):
    key=actors['owner']['key']
    url=f'/sales/orders/{ready}'
    txn=transaction(db_cursor,full(client,actors,shipping,ready))
    close=client.post(url+'/close/prepare',headers=headers(key),json={'reason':'shipped_recorded'})
    assert close.status_code==200,close.text
    assert approve(client,close.json(),key).status_code==200
    draft=preview(client,txn,key).json()
    if path=='review':
        wording=review_text(draft)
        assert wording.count('Closed order')==1 and 'Order state' not in wording,wording
        return
    assert approve(client,draft,key).status_code==200
    assert get(db_cursor,ready)['state']=='closed'
    assert main.lot_on_hand(db_cursor,shipping['lot_id'])==2000
    if path=='direct':
        for mode in ['preview','commit']:
            result=client.post(url+'/reopen',json={'mode':mode},headers=headers(key))
            assert result.status_code==200,result.text
            if mode=='preview':
                assert result.json()['resulting_status']=='confirmed'
    else:
        ticket=client.post(url+'/reopen/prepare',json={},headers=headers(key))
        assert ticket.status_code==200 and ticket.json()['can_commit'],ticket.text
        for field in ('summary','summary_es'):
            assert 'confirmed' in ticket.json()['draft'][field]
        result=approve(client,ticket.json(),key)
        assert result.status_code==200,result.text
    order=get(db_cursor,ready)
    assert (order['state'],order['status'])==('open','confirmed')
    assert amounts(db_cursor,ready)==[0,0]
    assert full(client,actors,shipping,ready)['shipment_id']
