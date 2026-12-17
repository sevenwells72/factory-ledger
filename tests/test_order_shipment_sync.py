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
