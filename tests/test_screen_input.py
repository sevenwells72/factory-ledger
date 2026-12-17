import pytest
import main
from tests.test_actor_attribution import client, actors
from tests.test_write_tickets import seed
from number_input import comma_in_number


@pytest.mark.parametrize('name',['quantity','quantity_lb','cases','counted_lb','batches','unit_price','case_size_lb','weighed_output_lb','lb_per_unit'])
def test_nested_number_strings(name):
    assert comma_in_number({'lines':[{name:'61,50'}]})
    assert not comma_in_number({'lines':[{name:'61.50','note':'One, two','customer_po':'A,123'}]})


@pytest.mark.db
def test_bad_amount_never_reaches_receiving(client, db_cursor):
    result=client.post('/receive/prepare',json={'cases':1,'case_size_lb':'1,234'})
    assert result.status_code==422
    detail=result.json()['detail']
    assert detail['error_code']=='NUMBER_COMMA'
    assert 'point' in detail['message'] and 'punto' in detail['message_es']


@pytest.mark.db
def test_supplier_marks_and_ship_identifiers(client, db_cursor):
    c=db_cursor
    p=seed(c)
    c.execute("""INSERT INTO lots(product_id,lot_code,supplier_lot_code)
                 VALUES (%s,'RIVER-190','FIELD-1') RETURNING id""",(p['product_id'],))
    lot=c.fetchone()['id']
    c.execute("INSERT INTO lot_supplier_codes(lot_id,supplier_lot_code) VALUES (%s,'LAKE/SECOND-9')",(lot,))
    for mark in ['field-1','lake/second-9']:
        r=client.get('/trace/lot-options',params={'query':mark},headers={'X-API-Key':main.DASHBOARD_API_KEY})
        assert r.status_code==200
        assert any(o['lot_id']==lot and o['exact'] for o in r.json()['lots'])
    c.execute("INSERT INTO customers(name) VALUES('New Meadow Orchard') RETURNING id")
    cid=c.fetchone()['id']
    c.execute("""INSERT INTO sales_orders(customer_id,order_number,customer_po,requested_ship_date,status)
                 VALUES (%s,'SO-MEADOW-778','PF-563','2028-05-03','confirmed') RETURNING id""",(cid,))
    oid=c.fetchone()['id']
    for q in ['SO-MEADOW-778','Meadow Orchard','PF-563','2028-05-03','5/3/2028']:
        r=client.post('/resolve',headers={'X-API-Key':main.DASHBOARD_API_KEY},json=dict(kind='order',query=q,context=dict(action='ship',group='floor')))
        assert r.status_code==200
        d=r.json()
        row=next(row for row in ([d['match']] if d.get('match') else d['candidates']) if row['id']==oid)
        assert (row['customer_name'],row['requested_ship_date'],row['customer_po'])==('New Meadow Orchard','2028-05-03','PF-563')
