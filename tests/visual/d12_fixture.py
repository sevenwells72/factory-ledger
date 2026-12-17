"""Seed and serve a dedicated LOCAL browser DB. Never reads credential files."""
import os,sys,json,hashlib
from pathlib import Path
from urllib.parse import urlsplit
ROOT=Path(__file__).resolve().parents[2];sys.path.insert(0,str(ROOT))
url=os.environ['TEST_DATABASE_URL']; parsed=urlsplit(url)
if parsed.query or not parsed.path.startswith('/factory_ledger_test') or not parsed.path[1:].isidentifier():
    raise ValueError('Use a dedicated local factory_ledger_test database')
assert parsed.hostname in ('localhost','127.0.0.1') and parsed.path.startswith(('/factory_ledger_test_d12_browser', '/factory_ledger_test_oatbran_browser_', '/factory_ledger_test_cust_browser', '/factory_ledger_test_cust_fx_', '/factory_ledger_test_cust_rb_', '/factory_ledger_test_formula_browser_', '/factory_ledger_test_make_simplify_')), 'Dedicated local DB required'
os.environ.update(DATABASE_URL=url,API_KEY='d12-local-master',DASHBOARD_API_KEY='d12-local-read',KEY_SESSIONS_ENABLED=os.environ.get('KEY_SESSIONS_ENABLED','1'),EVIDENCE_STORAGE_DIR=str(ROOT/'.venv-test/d12-evidence'),PACKING_SLIP_SIGNING_KEY='d12-local-signing')
# O-7: pages read DASHBOARD_API_KEY from GET /auth/dashboard-key, so any value works.
import psycopg2
from psycopg2.extras import RealDictCursor
with psycopg2.connect(url) as conn,conn.cursor(cursor_factory=RealDictCursor) as cur:
 s=(ROOT/'migrations/061_exceptions_tables.sql').read_text();cur.execute(s[s.index('CREATE TABLE IF NOT EXISTS correction_reasons'):s.index('-- 3. transactions.reason_code')])
 actors={}
 for role,name in [('floor','Arturo D12'),('owner','Owner D12'),('office','Office D12')]:
  key='d12-local-'+role;cur.execute('INSERT INTO actors(name,role,key_hash,active) VALUES(%s,%s,%s,true) RETURNING id',(name,role,hashlib.sha256(key.encode()).hexdigest()));actors[role]=cur.fetchone()['id']
 products={}
 for name,kind,code in [('Oat Bran','ingredient','D1201'),('Rolled Oats','ingredient','D1202'),('Chips 4000 CT','ingredient','D1203'),('Chips 1000 CT','ingredient','D1204'),('Test Batch','batch','D1290'),('Test Cases','finished','D1270')]:
  cur.execute("INSERT INTO products(name,odoo_code,type,uom,default_batch_lb,case_size_lb,active) VALUES(%s,%s,%s,'lb',10,5,true) RETURNING id",('D12 '+name,code,kind));products[name]=cur.fetchone()['id']
 cur.execute('UPDATE products SET parent_batch_product_id=%s WHERE id=%s',(products['Test Batch'],products['Test Cases']))
 cur.execute('INSERT INTO batch_formulas(product_id,ingredient_product_id,quantity_lb) VALUES(%s,%s,10)',(products['Test Batch'],products['Oat Bran']))
 cur.execute("INSERT INTO suppliers(name,short_code) VALUES('D12 Test Supplier','DTST') RETURNING id");supplier=cur.fetchone()['id']
 cur.execute("INSERT INTO customers(name) VALUES('D12 Test Customer') RETURNING id");customer=cur.fetchone()['id']
 lots={}
 for index,(name,pid) in enumerate(products.items()):
  code=f'D12-{index}-001';cur.execute('INSERT INTO lots(product_id,lot_code) VALUES(%s,%s) RETURNING id',(pid,code));lid=cur.fetchone()['id'];lots[name]={'id':lid,'code':code}
  cur.execute("INSERT INTO transactions(type,notes) VALUES('receive','D12 local browser fixture') RETURNING id");tx=cur.fetchone()['id'];cur.execute('INSERT INTO transaction_lines(transaction_id,product_id,lot_id,quantity_lb) VALUES(%s,%s,%s,100)',(tx,pid,lid))
 cur.execute("INSERT INTO sales_orders(customer_id,order_number,order_date,status) VALUES(%s,'SO-D12-BROWSER',CURRENT_DATE,'confirmed') RETURNING id",(customer,));order=cur.fetchone()['id']
 cur.execute('INSERT INTO sales_order_lines(sales_order_id,product_id,quantity_lb,unit_price) VALUES(%s,%s,5,1)',(order,products['Test Cases']))
 data={'products':products,'lots':lots,'supplier':supplier,'customer':customer,'actors':actors,'order':order}
 if os.environ.get('OATBRAN_BROWSER')=='1':
  oatbran_products={};oatbran_lots={}
  for name,kind,code in [('Oat Bran','ingredient','11031'),('Rolled Oats','ingredient','11032'),('SS #1','batch','90016'),('SS #2','batch','90011'),('SS #3','batch','90013')]:
   cur.execute("INSERT INTO products(name,odoo_code,type,uom,default_batch_lb,active) VALUES(%s,%s,%s,'lb',350,true) RETURNING id",('Oatbran Browser '+name,code,kind));oatbran_products[name]=cur.fetchone()['id']
  for name,bran_lb in [('SS #1',28),('SS #2',29),('SS #3',28)]:
   for ingredient,lb in [('Oat Bran',bran_lb),('Rolled Oats',185)]:
    cur.execute('INSERT INTO batch_formulas(product_id,ingredient_product_id,quantity_lb) VALUES(%s,%s,%s)',(oatbran_products[name],oatbran_products[ingredient],lb))
  for name,qty,code in [('Oat Bran',10,'OATBRAN-BROWSER-001'),('Rolled Oats',500,'OATS-BROWSER-001')]:
   pid=oatbran_products[name];cur.execute('INSERT INTO lots(product_id,lot_code) VALUES(%s,%s) RETURNING id',(pid,code));lid=cur.fetchone()['id'];oatbran_lots[name]={'id':lid,'code':code}
   cur.execute("INSERT INTO transactions(type,notes) VALUES('receive','Oat bran automatic substitution browser fixture') RETURNING id");tx=cur.fetchone()['id'];cur.execute('INSERT INTO transaction_lines(transaction_id,product_id,lot_id,quantity_lb) VALUES(%s,%s,%s,%s)',(tx,pid,lid,qty))
  data['oatbran']={'products':oatbran_products,'lots':oatbran_lots}
 if os.environ.get('FORMULA_BROWSER')=='1':
  # Formula-driven Make: a non-SS 101 lb pan with oat bran (none in stock), short honey and salt.
  formula_products={};formula_lots={}
  for name,kind,code,pan in [('Granola','batch','FB-90','101'),('Plain Oats','ingredient','FB-01',None),('Oat Bran','ingredient','11031',None),('Rolled Oats','ingredient','11032',None),('Honey','ingredient','FB-03',None),('Salt','ingredient','FB-04',None)]:
   cur.execute("INSERT INTO products(name,odoo_code,type,uom,default_batch_lb,active) VALUES(%s,%s,%s,'lb',%s,true) RETURNING id",('Formula Browser '+name,code,kind,pan));formula_products[name]=cur.fetchone()['id']
  for ingredient,lb in [('Plain Oats',75),('Oat Bran',5),('Honey',20),('Salt',1)]:
   cur.execute('INSERT INTO batch_formulas(product_id,ingredient_product_id,quantity_lb) VALUES(%s,%s,%s)',(formula_products['Granola'],formula_products[ingredient],lb))
  for key,name,qty,code,days in [('oats_old','Plain Oats',50,'FBOATS-OLD-0001',30),('oats_new','Plain Oats',500,'FBOATS-NEW-0002',5),('oats_spare','Plain Oats',300,'FBOATS-SPR-0003',1),('rolled','Rolled Oats',500,'FBROLL-0004',3),('honey','Honey',30,'FBHONEY-0005',3),('salt','Salt',20,'FBSALT-0006',3)]:
   pid=formula_products[name];cur.execute("INSERT INTO lots(product_id,lot_code,received_at) VALUES(%s,%s,now()-%s*interval '1 day') RETURNING id",(pid,code,days));lid=cur.fetchone()['id'];formula_lots[key]={'id':lid,'code':code}
   cur.execute("INSERT INTO transactions(type,notes) VALUES('receive','Formula entry browser fixture') RETURNING id");tx=cur.fetchone()['id'];cur.execute('INSERT INTO transaction_lines(transaction_id,product_id,lot_id,quantity_lb) VALUES(%s,%s,%s,%s)',(tx,pid,lid,qty))
  data['formula']={'products':formula_products,'lots':formula_lots}
 if os.environ.get('MAKE_SIMPLIFY_BROWSER')=='1':
  # Make-entry simplification PR-1: lot selection (migration 090) and an extra-kosher batch.
  cur.execute((ROOT/'migrations/090_make_lot_selection.sql').read_text())
  xk={}
  for name,kind,code,pan in [('XK Granola','batch','FB-XK',10),('XK Oats','ingredient','FB-XK1',None)]:
   cur.execute("INSERT INTO products(name,odoo_code,type,uom,default_batch_lb,active,kosher_tier) VALUES(%s,%s,%s,'lb',%s,true,'extra_kosher') RETURNING id",('Formula Browser '+name,code,kind,pan));xk[name]=cur.fetchone()['id']
  cur.execute('INSERT INTO batch_formulas(product_id,ingredient_product_id,quantity_lb) VALUES(%s,%s,10)',(xk['XK Granola'],xk['XK Oats']))
  cur.execute("INSERT INTO lots(product_id,lot_code,kosher_tier) VALUES(%s,'FBXK-OATS-0007','extra_kosher') RETURNING id",(xk['XK Oats'],));lid=cur.fetchone()['id']
  cur.execute("INSERT INTO transactions(type,notes) VALUES('receive','Make simplify browser fixture') RETURNING id");tx=cur.fetchone()['id'];cur.execute('INSERT INTO transaction_lines(transaction_id,product_id,lot_id,quantity_lb) VALUES(%s,%s,%s,100)',(tx,xk['XK Oats'],lid))
  data['make_simplify']={'products':xk,'lots':{'xk_oats':{'id':lid,'code':'FBXK-OATS-0007'}}}
 if os.environ.get('D2_OFFICE_FIXTURE')=='1':
  from tests.visual.office_seed import seed_office
  seed_office(cur,data)
 (ROOT/'.venv-test/d12-fixture.json').write_text(json.dumps(data))
import uvicorn
uvicorn.run('main:app',host='127.0.0.1',port=int(os.environ.get('D12_PORT','8122')),log_level='error',access_log=False)
