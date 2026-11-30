"""Real local ledger, HTTP make/owner decisions, and the dry-run correction."""
from pathlib import Path
import importlib.util
import json
from decimal import Decimal
from uuid import uuid4

import pytest
from fastapi import HTTPException
import extra_kosher_oats as oats
import kosher_tiers
import lot_trace
from lot_trace_backward import BackwardTrace
import main
from tests.test_actor_attribution import client, actors  # noqa: F401
from tests.test_formula_entry import product, recipe_line, bag
from tests.test_write_tickets import commit, headers, posted_count, ticket_row
from tests.test_write_tickets_part2 import prepare

ROOT=Path(__file__).resolve().parents[1]
spec=importlib.util.spec_from_file_location('reclass_oats', ROOT/'scripts/reclass_ek_oats_2026-11-25.py')
reclass=importlib.util.module_from_spec(spec)
spec.loader.exec_module(reclass)
pytestmark=pytest.mark.db


@pytest.fixture
def items(db_cursor):
    regular=product(db_cursor,'Oats','ingredient',code=oats.REGULAR_CODE)
    extra=product(db_cursor,'Extra Oats','ingredient',code=oats.EXTRA_CODE)
    db_cursor.execute("UPDATE products SET name='Oats – Extra Kosher' WHERE id=%s",(extra,))
    sunshine=product(db_cursor,'Sunshine','batch',10)
    normal=product(db_cursor,'Regular Granola','batch',10)
    db_cursor.execute('UPDATE products SET requires_extra_kosher_oats=true WHERE id=%s',(sunshine,))
    for pid in (sunshine,normal):recipe_line(db_cursor,pid,regular,10)
    return dict(regular=regular,extra=extra,sunshine=sunshine,normal=normal,
        regular_old=bag(db_cursor,regular,1000,20),regular_new=bag(db_cursor,regular,1000,1),
        extra_old=bag(db_cursor,extra,1000,40),extra_new=bag(db_cursor,extra,1000,5))


def payload(items, required=True, **kw):
    return dict(product_id=items['sunshine' if required else 'normal'],batches=1,confirmed_sku=True,
        occurred_at=main.get_plant_now().isoformat(), **kw)


def swapped(items,required=True):
    original,replacement,lot=(items['extra'],items['regular'],items['regular_old']) if required else (items['regular'],items['extra'],items['extra_old'])
    return payload(items,required,substitutions=[dict(ingredient_product_id=original,substitute_product_id=replacement,
        lot_id=lot['id'],reason_code='substituted',note='Actual oats used on the floor')])


def recorded(client,actors,data):
    prepared=prepare(client,'make',data,actors['floor']['key'])
    assert prepared['can_commit'],prepared
    posted=commit(client,prepared,actors['floor']['key'],acknowledged_warnings=[w['code'] for w in prepared['warnings']])
    assert posted.status_code==200,posted.text
    return prepared,posted.json()


def test_sunshine_regular_oats_posts_and_holds_then_owner_releases_once(client,db_cursor,actors,items):
    prepared,result=recorded(client,actors,swapped(items))
    assert result['posted'] and result['held'] and result['success']
    assert result['kosher_tier']=='regular'
    assert main.lot_on_hand(db_cursor,items['regular_old']['id'])==990
    assert main.lot_on_hand(db_cursor,result['lot_id'])==10
    assert posted_count(db_cursor,prepared)==1
    db_cursor.execute('SELECT row_to_json(t) AS row FROM transactions t WHERE id=%s',(result['transaction_id'],))
    before=db_cursor.fetchone()['row']
    assert before['status']=='posted' and before['entered_by_actor_id']==actors['floor']['id']
    assert commit(client,prepared,actors['floor']['key']).json()==result|{'replayed':True}
    with pytest.raises(HTTPException,match='') as exc:kosher_tiers.require_released(db_cursor,[result['lot_id']])
    assert exc.value.detail['error_code']=='KOSHER_BATCH_HELD'
    path=f"/exceptions/{result['exception_id']}"
    detail=client.get(path,headers=headers(actors['owner']['key'])).json()
    assert detail['allowed_actions']==['approve','reject']
    denied=client.post(path+'/approve',json={},headers=headers(actors['floor']['key']))
    assert denied.status_code==403
    approved=client.post(path+'/approve',json={'note':'Owner reviewed the actual oats'},headers=headers(actors['owner']['key']))
    assert approved.status_code==200,approved.text
    assert approved.json()['posted'] and not approved.json()['held']
    kosher_tiers.require_released(db_cursor,[result['lot_id']])
    assert posted_count(db_cursor,prepared)==1
    assert client.post(path+'/approve',json={},headers=headers(actors['owner']['key'])).json()['replayed']
    db_cursor.execute('SELECT row_to_json(t) AS row FROM transactions t WHERE id=%s',(result['transaction_id'],))
    assert db_cursor.fetchone()['row']==before   # no transaction/line rewrite on approval
    assert commit(client,prepared,actors['floor']['key']).json()['held'] is False


def test_decline_keeps_posted_batch_held_and_does_not_repost(client,db_cursor,actors,items):
    prepared,result=recorded(client,actors,swapped(items))
    path=f"/exceptions/{result['exception_id']}/reject"
    body={'resolution_kind':'declined','note':'Keep segregated'}
    rejected=client.post(path,json=body,headers=headers(actors['owner']['key']))
    assert rejected.status_code==200,rejected.text
    assert rejected.json()['posted'] and rejected.json()['held']
    assert ticket_row(db_cursor,prepared)['status']=='committed'
    assert client.post(path,json=body,headers=headers(actors['owner']['key'])).json()['replayed']
    assert posted_count(db_cursor,prepared)==1
    with pytest.raises(HTTPException):kosher_tiers.require_released(db_cursor,[result['lot_id']])


def test_extra_oats_regular_product_posts_warning_only(client,db_cursor,actors,items):
    prepared,result=recorded(client,actors,swapped(items,False))
    assert not result.get('held') and result['success']
    assert 'EXTRA_KOSHER_OATS_IN_REGULAR_PRODUCT' in {w['code'] for w in result['warnings']}
    assert main.lot_on_hand(db_cursor,items['extra_old']['id'])==990
    db_cursor.execute("SELECT count(*) AS n FROM exceptions WHERE ticket_id=%s AND kind='KOSHER_ATTESTATION'",(prepared['ticket_id'],))
    assert db_cursor.fetchone()['n']==0


@pytest.mark.parametrize('required',[True,False])
@pytest.mark.parametrize('formula_entry',[True,False])
def test_only_correct_ingredient_suggested_oldest_first(client,db_cursor,actors,items,required,formula_entry):
    data=payload(items,required,formula_entry=formula_entry)
    prepared=prepare(client,'make',data,actors['floor']['key'])
    wanted=items['extra' if required else 'regular']
    assert {i['product_id'] for i in prepared['draft']['input_plan']}=={wanted}
    assert prepared['draft']['input_plan'][0]['lot_id']==items['extra_old' if required else 'regular_old']['id']
    if formula_entry:
        [card]=prepared['draft']['formula_entry']['ingredients']
        assert [r['lot_id'] for r in card['candidates']]==[items['extra_old' if required else 'regular_old']['id'],items['extra_new' if required else 'regular_new']['id']]
    _,posted=recorded(client,actors,data)
    assert not posted.get('held')


def test_sunshine_oat_bran_fallback_uses_extra_oats(client,db_cursor,actors,items):
    bran=product(db_cursor,'Oat Bran','ingredient',code='11031')
    recipe_line(db_cursor,items['sunshine'],bran,3)
    # No bran stock: the normal ten pounds and three fallback pounds use EK.
    prepared,result=recorded(client,actors,payload(items))
    [auto]=result['auto_substitutions']
    assert auto['substitute_product_id']==items['extra'] and auto['quantity_lb']==3
    assert 'EXTRA-KOSHER' in auto['message_en']
    assert main.lot_on_hand(db_cursor,items['extra_old']['id'])==987
    assert main.lot_on_hand(db_cursor,items['regular_old']['id'])==1000
    assert not result.get('held')


@pytest.mark.parametrize('path',['/make','/make/commit'])
def test_legacy_make_explicitly_refused_for_required_product(client,db_cursor,actors,items,path):
    db_cursor.execute('SELECT name FROM products WHERE id=%s',(items['sunshine'],))
    name=db_cursor.fetchone()['name']
    response=client.post(path,json={'product_name':name,'batches':1,'mode':'commit','confirmed_sku':True},headers=headers(actors['owner']['key']))
    assert response.status_code==409,response.text
    assert response.json()['detail']['error_code']=='OATS_TICKET_REQUIRED'
    assert main.lot_on_hand(db_cursor,items['extra_old']['id'])==1000


def test_migration_flags_all_named_products_copies_units_and_preserves_tiers(db_cursor,items):
    db_cursor.execute("UPDATE products SET brand='Sunshine' WHERE id=%s",(items['sunshine'],))
    setton=product(db_cursor,'Setton','finished')
    db_cursor.execute("UPDATE products SET brand='Setton' WHERE id=%s",(setton,))
    trial=product(db_cursor,'SS Chocolate Chip — TRIAL','batch')
    # Existing EK ingredient means rerun must be a no-op for its identity.
    sql=(ROOT/'migrations/100_extra_kosher_oats.sql').read_text()
    db_cursor.execute(sql);db_cursor.execute(sql)
    db_cursor.execute('SELECT id,kosher_tier FROM products WHERE requires_extra_kosher_oats ORDER BY id')
    rows=db_cursor.fetchall()
    assert {r['id'] for r in rows}=={items['sunshine'],setton,trial}
    assert all(r['kosher_tier']=='regular' for r in rows)
    db_cursor.execute("SELECT count(*) AS n FROM products WHERE odoo_code='11032-EK'")
    assert db_cursor.fetchone()['n']==1


@pytest.mark.parametrize('url',[
    'postgresql://postgres.vrafvwcdpcijvxdvefpr:x@aws-1-us-east-1.pooler.supabase.com:5432/postgres',
    'postgresql://x:y@db.vrafvwcdpcijvxdvefpr.supabase.co/postgres',
    'postgresql://x:y@example.com:5432/postgres',
    'postgresql://postgres.jygmyvxnxdjiiilhxseq:x@aws-1-us-east-1.pooler.supabase.com:6543/postgres',
    'postgresql://x@localhost/factory_ledger_test?host=production',
])
def test_correction_refuses_unsafe_target_before_connecting(url):
    with pytest.raises(ValueError):reclass.safe_target(url)


def correction_fixture(cur,items,actors):
    cur.execute('INSERT INTO suppliers(name) VALUES (%s) RETURNING id',('Semican '+uuid4().hex,))
    supplier=cur.fetchone()['id']
    cur.execute("INSERT INTO lots(product_id,lot_code,supplier_id,supplier_lot_code,lot_type,identity_status,received_at) VALUES (%s,%s,%s,'261115','supplier','identified',%s) RETURNING id",
        (items['regular'],reclass.LOT,supplier,main.get_plant_now()))
    lot=cur.fetchone()['id']
    cur.execute("INSERT INTO transactions(type,receipt_number,supplier_id,shipper_name,bol_reference) VALUES ('receive',%s,%s,'Semican','SO CV264307') RETURNING id",(reclass.RECEIPT,supplier))
    txn=cur.fetchone()['id']
    cur.execute('INSERT INTO transaction_lines(transaction_id,product_id,lot_id,quantity_lb) VALUES (%s,%s,%s,43750)',(txn,items['regular'],lot))
    cur.execute("INSERT INTO lot_supplier_codes(lot_id,supplier_id,supplier_name,supplier_lot_code,quantity_lb,notes) VALUES (%s,%s,'Semican','261115',43750,'As entered; awaiting tag confirmation')",(lot,supplier))
    return lot,txn


def test_correction_plan_no_write_and_post_preserves_receipt_supplier_and_both_trace_directions(db_cursor,items,actors):
    lot,receipt=correction_fixture(db_cursor,items,actors)
    db_cursor.execute('SELECT row_to_json(l) AS row FROM lots l WHERE id=%s',(lot,));before=db_cursor.fetchone()['row']
    info,*_=reclass.plan(db_cursor,actors['owner']['id'])
    assert info['reason']=='data-entry error' and info['original_receipt']['id']==receipt
    assert [r['quantity_lb'] for r in info['transaction']['lines']]==[-Decimal(43750),Decimal(43750)]
    assert main.lot_on_hand(db_cursor,lot)==43750
    posted=reclass.post(db_cursor,actors['owner']['id'])
    dest=posted['destination_lot_id']
    assert main.lot_on_hand(db_cursor,lot)==0 and main.lot_on_hand(db_cursor,dest)==43750
    db_cursor.execute('SELECT row_to_json(l) AS row FROM lots l WHERE id=%s',(lot,));assert db_cursor.fetchone()['row']==before
    db_cursor.execute('SELECT lot_code,supplier_lot_code,supplier_id FROM lots WHERE id=%s',(dest,))
    assert dict(db_cursor.fetchone())=={k:before[k] for k in ('lot_code','supplier_lot_code','supplier_id')}
    db_cursor.execute('SELECT original_receive_id FROM lot_reassignments WHERE lot_id=%s',(dest,))
    assert db_cursor.fetchone()['original_receive_id']==receipt
    origin=BackwardTrace(main)._trace_lot_origin(db_cursor,{'lot_id':dest,'entry_source':'adjusted'},0,frozenset())
    assert origin['transactions'][0]['inputs'][0]['origin']['transaction_id']==receipt
    forward=lot_trace.forward(db_cursor,lot,main)
    assert str(dest) in json.dumps(forward,default=str)
    with pytest.raises(ValueError):reclass.post(db_cursor,actors['owner']['id'])


def test_correction_refuses_any_previous_use_even_if_balance_restored(db_cursor,items,actors):
    lot,_=correction_fixture(db_cursor,items,actors)
    db_cursor.execute("INSERT INTO transactions(type) VALUES ('make') RETURNING id");tx=db_cursor.fetchone()['id']
    for q in (-1,1):db_cursor.execute('INSERT INTO transaction_lines(transaction_id,product_id,lot_id,quantity_lb) VALUES (%s,%s,%s,%s)',(tx,items['regular'],lot,q))
    with pytest.raises(ValueError,match='already been used'):reclass.plan(db_cursor,actors['owner']['id'])


def test_migration_creates_ingredient_with_same_unit_case_fields(db_cursor):
    cur=db_cursor
    cur.execute("INSERT INTO products(name,type,odoo_code,active,uom,case_size_lb,default_case_weight_lb,bags_per_case,pack_size_lbs,units_per_case) VALUES ('Oats','ingredient','11032',true,'lb',50,50,2,50,1)")
    cur.execute((ROOT/'migrations/100_extra_kosher_oats.sql').read_text())
    cur.execute("SELECT uom,case_size_lb,default_case_weight_lb,bags_per_case,pack_size_lbs,units_per_case,kosher_tier FROM products WHERE odoo_code='11032-EK'")
    row=cur.fetchone()
    assert row['uom']=='lb' and row['case_size_lb']==50 and row['default_case_weight_lb']==50
    assert row['bags_per_case']==2 and row['pack_size_lbs']==50 and row['units_per_case']==1
    assert row['kosher_tier']=='regular'  # normal ingredient receiving remains available


def test_held_batch_cannot_be_packed_but_owner_can_record_disposal(client,db_cursor,actors,items):
    _,result=recorded(client,actors,swapped(items))
    target=product(db_cursor,'Sunshine cases','finished')
    db_cursor.execute('UPDATE products SET parent_batch_product_id=%s,case_size_lb=5 WHERE id=%s',(items['sunshine'],target))
    data={'source_product_id':items['sunshine'],'target_product_id':target,'cases':1,
          'lot_allocations':[{'lot_id':result['lot_id'],'quantity_lb':5}],
          'occurred_at':main.get_plant_now().isoformat()}
    response=client.post('/pack/prepare',json=data,headers=headers(actors['floor']['key']))
    assert response.status_code==200,response.text
    assert not response.json()['can_commit']
    # An inventory removal is the correction escape hatch, including a declined batch.
    prepared=prepare(client,'adjust',{'lot_id':result['lot_id'],'delta_lb':-10,'reason_code':'damage_disposal',
        'note':'Held batch discarded on owner instruction','occurred_at':main.get_plant_now().isoformat()},actors['owner']['key'])
    assert prepared['can_commit'],prepared
    posted=commit(client,prepared,actors['owner']['key'],acknowledged_warnings=[w['code'] for w in prepared['warnings']])
    assert posted.status_code==200,posted.text
    assert main.lot_on_hand(db_cursor,result['lot_id'])==0


def test_wrong_oats_in_preexisting_extra_tier_still_posts_before_oats_approval(client,db_cursor,actors,items):
    db_cursor.execute("UPDATE products SET kosher_tier='extra_kosher' WHERE id=%s",(items['sunshine'],))
    prepared,result=recorded(client,actors,swapped(items))
    assert result['posted'] and result['held'] and result['kosher_tier']=='extra_kosher'
    assert posted_count(db_cursor,prepared)==1
    approved=client.post(f"/exceptions/{result['exception_id']}/approve",json={},headers=headers(actors['owner']['key']))
    assert approved.status_code==200,approved.text
    assert not approved.json()['held'] and posted_count(db_cursor,prepared)==1


def test_unknown_physical_lot_cannot_be_claimed_as_extra_oats(client,db_cursor,actors,items):
    first=prepare(client,'make',payload(items),actors['floor']['key'])
    lid=first['draft']['input_plan'][0]['lot_id']
    response=client.post('/make/prepare',json=payload(items,lot_confirmations=[
        {'lot_id':lid,'method':'different_lot','value':'unverified physical oats tag'}]),headers=headers(actors['floor']['key']))
    assert response.status_code==200,response.text
    assert not response.json()['can_commit']
    assert any(b['code']=='PHYSICAL_LOT_KOSHER_REVIEW_REQUIRED' for b in response.json()['blockers'])


def test_shared_regular_batch_packed_for_setton_posts_into_same_owner_hold(client,db_cursor,actors,items):
    # Good Ol / French Vanilla share CNS batches: the finished flag must matter
    # even when the common batch was made for a product that allows regular oats.
    _,made=recorded(client,actors,payload(items,False))
    target=product(db_cursor,'Setton finished','finished')
    db_cursor.execute('UPDATE products SET parent_batch_product_id=%s,case_size_lb=5,requires_extra_kosher_oats=true WHERE id=%s',(items['normal'],target))
    data={'source_product_id':items['normal'],'target_product_id':target,'cases':1,
        'lot_allocations':[{'lot_id':made['lot_id'],'quantity_lb':5}], 'occurred_at':main.get_plant_now().isoformat()}
    prepared=prepare(client,'pack',data,actors['floor']['key'])
    assert any(w['code']=='REGULAR_OATS_REQUIRES_OWNER_APPROVAL' for w in prepared['warnings'])
    posted=commit(client,prepared,actors['floor']['key'])
    assert posted.status_code==200,posted.text
    result=posted.json()
    assert result['posted'] and result['held'] and posted_count(db_cursor,prepared)==1
    with pytest.raises(HTTPException):kosher_tiers.require_released(db_cursor,[result['output_lot_id']])
    approved=client.post(f"/exceptions/{result['exception_id']}/approve",json={},headers=headers(actors['owner']['key']))
    assert approved.status_code==200,approved.text
    assert not approved.json()['held'] and posted_count(db_cursor,prepared)==1
