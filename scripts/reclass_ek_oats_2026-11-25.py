#!/usr/bin/env python3
"""One append-only correction, DRY RUN by default. Never connects to production.

Usage: .venv-test/bin/python scripts/reclass_ek_oats_2026-11-25.py \
  --db-url-file /path/to/staging-db-url.txt --actor-id <named-owner-id> [--apply]

A future production correction needs a separately authorized tool/change: this
script deliberately refuses production even in dry-run mode. No supplier lot is
inferred or changed, including 261115. The original receipt and lot stay intact.
"""
import argparse
from decimal import Decimal
import json
import os
from pathlib import Path
import sys
from urllib.parse import unquote, urlsplit

import psycopg2
from psycopg2.extras import Json, RealDictCursor

LOT = '26-11-25-QUAL-002'
RECEIPT = 'RCV-261125-003'
QUANTITY = Decimal('43750')
REASON = 'data-entry error'
REF = 'jygmyvxnxdjiiilhxseq'
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))


def safe_target(url):
    """Allow only the known fl-staging project or the isolated local test DB."""
    if any(os.getenv(k) for k in ('PGHOST','PGHOSTADDR','PGSERVICE','PGSERVICEFILE','PGOPTIONS')):
        raise ValueError('Refusing libpq environment routing overrides')
    p = urlsplit(url)
    host, user = (p.hostname or '').lower(), unquote(p.username or '')
    if p.scheme not in ('postgres','postgresql') or p.query or p.fragment:
        raise ValueError('Use a PostgreSQL URI without routing options')
    staging = p.port in (None,5432) and (host == f'db.{REF}.supabase.co' or
        (host in ('aws-1-us-east-1.pooler.supabase.com','aws-0-us-east-1.pooler.supabase.com') and user == f'postgres.{REF}'))
    local = host in ('127.0.0.1','localhost') and p.path == '/factory_ledger_test'
    if 'vrafvwcdpcijvxdvefpr' in unquote(url) or not (staging or local):
        raise ValueError('Refusing target: only fl-staging or local factory_ledger_test is allowed')


def plan(cur, actor_id, *, lock=False):
    cur.execute('SELECT id,name,role,active FROM actors WHERE id=%s' + (' FOR SHARE' if lock else ''), (actor_id,))
    actor = cur.fetchone()
    if not actor or not actor['active'] or actor['role'] != 'owner' or not actor['name'].strip():
        raise ValueError('Choose an active, named owner actor')
    cur.execute("SELECT id,name,odoo_code FROM products WHERE odoo_code IN ('11032','11032-EK') AND type='ingredient' AND active IS DISTINCT FROM false")
    products = {p['odoo_code']: dict(p) for p in cur.fetchall()}
    if len(products) != 2:
        raise ValueError('Apply migration 100 first; both oats ingredients must exist')
    cur.execute('SELECT * FROM lots WHERE product_id=%s AND lot_code=%s' + (' FOR UPDATE' if lock else ''), (products['11032']['id'], LOT))
    source = cur.fetchone()
    if not source or source['status'] == 'merged':
        raise ValueError('Original Oats lot is missing or merged')
    cur.execute('SELECT id FROM lots WHERE product_id=%s AND lot_code=%s', (products['11032-EK']['id'], LOT))
    if cur.fetchone():
        raise ValueError('Destination lot already exists; refuse a repeat or ambiguous correction')
    # Lifetime use, including later-voided use, is intentionally a refusal.
    cur.execute('SELECT 1 FROM transaction_lines WHERE lot_id=%s AND quantity_lb<0 LIMIT 1', (source['id'],))
    if cur.fetchone():
        raise ValueError('REFUSED: quantity from this lot has already been used or removed')
    cur.execute('SELECT 1 FROM ingredient_lot_consumption WHERE ingredient_lot_id=%s LIMIT 1', (source['id'],))
    if cur.fetchone():
        raise ValueError('REFUSED: ingredient consumption exists for this lot')
    cur.execute('''SELECT tx.id,tx.supplier_id,tx.shipper_name,tx.bol_reference,tx.receipt_number,
        sum(tl.quantity_lb) AS quantity_lb
        FROM transactions tx JOIN ledger_current_transactions t ON t.id=tx.id
        JOIN ledger_current_transaction_lines tl ON tl.transaction_id=t.id
        WHERE tl.lot_id=%s AND t.effective_status='posted' AND tx.status='posted'
          AND tx.type='receive' AND tx.receipt_number=%s GROUP BY tx.id''', (source['id'], RECEIPT))
    receipts = cur.fetchall()
    if len(receipts) != 1 or receipts[0]['quantity_lb'] != QUANTITY:
        raise ValueError('The exact original 43,750 lb receipt could not be verified')
    receipt = dict(receipts[0])
    cur.execute('''SELECT COALESCE(sum(tl.quantity_lb),0) AS lb FROM ledger_current_transaction_lines tl
        JOIN ledger_current_transactions t ON t.id=tl.transaction_id
        WHERE tl.lot_id=%s AND t.effective_status='posted' AND t.status='posted' ''', (source['id'],))
    if cur.fetchone()['lb'] != QUANTITY:
        raise ValueError('The untouched lot must still hold exactly 43,750 lb')
    if source['supplier_id'] is None or source['supplier_id'] != receipt['supplier_id']:
        raise ValueError('Supplier linkage is missing or inconsistent; do not infer it')
    if not source['supplier_lot_code'] or source['lot_type'] in ('pooled','unidentified'):
        raise ValueError('Supplier lot must be recorded and identified, never inferred')
    cur.execute('SELECT supplier_id,supplier_name,supplier_lot_code,quantity_lb,notes FROM lot_supplier_codes WHERE lot_id=%s ORDER BY id', (source['id'],))
    supplier_links = [dict(r) for r in cur.fetchall()]
    if any(r['supplier_lot_code'] and r['supplier_lot_code'] != source['supplier_lot_code'] for r in supplier_links):
        raise ValueError('Conflicting supplier lots; refuse to reclassify pooled stock')
    public = {'reason': REASON, 'reason_code': 'data_entry_error', 'actor': dict(actor),
        'original_receipt': receipt, 'cns_lot_code': LOT,
        'supplier_id': source['supplier_id'], 'supplier_lot_code': source['supplier_lot_code'],
        'supplier_links': supplier_links,
        'transaction': {'type': 'adjust', 'lines': [
            {'product_id': products['11032']['id'], 'product': products['11032']['name'], 'lot_id': source['id'], 'quantity_lb': -QUANTITY},
            {'product_id': products['11032-EK']['id'], 'product': products['11032-EK']['name'], 'lot_id': 'NEW (same CNS lot code)', 'quantity_lb': QUANTITY}]},
        'new_records': ['one ADJ receipt and two ledger lines', 'one destination lot with original received date and supplier links',
                        'lot_reassignments.original_receive_id linking the original receipt',
                        'transaction_substitutions + trace event linking source and destination lots']}
    return public, dict(source), products, receipt, supplier_links


def post(cur, actor_id):
    """Caller owns the transaction; every check is repeated under source-lot lock."""
    cur.execute('SELECT pg_advisory_xact_lock(3)')
    info, source, products, receipt, links = plan(cur, actor_id, lock=True)
    # Same receipt allocator as the application; lazy import never starts main.
    import write_tickets
    cur.execute("SELECT (clock_timestamp() AT TIME ZONE 'America/New_York')::date AS day")
    number = write_tickets.allocate_receipt(cur, 'adjust', cur.fetchone()['day'])
    note = f'{REASON}: {RECEIPT}; Semican item 10KGFLOA50, SO CV264307. Reclassify untouched {LOT} from Oats to Oats – Extra Kosher. Supplier lot copied exactly, not newly verified.'
    cur.execute('''INSERT INTO lots(product_id,lot_code,received_at,entry_source,entry_source_notes,
        supplier_id,supplier_lot_code,lot_type,identity_status)
        VALUES (%s,%s,%s,'adjusted',%s,%s,%s,%s,%s) RETURNING id''',
        (products['11032-EK']['id'], LOT, source['received_at'] or source['created_at'], note,
         source['supplier_id'], source['supplier_lot_code'], source['lot_type'], source['identity_status']))
    dest = cur.fetchone()['id']
    actor = info['actor']
    cur.execute('''INSERT INTO transactions(type,notes,adjust_reason,reason_code,operator_id,entered_by_actor_id,
        receipt_number,supplier_id,bol_reference)
        VALUES ('adjust',%s,%s,'data_entry_error',%s,%s,%s,%s,%s) RETURNING id,occurred_at,business_date''',
        (note, REASON, actor['name'], actor_id, number, source['supplier_id'], receipt['bol_reference']))
    txn = dict(cur.fetchone())
    for pid,lid,qty in ((products['11032']['id'],source['id'],-QUANTITY),(products['11032-EK']['id'],dest,QUANTITY)):
        cur.execute('INSERT INTO transaction_lines(transaction_id,product_id,lot_id,quantity_lb) VALUES (%s,%s,%s,%s)', (txn['id'],pid,lid,qty))
    for row in links:
        cur.execute('''INSERT INTO lot_supplier_codes(lot_id,supplier_id,supplier_name,supplier_lot_code,quantity_lb,notes)
            VALUES (%s,%s,%s,%s,%s,%s)''', (dest, row['supplier_id'],row['supplier_name'],row['supplier_lot_code'],row['quantity_lb'],row['notes']))
    cur.execute('''INSERT INTO lot_reassignments(lot_id,lot_code,from_product_id,from_product_name,to_product_id,
        to_product_name,quantity_affected,uom,reason_code,reason_notes,reassigned_by,original_receive_id)
        VALUES (%s,%s,%s,%s,%s,%s,%s,'lb','data_entry_error',%s,%s,%s)''',
        (dest,LOT,products['11032']['id'],products['11032']['name'],products['11032-EK']['id'],products['11032-EK']['name'],QUANTITY,note,actor['name'],receipt['id']))
    cur.execute('''INSERT INTO transaction_substitutions(transaction_id,ingredient_product_id,substitute_product_id,lot_id,reason_code,note,actor_id)
        VALUES (%s,%s,%s,%s,'data_entry_error',%s,%s)''', (txn['id'],products['11032']['id'],products['11032-EK']['id'],dest,note,actor_id))
    cur.execute('''INSERT INTO trace_events(event_type,epcis_type,transaction_id,occurred_at,business_date,operator_id)
        VALUES ('adjust','transformation',%s,%s,%s,%s) RETURNING id''', (txn['id'],txn['occurred_at'],txn['business_date'],actor['name']))
    event = cur.fetchone()['id']
    for lid,role,qty in ((source['id'],'input',-QUANTITY),(dest,'output',QUANTITY)):
        cur.execute('INSERT INTO trace_event_lots(trace_event_id,lot_id,role,quantity_lb) VALUES (%s,%s,%s,%s)', (event,lid,role,qty))
    return {'receipt_number':number,'transaction_id':txn['id'],'source_lot_id':source['id'],'destination_lot_id':dest,'quantity_lb':QUANTITY}


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--db-url-file',type=Path,required=True)
    ap.add_argument('--actor-id',type=int,required=True)
    ap.add_argument('--apply',action='store_true')
    args=ap.parse_args()
    url=args.db_url_file.read_text().strip()
    safe_target(url)
    with psycopg2.connect(url,cursor_factory=RealDictCursor,connect_timeout=10) as conn:
        with conn.cursor() as cur:
            if not args.apply:
                cur.execute('SET TRANSACTION READ ONLY')
            cur.execute("SET LOCAL lock_timeout='5s'")
            info,*_=plan(cur,args.actor_id,lock=args.apply)
            print(json.dumps(info,indent=2,ensure_ascii=False,default=str))
            if args.apply:
                print('POSTED: '+json.dumps(post(cur,args.actor_id),default=str))
            else:
                print('DRY RUN: nothing posted')


if __name__=='__main__':
    try:
        main()
    except (ValueError,psycopg2.Error) as exc:
        # psycopg connection errors can contain credentials: report only safe text.
        sys.exit(str(exc) if isinstance(exc,ValueError) else 'Database operation failed; transaction rolled back')
