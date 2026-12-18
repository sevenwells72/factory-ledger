"""Reviewed, short first shipments. Never edit the original ordered quantities."""
import json
from decimal import Decimal
from stock_check import EPSILON
from fastapi import HTTPException
from psycopg2.extras import Json
import order_notices
import person_notices


def enabled(cur):
    cur.execute("SELECT 1 FROM migration_markers WHERE name='124_ship_balances'")
    return bool(cur.fetchone())


def installed(cur):
    cur.execute("SELECT 1 WHERE to_regclass('shipment_balances') IS NOT NULL")
    return bool(cur.fetchone())


def stop(code, en, es):
    raise HTTPException(409, dict(error_code=code, message=en, message_es=es))


def changed():
    stop('SHORT_CHANGED', 'This order changed. Review the shipment and remaining quantities again.',
         'El pedido cambió. Revisa de nuevo el envío y las cantidades pendientes.')


def snapshot(cur,oid):
    cur.execute('SELECT state,state_reason,order_number FROM sales_orders WHERE id=%s',(oid,))
    row=dict(cur.fetchone())
    cur.execute("""SELECT id,product_id,quantity_lb,quantity_shipped_lb,line_status='cancelled' AS cancelled
                   FROM sales_order_lines WHERE sales_order_id=%s ORDER BY id""",(oid,))
    row['lines']=[dict(r) for r in cur.fetchall()]
    cur.execute("""SELECT DISTINCT x.transaction_id,s.shipment_id FROM (
           SELECT transaction_id,sales_order_line_id FROM shipment_lines UNION
           SELECT transaction_id,sales_order_line_id FROM sales_order_shipments) x
           JOIN sales_order_lines l ON l.id=x.sales_order_line_id
           JOIN ledger_current_transactions t ON t.id=x.transaction_id
           LEFT JOIN shipment_lines s ON s.transaction_id=t.id
           WHERE l.sales_order_id=%s AND t.effective_status='posted' ORDER BY 1,2""",(oid,))
    row['standing']=[dict(r) for r in cur.fetchall()]
    return json.dumps(row,default=str)


def comparable(value):
    data=json.loads(value,parse_float=Decimal)
    if isinstance(data,list):  # Original 124 stored whole rows.
        order,lines,_,_,ships=data
        return (order['state'],order['state_reason'],
                [(l['id'],l['product_id'],Decimal(l['quantity_lb']),Decimal(l['quantity_shipped_lb']),
                  l['line_status']=='cancelled') for l in lines or []],sorted(ships or []))
    return (data['state'],data['state_reason'],
            [(l['id'],l['product_id'],Decimal(l['quantity_lb']),Decimal(l['quantity_shipped_lb']),
              l['cancelled']) for l in data['lines']],
            sorted({x['shipment_id'] for x in data['standing'] if x['shipment_id']}))


def retained(cur,oid,requested):
    cur.execute("SELECT external_order_reference,source_document_id,order_number FROM sales_orders WHERE id=%s",(oid,))
    order=cur.fetchone()
    cur.execute("""SELECT DISTINCT run_id FROM run_coverage c JOIN sales_order_lines l ON l.id=c.sales_order_line_id
                   WHERE l.sales_order_id=%s ORDER BY run_id""",(oid,))
    runs=[r['run_id'] for r in cur.fetchall()]
    cur.execute("SELECT id FROM production_schedule WHERE %s=ANY(linked_order_numbers) ORDER BY id",(order['order_number'],))
    schedule=[r['id'] for r in cur.fetchall()]
    cur.execute("""SELECT l.id,p.name FROM sales_order_lines l JOIN products p ON p.id=l.product_id
                   WHERE p.is_service AND l.sales_order_id=%s AND l.line_status NOT IN ('fulfilled','cancelled')
                   ORDER BY l.id""",(oid,))
    sent={r['line_id'] for r in requested}
    services=[r['name'] for r in cur.fetchall() if r['id'] not in sent]
    def labels(i):
        parts=[]
        for title,values in [(('Outside reference','Referencia externa'),[order['external_order_reference']]),
                (('Source document','Documento original'),[order['source_document_id']]),
                (('Production run','Producción'),runs),(('Production schedule','Plan de producción'),schedule),
                (('Unshipped service','Servicio pendiente'),services)]:
            for v in values:
                if v:
                    parts.append(title[i]+' '+('#' if isinstance(v,int) else '')+str(v))
        return ((' Stays on the original order — ',' Queda en el pedido original — ')[i]+' · '.join(parts)+'.') if parts else ''
    return [labels(0),labels(1)]


def review(cur, order, original, requested):
    if not order or order['status']=='partial_ship' or any(l['quantity_shipped_lb'] or
            l['line_status'] in ('fulfilled','partial') for l in original):
        return None
    if not enabled(cur):
        return None
    amounts = {}
    for item in requested:
        if not item['product']['is_service']:
            amounts[item['line_id']] = Decimal(str(item['quantity_lb'])).quantize(Decimal('0.0001'), rounding='ROUND_HALF_UP')
    if not amounts:
        return None
    cur.execute("""SELECT l.id,l.product_id,p.name,l.quantity_lb,l.ordered_unit,l.ordered_quantity,
                   l.ordered_case_weight_lb,l.unit_price FROM sales_order_lines l JOIN products p ON p.id=l.product_id
                   WHERE l.sales_order_id=%s AND NOT coalesce(p.is_service,false)
                   AND l.line_status NOT IN ('cancelled','fulfilled') ORDER BY l.id""", (order['id'],))
    lines = []
    for row in cur.fetchall():
        shipped = amounts.get(row['id'], Decimal(0))
        left = row['quantity_lb'] - shipped
        if shipped and 0 < left <= Decimal(str(EPSILON)):
            left = Decimal(0)
        lines.append(dict(id=row['id'], product=row['name'], product_id=row['product_id'],
                          ordered=str(row['quantity_lb']), shipped=str(shipped), left=str(left),
                          unit=row['ordered_unit'], count=str(row['ordered_quantity']),
                          weight=str(row['ordered_case_weight_lb']), price=str(row['unit_price'])))
    if not any(Decimal(l['left'])>0 for l in lines):
        return None
    return dict(lines=lines, retained=retained(cur,order['id'],requested), po=order['customer_po'], wanted=str(order['requested_ship_date']),
                customer=order['customer_id'], status=order['status'])


def quantities(plan, field):
    return ', '.join(l['product']+' '+format(Decimal(l[field]).normalize(),'f')+' lb'
                     for l in plan['lines'] if Decimal(l[field])>0)


def warning(plan):
    sent, left = quantities(plan,'shipped'), quantities(plan,'left')
    return dict(code='SHIP_SHORT_SPLIT', requires_ack=True,
                message=f'Shipping {sent}. Close this order and open another for {left}?'+plan['retained'][0],
                message_es=f'Sale {sent}. ¿Cerrar este pedido y abrir otro por {left}?'+plan['retained'][1])


def finish(api, cur, request, actor, order, result, plan, receipt):
    oid = order['id']
    # Copy the stored unit conversion proportionally. No re-pricing from today's catalog.
    if not actor.get('id'):
        stop('SHORT_PERSON', 'Choose your name and review this shipment again.',
             'Elige tu nombre y vuelve a revisar este envío.')
    api._require_order_close_policy(cur, request, order, 'short_closed')
    cur.execute("""INSERT INTO sales_orders(order_number,customer_id,customer_po,requested_ship_date,
                   status,notes,notes_es) SELECT '',customer_id,customer_po,requested_ship_date,
                   'confirmed',notes,notes_es FROM sales_orders WHERE id=%s RETURNING id,order_number""", (oid,))
    child = cur.fetchone()
    cid = child['id']
    api._record_actor_write(cur, request, 'sales_orders',cid)
    for item in plan['lines']:
        cur.execute('SELECT quantity_lb-quantity_shipped_lb AS remaining FROM sales_order_lines WHERE id=%s',
                    (item['id'],))
        left = cur.fetchone()['remaining']
        if Decimal(item['shipped']) and 0 < left <= Decimal(str(EPSILON)):
            continue
        if left != Decimal(item['left']) or left < 0:
            changed()
        if not left:
            continue
        cur.execute("""INSERT INTO sales_order_lines(sales_order_id,product_id,quantity_lb,
                        unit_price,notes,notes_es,ordered_quantity,ordered_unit,ordered_case_weight_lb,amount)
                    SELECT %s,product_id,balance,unit_price,notes,notes_es,qty,ordered_unit,ordered_case_weight_lb,
                           round(qty*unit_price,2)
                    FROM (SELECT l.*,quantity_lb-quantity_shipped_lb AS balance,
                       ordered_quantity*(quantity_lb-quantity_shipped_lb)/quantity_lb AS qty
                       FROM sales_order_lines l WHERE id=%s) sub RETURNING id""", (cid,item['id']))
        api._record_actor_write(cur, request, 'sales_order_lines',cur.fetchone()['id'])
    api._release_order_reservations(cur,oid,'order_closed',api.caller_source_tag(request))
    api._apply_state_change(cur,order,state='closed',reason='short_closed',
                            note='Balance / Saldo · '+child['order_number'],related_so_id=cid,changed_by=actor['name'])
    cur.execute("""INSERT INTO shipment_balances(shipment_id,original_id,balance_id,created_by,
                   before_order,reviewed,original_snapshot,balance_snapshot)
                   VALUES (%s,%s,%s,%s,%s,%s,%s,%s)""",
                (result['shipment_id'],oid,cid,actor['id'],Json({'status':order['status']}),
                 Json(plan),snapshot(cur,oid),snapshot(cur,cid)))
    result.update(order_status='shipped',balance_order=dict(child))
    sent,left = quantities(plan,'shipped'),quantities(plan,'left')
    pair = order['order_number']+' → '+child['order_number']
    person_notices.notify(api,cur,to=['Luz'],kind='ship_balance',source_key='ship_balance:'+receipt,
        subject='Short shipment · '+pair, subject_es='Envío parcial · '+pair,
        body=f'{pair}. Shipped {sent}. Left on the new order: {left}. Open it to review or cancel with a reason.'+plan['retained'][0],
        body_es=f'{pair}. Enviado: {sent}. Pendiente en el nuevo pedido: {left}. Ábrelo para revisar o cancelar con motivo.'+plan['retained'][1],
        link=order_notices.order_link(cid))


def links(cur, oid):
    if not installed(cur):
        return []
    cur.execute("""SELECT s.id,s.order_number,s.external_order_reference,b.original_id=%s AS is_balance,b.undone_at IS NOT NULL AS undone
        FROM shipment_balances b JOIN sales_orders s ON s.id=CASE WHEN b.original_id=%s THEN b.balance_id ELSE b.original_id END
        WHERE %s IN (b.original_id,b.balance_id) ORDER BY b.created_at""",(oid,oid,oid))
    return [dict(r,href=order_notices.order_link(r['id'])) for r in cur.fetchall()]


def require_reopen(cur, oid):
    if any(r['is_balance'] != r['undone'] for r in links(cur,oid)):
        stop('SPLIT_ALREADY_COVERED','This would count the balance twice. Check the linked order first.',
             'Esto contaría dos veces el saldo. Revisa primero el pedido vinculado.')


def is_split(cur, txn):
    if not installed(cur):
        return False
    cur.execute("""SELECT 1 FROM shipment_balances b JOIN shipment_lines l USING(shipment_id)
                   WHERE l.transaction_id=%s""",(txn,))
    return bool(cur.fetchone())


def check_void(cur, txn, lock=False):
    if not installed(cur):
        return None
    cur.execute("""SELECT b.*
                   FROM shipment_balances b JOIN shipment_lines sl USING(shipment_id)
                   WHERE sl.transaction_id=%s""" + (' FOR UPDATE OF b' if lock else ''),(txn,))
    row = cur.fetchone()
    if not row:
        return None
    if lock:
        for oid in (row['original_id'],row['balance_id']):
            cur.execute('SELECT id FROM sales_orders WHERE id=%s FOR UPDATE',(oid,))
            cur.execute('SELECT id FROM sales_order_lines WHERE sales_order_id=%s ORDER BY id FOR UPDATE',(oid,))
    orig=snapshot(cur,row['original_id'])
    child=snapshot(cur,row['balance_id'])
    target=json.loads(child)
    if target['standing']:
        standing=', '.join(f"#{r['shipment_id']} (#{r['transaction_id']})" for r in target['standing'])
        number=target['order_number']
        stop('BALANCE_SHIPPED',
             f'Void the remaining shipment entries on {number} first — {standing}. Then review this void again.',
             f'Anula primero las entradas de envío de {number} — {standing}. Después revisa esta anulación.')
    row['child_state']=target['state']
    row['reopen']=not row['undone_at'] and json.loads(orig)['state_reason']=='short_closed'
    if (comparable(orig)!=comparable(row['original_snapshot']) or
            comparable(child)!=comparable(row['balance_snapshot'])):
        row['review']={'original':json.loads(orig),'balance':target,'reopen':row['reopen']}
    return row


def undo(api,cur,row,actor,reason,context,result):
    # A shipment can have several voidable stock entries. On the first void
    # withdraw the child and return all outstanding demand to the original.
    oid,cid = row['original_id'],row['balance_id']
    if not row['undone_at']:
        if row['child_state']=='open':
            api._release_order_reservations(cur,cid,'order_cancelled',actor)
            api._apply_state_change(cur,{'id':cid,'status':'confirmed'},state='cancelled',reason='superseded',
                                note=reason,related_so_id=oid,changed_by=actor)
        if row['reopen']:
            api._apply_state_change(cur,{'id':oid,'status_before_exit':row['before_order']['status']},
                                state='open',reason=None,note=reason,related_so_id=None,changed_by=actor)
    import order_shipment_sync
    order_shipment_sync.apply(api, cur, context, result, empty_status=row['before_order']['status'])
    cur.execute("""UPDATE shipment_balances SET undone_at=coalesce(undone_at,clock_timestamp()),
        undone_by=coalesce(undone_by,%s),undo_reason=coalesce(undo_reason,%s),
        original_snapshot=%s,balance_snapshot=%s WHERE shipment_id=%s""",
        (actor,reason,snapshot(cur,oid),snapshot(cur,cid),row['shipment_id']))
