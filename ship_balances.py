"""Reviewed, short first shipments. Never edit the original ordered quantities."""
from decimal import Decimal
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


def snapshot(cur, oid):
    # Compare exact database values including dates, service lines, Ready and allocations.
    cur.execute("""SELECT jsonb_build_array(to_jsonb(s),
        (SELECT jsonb_agg(l ORDER BY id) FROM sales_order_lines l WHERE l.sales_order_id=s.id),
        (SELECT jsonb_agg(f) FROM sales_order_flags f WHERE f.so_number=s.order_number),
        (SELECT jsonb_agg(a ORDER BY id) FROM sales_order_allocations a WHERE a.sales_order_id=s.id),
        (SELECT jsonb_agg(sh.id ORDER BY sh.id) FROM shipments sh WHERE sh.sales_order_id=s.id)
        )::text AS value FROM sales_orders s WHERE s.id=%s""", (oid,))
    return cur.fetchone()['value']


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
        lines.append(dict(id=row['id'], product=row['name'], product_id=row['product_id'],
                          ordered=str(row['quantity_lb']), shipped=str(shipped), left=str(left),
                          unit=row['ordered_unit'], count=str(row['ordered_quantity']),
                          weight=str(row['ordered_case_weight_lb']), price=str(row['unit_price'])))
    if not any(Decimal(l['left'])>0 for l in lines):
        return None
    return dict(lines=lines, po=order['customer_po'], wanted=str(order['requested_ship_date']),
                customer=order['customer_id'], status=order['status'])


def quantities(plan, field):
    return ', '.join(l['product']+' '+format(Decimal(l[field]).normalize(),'f')+' lb'
                     for l in plan['lines'] if Decimal(l[field])>0)


def warning(plan):
    sent, left = quantities(plan,'shipped'), quantities(plan,'left')
    return dict(code='SHIP_SHORT_SPLIT', requires_ack=True,
                message=f'Shipping {sent}. Close this order and open another for {left}?',
                message_es=f'Sale {sent}. ¿Cerrar este pedido y abrir otro por {left}?')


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
        if left != Decimal(item['left']) or left < 0:
            changed()
        if not left:
            continue
        cur.execute("""INSERT INTO sales_order_lines(sales_order_id,product_id,quantity_lb,
                        unit_price,notes,notes_es,ordered_quantity,ordered_unit,ordered_case_weight_lb,amount)
                    SELECT %s,product_id,balance,unit_price,notes,notes_es,qty,ordered_unit,ordered_case_weight_lb,
                           round(coalesce(qty,balance)*unit_price,2)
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
        body=f'{pair}. Shipped {sent}. Left on the new order: {left}. Open it to review or cancel with a reason.',
        body_es=f'{pair}. Enviado: {sent}. Pendiente en el nuevo pedido: {left}. Ábrelo para revisar o cancelar con motivo.',
        link=order_notices.order_link(cid))


def links(cur, oid):
    if not installed(cur):
        return []
    cur.execute("""SELECT s.id,s.order_number,b.original_id=%s AS is_balance,b.undone_at IS NOT NULL AS undone
        FROM shipment_balances b JOIN sales_orders s ON s.id=CASE WHEN b.original_id=%s THEN b.balance_id ELSE b.original_id END
        WHERE %s IN (b.original_id,b.balance_id) ORDER BY b.created_at""",(oid,oid,oid))
    return [dict(r,href=order_notices.order_link(r['id'])) for r in cur.fetchall()]


def require_reopen(cur, oid):
    if any(r['is_balance'] != r['undone'] for r in links(cur,oid)):
        stop('SPLIT_ALREADY_COVERED','This would count the balance twice. Check the linked order first.',
             'Esto contaría dos veces el saldo. Revisa primero el pedido vinculado.')


def check_void(cur, txn, lock=False):
    if not installed(cur):
        return None
    cur.execute("""SELECT b.*,sl.sales_order_line_id AS line_id,sl.quantity_lb AS shipped
                   FROM shipment_balances b JOIN shipment_lines sl USING(shipment_id)
                   WHERE sl.transaction_id=%s""" + (' FOR UPDATE OF b' if lock else ''),(txn,))
    row = cur.fetchone()
    if not row:
        return None
    if lock:
        for oid in (row['original_id'],row['balance_id']):
            cur.execute('SELECT id FROM sales_orders WHERE id=%s FOR UPDATE',(oid,))
            cur.execute('SELECT id FROM sales_order_lines WHERE sales_order_id=%s ORDER BY id FOR UPDATE',(oid,))
    if (snapshot(cur,row['original_id']) != row['original_snapshot']
            or snapshot(cur,row['balance_id']) != row['balance_snapshot']):
        stop('BALANCE_CHANGED',
             'The original or balance order changed or shipped. Nothing voided. Ask the owner to review both orders and their receipts.',
             'El pedido original o el del saldo cambió o se envió. No se anuló nada. Pide al dueño revisar ambos pedidos y sus recibos.')
    return row


def undo(api,cur,row,actor,reason):
    # A shipment can have several voidable stock entries. On the first void
    # withdraw the child and return all outstanding demand to the original.
    oid,cid = row['original_id'],row['balance_id']
    if not row['undone_at']:
        api._apply_state_change(cur,{'id':cid,'status':'confirmed'},state='cancelled',reason='superseded',
                                note=reason,related_so_id=oid,changed_by=actor)
        api._apply_state_change(cur,{'id':oid,'status_before_exit':row['before_order']['status']},
                                state='open',reason=None,note=reason,related_so_id=None,changed_by=actor)
    cur.execute("""UPDATE sales_order_lines SET quantity_shipped_lb=quantity_shipped_lb-%s,
        line_status=CASE WHEN quantity_shipped_lb=%s THEN 'pending' ELSE 'partial' END
        WHERE id=%s AND sales_order_id=%s AND quantity_shipped_lb>=%s""",
        (row['shipped'],row['shipped'],row['line_id'],oid,row['shipped']))
    if cur.rowcount!=1:
        changed()
    cur.execute("""SELECT 1 FROM shipment_lines l JOIN ledger_current_transactions t ON t.id=l.transaction_id
                   WHERE l.shipment_id=%s AND t.effective_status='posted'""",(row['shipment_id'],))
    more = bool(cur.fetchone())
    if not more:
        cur.execute("""UPDATE sales_order_lines l SET line_status='pending',quantity_shipped_lb=0
                       FROM products p WHERE l.product_id=p.id AND l.sales_order_id=%s
                       AND p.is_service AND l.line_status='fulfilled'""",(oid,))
    cur.execute('UPDATE sales_orders SET status=%s WHERE id=%s',
                ('partial_ship' if more else row['before_order']['status'],oid))
    cur.execute("""UPDATE shipment_balances SET undone_at=coalesce(undone_at,clock_timestamp()),
        undone_by=coalesce(undone_by,%s),undo_reason=coalesce(undo_reason,%s),
        original_snapshot=%s,balance_snapshot=%s WHERE shipment_id=%s""",
        (actor,reason,snapshot(cur,oid),snapshot(cur,cid),row['shipment_id']))
