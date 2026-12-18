"""Reconcile an order inside the same transaction as a ship correction."""
from decimal import Decimal

import exceptions_enforcement as errors
import order_notices
import person_notices
import permissions


def review():
    errors.fail(409, 'SHIP_ORDER_REVIEW',
                'This order changed after shipping. Nothing changed here. Ask Michael to check the order and shipment before correcting it.',
                message_es='El pedido cambió después del envío. No se cambió nada aquí. Pide a Michael que revise el pedido y el envío antes de corregirlo.')


def michael(cur, actor):
    # Same named-owner boundary as supplier joins. Never trust a client actor name.
    if (not actor or not actor.get('id') or permissions.role_of(actor) != permissions.OWNER
            or actor['id'] != person_notices.recipient_actor(cur, 'Michael')):
        return False
    cur.execute("SELECT 1 FROM actors WHERE id=%s AND role='owner' AND active FOR SHARE", (actor['id'],))
    return bool(cur.fetchone())


def changes(cur, order, after):
    """Order decisions only. A photo, a Ready flag and another ledger correction are not edits."""
    oid = order['id']
    cur.execute("""SELECT action, payload, response->'after_shipping' AS correction,
                          operator_id AS who, committed_at AS at, actor_id
                   FROM write_tickets WHERE status='committed' AND committed_at>%s
                   AND payload->>'order_id'=%s AND action IN ('update_order_line','update_order_header',
                      'update_order_status','add_order_lines','cancel_order_line','close_order',
                      'cancel_order','reopen_order') ORDER BY committed_at,id""", (after, str(oid)))
    events = []
    for r in cur.fetchall():
        p = r['payload']
        events.append(dict(action=r['action'], at=r['at'], who=person_notices.name_of(cur,r['actor_id']) or r['who'],
                           fields={k:p[k] for k in ('quantity_lb','unit_price','status','line_id','reason',
                               'requested_ship_date','customer_po','fields') if k in p},
                           correction=r['correction']))
    # Direct changes may only have the actor, route and target in the audit.
    cur.execute("""SELECT operator_id, created_at, target_id, target_table, route
                   FROM actor_write_audit WHERE created_at>%s AND route<>'/tickets/{ticket}/commit'
                     AND ((target_table='sales_orders' AND target_id=%s)
                     OR (target_table='sales_order_lines' AND target_id IN
                         (SELECT id FROM sales_order_lines WHERE sales_order_id=%s)))
                   ORDER BY created_at,id""", (after,oid,oid))
    for r in cur.fetchall():
        line = r['target_table']=='sales_order_lines'
        events.append(dict(action='direct_line' if line else 'direct_order', at=r['created_at'],
                           who=r['operator_id'], fields={'line_id':r['target_id']} if line else {},
                           route=r['route']))
    if not any(e['action']=='add_order_lines' for e in events):
        cur.execute("""SELECT id,created_at FROM sales_order_lines
                       WHERE sales_order_id=%s AND created_at>%s ORDER BY id""",(oid,after))
        for r in cur.fetchall():
            events.append(dict(action='add_order_lines',at=r['created_at'],who=None,fields={'line_id':r['id']}))
    # The close ticket already records the decision. Keep the state
    # fallback for older orders and for a later direct change.
    if order['state']=='closed' and order['state_changed_at'] and any(
            e['action']=='close_order' and e['at']>=order['state_changed_at']
            and e['fields'].get('reason')==order['state_reason'] for e in events):
        return events
    if (order['state'] != 'open' or order['status'] in ('invoiced','cancelled')
            or (order['state_changed_at'] and order['state_changed_at'] > after)):
        events.append(dict(action='state', at=order['state_changed_at'],who=order['state_changed_by'],
                           fields={'status':order['state'],'reason':order['state_reason']}))
    return events


def context(api, cur, txn, *, lock=False, split=False, actor=None, event='void',
            preview=False, approved=None):
    # Some older shipments have only the line-to-transaction link.
    cur.execute("""SELECT DISTINCT l.sales_order_id, l.id AS line_id, sl.shipment_id, t.created_at, p.name
        FROM transactions t
        JOIN (SELECT sales_order_line_id FROM sales_order_shipments WHERE transaction_id=%s
              UNION SELECT sales_order_line_id FROM shipment_lines WHERE transaction_id=%s) x ON true
        JOIN sales_order_lines l ON l.id=x.sales_order_line_id JOIN products p ON p.id=l.product_id
        LEFT JOIN shipment_lines sl ON sl.transaction_id=t.id AND sl.sales_order_line_id=l.id
        WHERE t.id=%s AND t.type='ship'""", (txn, txn, txn))
    rows = cur.fetchall()
    if not rows:
        return None
    if len({(r['sales_order_id'], r['shipment_id']) for r in rows}) != 1:
        review()
    row = dict(rows[0], name=', '.join(sorted(r['name'] for r in rows)))
    oid = row['sales_order_id']
    cur.execute('SELECT * FROM sales_orders WHERE id=%s' + (' FOR NO KEY UPDATE' if lock else ''), (oid,))
    order = cur.fetchone()
    if lock:
        api._lock_sales_order_lines(cur, oid)
    ctx = {**row, 'order_number': order['order_number'], 'txn': txn, 'targets':sorted(r['line_id'] for r in rows)}
    if split and not split.get('review'):
        return ctx
    if split and split['reopen']:
        order=dict(order,state='open',status=split['before_order']['status'])
    events = changes(cur, order, row['created_at'])
    lines, status = plan(cur, order, ctx, txn, event == 'restore')
    affected = {l['id'] for l in lines if l['affected']}
    events = [e for e in events if not e['fields'].get('line_id') or e['fields']['line_id'] in affected]
    excess = any(l['over'] for l in lines)
    if split or events or excess or (event == 'restore' and (preview or approved)):
        if not michael(cur,actor):
            if split:
                errors.fail(409,'BALANCE_CHANGED','The linked orders changed. Ask Michael to review both before voiding.',
                            message_es='Cambiaron los pedidos vinculados. Pide a Michael que revise ambos antes de anular.')
            review()
        import write_tickets as wt
        data = dict(order=order, lines=lines, changes=events, status=status, event=event, txn=txn)
        if split:
            data['split']=split['review']
        stamp = wt.canonical_hash(wt.json_value(api, data))
        if preview:
            ctx['review_hash'] = stamp
            ctx['review'] = summary(api, data)
        elif not approved or approved != stamp:
            errors.fail(409,'SHIP_ORDER_REVIEW',
                'Review this shipment on its receipt again. Confirm the current order and type a reason before recording.',
                message_es='Revisa de nuevo este envío en su recibo. Confirma el pedido actual y escribe un motivo antes de registrar.')
    elif approved:
        review()
    return ctx


_ACTIONS = {
    'update_order_line': ('Changed line','Cambió la línea'),
    'update_order_header': ('Edited order details','Cambió datos del pedido'),
    'update_order_status': ('Changed status','Cambió el estado'),
    'add_order_lines': ('Added products','Agregó productos'),
    'cancel_order_line': ('Cancelled line','Canceló la línea'),
    'close_order': ('Closed order','Cerró el pedido'),
    'cancel_order': ('Cancelled order','Canceló el pedido'),
    'reopen_order': ('Reopened order','Reabrió el pedido'),
    'state': ('Order state','Estado del pedido'),
    'direct_line': ('Edited line directly','Cambió la línea directamente'),
    'direct_order': ('Edited order directly','Cambió el pedido directamente'),
}


_REASONS = {
    'short_closed': ('Closed short','Cerrado con saldo'),
    'shipped_recorded': ('Shipment recorded','Envío registrado'),
    'shipped_not_recorded': ('Shipment not recorded','Envío sin registrar'),
    'customer_cancelled': ('Customer cancelled','El cliente canceló'),
    'cns_declined': ('Order declined','Pedido rechazado'),
    'duplicate': ('Duplicate','Duplicado'),
    'superseded': ('Replaced','Reemplazado'),
    'other': ('Other','Otro'),
}


def summary(api, data):
    order, lines = data['order'], data['lines']
    restore = data['event']=='restore'
    def describe(i):
        def t(en,es):
            return (en,es)[i]
        action = t('Restore','Restaurar') if restore else t('Void','Anular')
        parts = [f"{action} #{data['txn']} · {order['order_number']}"]
        if data.get('split'):
            child=data['split']['balance']
            effect=t('Cancel linked balance','Cancelar saldo vinculado') if child['state']=='open' else t('Keep linked order','Mantener pedido vinculado')
            parts.append(effect+' '+child['order_number']+' · '+order_notices.status_words(child['state'])[i])
            parts.extend(f"#{l['id']} · {l['quantity_lb']} lb" for l in child['lines'])
        if data['changes']:
            parts.append(t('Changes after shipping','Cambios después del envío'))
        for change in data['changes']:
            when = change['at']
            at = when.astimezone(api.PLANT_TIMEZONE).strftime('%Y-%m-%d %H:%M:%S %Z') if when else t('Time unknown','Hora desconocida')
            who = change['who'] or t('Person not recorded','Persona sin registrar')
            f = change['fields']
            detail = _ACTIONS[change['action']][i]
            if f.get('line_id'):
                detail += ' #' + str(f['line_id'])
            correction = change.get('correction') or {}
            if 'old_quantity_lb' in correction:
                detail += f" · {correction['old_quantity_lb']} → {correction['new_quantity_lb']} lb"
            elif f.get('quantity_lb') is not None:
                detail += f" · {f['quantity_lb']} lb"
            if f.get('unit_price') is not None:
                detail += t(' · unit price ', ' · precio unitario ') + str(f['unit_price'])
            if f.get('status'):
                detail += ' · ' + order_notices.status_words(f['status'])[i]
            for key,en,es in [('requested_ship_date','Wanted','Fecha solicitada'),('customer_po','PO','OC'),
                              ('notes','Notes','Notas'),('notes_es','Notes','Notas')]:
                if key in (f.get('fields') or []):
                    detail += ' · ' + t(en,es) + ' ' + str(f.get(key) or '')
            reason = correction.get('reason') or f.get('reason')
            if reason:
                detail += ' · ' + _REASONS.get(reason,(str(reason),str(reason)))[i]
            if change.get('route'):
                detail += t(' · previous values unavailable',' · valores anteriores no disponibles')
            parts.append(f'{who} · {at} · {detail}')
        state = order_notices.status_words(order['state'])[i]
        status = order_notices.status_words(data['status'])[i]
        parts.append(t('After recording','Después de registrar') + f' · {state} · {status}')
        for l in lines:
            name = f"#{l['id']} {l['name']}"
            label = order_notices.status_words(l['next_status'],line=True)[i]
            if l['is_service']:
                parts.append(f"{name} · {label}")
                continue
            text = f"{name} · {l['quantity_lb']:f} lb " + t('ordered','pedidas')
            text += f" · {l['quantity_shipped_lb']:f} → {l['next_qty']:f} lb " + t('shipped','enviadas')
            parts.append(text + ' · ' + label)
            if l['over']:
                parts.append(t('Warning — shipped pounds exceed ordered pounds.',
                               'Aviso — las libras enviadas superan las pedidas.'))
        if order.get('requested_ship_date'):
            parts.append(t('Wanted ','Fecha solicitada ')+str(order['requested_ship_date']))
        if order.get('customer_po'):
            parts.append('PO '+order['customer_po'])
        return '\n'.join(parts)
    return dict(code='SHIP_OWNER_CONFIRM',requires_ack=True,message=describe(0),message_es=describe(1))


def others(cur, ctx):
    if not ctx or not ctx['shipment_id']:
        return None
    cur.execute("""SELECT DISTINCT p.name FROM shipment_lines l JOIN products p ON p.id=l.product_id
        JOIN ledger_current_transactions t ON t.id=l.transaction_id
        WHERE l.shipment_id=%s AND l.transaction_id<>%s AND t.effective_status='posted'
        ORDER BY p.name""", (ctx['shipment_id'], ctx['txn']))
    names = ', '.join(r['name'] for r in cur.fetchall())
    if names:
        return dict(code='SHIP_OTHERS_RECORDED', requires_ack=False,
                    message=f"Only {ctx['name']} is affected. Still recorded on this shipment — {names}.",
                    message_es=f"Solo se afecta {ctx['name']}. Sigue registrado en este envío — {names}.")


def services(cur, oid, sid, txn, restore):
    """Charges have no ledger lines. Count each receipt once while any of its stock stands."""
    cur.execute("SELECT to_regclass('ship_order_commit_receipts') AS receipts")
    legacy = cur.fetchone()['receipts']
    join = ' LEFT JOIN ship_order_commit_receipts r ON r.shipment_id=s.id' if legacy else ''
    source = 'coalesce(w.response,r.response_json)' if legacy else 'w.response'
    cur.execute(f"""SELECT DISTINCT ON (s.id) s.id, {source} AS receipt,
        EXISTS (SELECT 1 FROM shipment_lines sl JOIN ledger_current_transactions t ON t.id=sl.transaction_id
                WHERE sl.shipment_id=s.id AND CASE WHEN t.id=%s THEN %s ELSE t.effective_status='posted' END) AS standing
        FROM shipments s LEFT JOIN write_tickets w ON w.id=s.ticket_id {join}
        WHERE s.sales_order_id=%s AND EXISTS (SELECT 1 FROM shipment_lines WHERE shipment_id=s.id)
        ORDER BY s.id""", (txn,restore,oid))
    totals, active, attached = {}, set(), set()
    for r in cur.fetchall():
        for item in (r['receipt'] or {}).get('lines_shipped', []):
            if item.get('is_service'):
                lid = int(item['line_id'])
                if r['id']==sid:
                    attached.add(lid)
                totals.setdefault(lid, Decimal(0))
                if r['standing']:
                    active.add(lid)  # Per-unit charges legitimately have zero pounds.
                    totals[lid] += Decimal(str(item['shipped_lb']))
    return {k:totals[k] for k in attached}, active


def plan(cur, order, ctx, txn=None, restore=False, empty_status='confirmed'):
    """Preview one change or read the actual standing entries after the correction."""
    oid = order['id']
    cur.execute("""SELECT l.id, l.quantity_lb, l.ordered_quantity, l.unit_price, p.name, p.is_service, l.quantity_shipped_lb, l.line_status,
        (SELECT coalesce(sum(abs(tl.quantity_lb)),0)
           FROM (SELECT transaction_id FROM sales_order_shipments WHERE sales_order_line_id=l.id
                 UNION SELECT transaction_id FROM shipment_lines WHERE sales_order_line_id=l.id) x
           JOIN ledger_current_transactions t ON t.id=x.transaction_id AND t.type='ship' AND CASE WHEN t.id=%s THEN %s ELSE t.effective_status='posted' END
           JOIN ledger_current_transaction_lines tl ON tl.transaction_id=t.id AND tl.product_id=l.product_id) AS pounds
        FROM sales_order_lines l JOIN products p ON p.id=l.product_id WHERE l.sales_order_id=%s ORDER BY l.id""", (txn, restore, oid))
    lines = cur.fetchall()
    any_stock = False
    charges, active = services(cur, oid, ctx['shipment_id'], txn, restore) if any(l['is_service'] for l in lines) else ({}, set())
    pending = False
    for line in lines:
        qty = line['pounds']
        status = 'fulfilled' if qty >= line['quantity_lb'] else 'partial' if qty else 'pending'
        if line['is_service']:
            if line['id'] in charges:
                qty = charges[line['id']]
                status = 'fulfilled' if line['id'] in active else 'pending'
            else:
                qty, status = line['quantity_shipped_lb'], line['line_status']
        affected = line['id'] in (charges if line['is_service'] else ctx['targets'])
        if not affected:
            qty, status = line['quantity_shipped_lb'], line['line_status']
        if not line['is_service'] and qty:
            any_stock = True
        if line['line_status']=='cancelled':
            status='cancelled'
        elif line['is_service']:
            pending |= status!='fulfilled' and (line['ordered_quantity'] is not None or qty<line['quantity_lb'])
        else:
            pending |= qty<line['quantity_lb']
        line.update(next_qty=qty,next_status=status,affected=affected,over=affected and not line['is_service'] and qty>line['quantity_lb'])
    status = ('partial_ship' if pending else 'shipped') if any_stock else empty_status
    if order['state']!='open' or order['status'] in ('invoiced','cancelled','new'):
        status = order['status']
    return lines, status


def apply(api, cur, ctx, result, *, empty_status='confirmed'):
    oid = ctx['sales_order_id']
    cur.execute('SELECT * FROM sales_orders WHERE id=%s', (oid,))
    lines, status = plan(cur, cur.fetchone(), ctx, empty_status=empty_status)
    for line in lines:
        if not line['affected']:
            continue
        qty, state = line['next_qty'], line['next_status']
        if (qty,state) != (line['quantity_shipped_lb'], line['line_status']):
            cur.execute('UPDATE sales_order_lines SET quantity_shipped_lb=%s,line_status=%s WHERE id=%s',
                        (qty,state,line['id']))
    cur.execute('UPDATE sales_orders SET status=%s WHERE id=%s AND status<>%s', (status, oid, status))
    if result['event_type'] == 'void':
        remaining = others(cur, ctx)
        if remaining:
            result['shipment_remaining'] = remaining
        number = ctx['order_number']
        differences = ', '.join(f"{l['name']} ({l['quantity_shipped_lb']} lb)" for l in lines
                                if not l['affected'] and not l['is_service'] and l['quantity_shipped_lb']!=l['pounds'])
        note = f" Stock entries differ or are missing. Left unchanged — {differences}." if differences else ''
        note_es = f" Faltan entradas o no coinciden. Sin cambios — {differences}." if differences else ''
        person_notices.notify(api, cur, to=['Luz'], kind='shipment_void', email=True,
            source_key=f"shipment_void:{result['correction_id']}", link=order_notices.order_link(oid),
            subject=f"Shipment entry voided for {number}", subject_es=f"Se anuló una entrada de envío de {number}",
            body=f"{ctx['name']} — entry #{ctx['txn']} voided. Check the remaining quantities. " + (remaining or {}).get('message','') + note,
            body_es=f"{ctx['name']} — entrada #{ctx['txn']} anulada. Revisa las cantidades pendientes. " + (remaining or {}).get('message_es','') + note_es)
