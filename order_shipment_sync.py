"""Reconcile an order inside the same transaction as a ship correction."""
from decimal import Decimal

import exceptions_enforcement as errors
import order_notices
import person_notices


def review():
    errors.fail(409, 'SHIP_ORDER_REVIEW',
                'This order changed after shipping. Nothing changed here. Ask Michael to check the order and shipment before correcting it.',
                message_es='El pedido cambió después del envío. No se cambió nada aquí. Pide a Michael que revise el pedido y el envío antes de corregirlo.')


def context(api, cur, txn, *, lock=False, split=False):
    # Some older shipments have only the line-to-transaction link.
    cur.execute("""SELECT DISTINCT l.sales_order_id, sl.shipment_id, t.created_at, p.name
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
    if not split:
        if (order['state'] != 'open' or order['status'] in ('invoiced', 'cancelled')
                or (order['state_changed_at'] and order['state_changed_at'] > row['created_at'])):
            review()
        cur.execute("""WITH lines AS (SELECT id, created_at FROM sales_order_lines WHERE sales_order_id=%s)
            SELECT 1 FROM lines WHERE created_at>%s UNION ALL
            SELECT 1 FROM actor_write_audit WHERE created_at>%s AND
              ((target_table='sales_orders' AND target_id=%s) OR
               (target_table='sales_order_lines' AND target_id IN (SELECT id FROM lines))) UNION ALL
            SELECT 1 FROM write_tickets WHERE status='committed' AND committed_at>%s
              AND payload->>'order_id'=%s AND action IN ('update_order_line','update_order_header',
              'update_order_status','add_order_lines','cancel_order_line','close_order','cancel_order',
              'reopen_order','mark_order_ready') LIMIT 1""",
                    (oid, row['created_at'], row['created_at'], oid, row['created_at'], str(oid)))
        if cur.fetchone():
            review()
    return {**row, 'order_number': order['order_number'], 'txn': txn}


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


def services(cur, oid):
    """Charges have no ledger lines. Count each receipt once while any of its stock stands."""
    cur.execute("SELECT to_regclass('ship_order_commit_receipts') AS receipts")
    legacy = cur.fetchone()['receipts']
    join = ' LEFT JOIN ship_order_commit_receipts r ON r.shipment_id=s.id' if legacy else ''
    source = 'coalesce(w.response,r.response_json)' if legacy else 'w.response'
    cur.execute(f"""SELECT DISTINCT ON (s.id) {source} AS receipt,
        EXISTS (SELECT 1 FROM shipment_lines sl JOIN ledger_current_transactions t ON t.id=sl.transaction_id
                WHERE sl.shipment_id=s.id AND t.effective_status='posted') AS standing
        FROM shipments s LEFT JOIN write_tickets w ON w.id=s.ticket_id {join}
        WHERE s.sales_order_id=%s AND EXISTS (SELECT 1 FROM shipment_lines WHERE shipment_id=s.id)
        ORDER BY s.id""", (oid,))
    totals, active = {}, set()
    for r in cur.fetchall():
        for item in (r['receipt'] or {}).get('lines_shipped', []):
            if item.get('is_service'):
                lid = int(item['line_id'])
                totals.setdefault(lid, Decimal(0))
                if r['standing']:
                    active.add(lid)  # Per-unit charges legitimately have zero pounds.
                    totals[lid] += Decimal(str(item['shipped_lb']))
    return totals, active


def apply(api, cur, ctx, result, *, empty_status='confirmed'):
    """Caller locked order and lines before stock. Read the effective ledger AFTER the correction."""
    oid = ctx['sales_order_id']
    cur.execute("""SELECT l.id, l.quantity_lb, p.is_service, l.quantity_shipped_lb, l.line_status,
        (SELECT coalesce(sum(abs(tl.quantity_lb)),0)
           FROM (SELECT transaction_id FROM sales_order_shipments WHERE sales_order_line_id=l.id
                 UNION SELECT transaction_id FROM shipment_lines WHERE sales_order_line_id=l.id) x
           JOIN ledger_current_transactions t ON t.id=x.transaction_id AND t.type='ship' AND t.effective_status='posted'
           JOIN ledger_current_transaction_lines tl ON tl.transaction_id=t.id AND tl.product_id=l.product_id) AS pounds
        FROM sales_order_lines l JOIN products p ON p.id=l.product_id WHERE l.sales_order_id=%s""", (oid,))
    lines = cur.fetchall()
    any_stock = any(l['pounds'] for l in lines)
    charges, active = services(cur, oid) if any(l['is_service'] for l in lines) else ({}, set())
    for line in lines:
        qty = line['pounds']
        if line['is_service']:
            if line['id'] not in charges:
                continue  # No evidence that this charge belonged to this shipment.
            qty = charges[line['id']]
        if line['line_status'] == 'cancelled':
            continue
        if qty > line['quantity_lb'] + Decimal('0.0001'):
            review()
        status = 'fulfilled' if qty >= line['quantity_lb'] else 'partial' if qty else 'pending'
        if line['is_service']:
            status = 'fulfilled' if line['id'] in active else 'pending'
        if (qty, status) != (line['quantity_shipped_lb'], line['line_status']):
            cur.execute('UPDATE sales_order_lines SET quantity_shipped_lb=%s,line_status=%s WHERE id=%s',
                        (qty, status, line['id']))
    pending = api._pending_order_ship_counts(cur, oid)['pending_lines']
    status = ('partial_ship' if pending else 'shipped') if any_stock else empty_status
    cur.execute('UPDATE sales_orders SET status=%s WHERE id=%s AND status<>%s', (status, oid, status))
    if result['event_type'] == 'void':
        remaining = others(cur, ctx)
        if remaining:
            result['shipment_remaining'] = remaining
        number = ctx['order_number']
        person_notices.notify(api, cur, to=['Luz'], kind='shipment_void', email=False,
            source_key=f"shipment_void:{result['correction_id']}", link=order_notices.order_link(oid),
            subject=f"Shipment entry voided for {number}", subject_es=f"Se anuló una entrada de envío de {number}",
            body=f"{ctx['name']} — entry #{ctx['txn']} voided. Check the remaining quantities. " + (remaining or {}).get('message',''),
            body_es=f"{ctx['name']} — entrada #{ctx['txn']} anulada. Revisa las cantidades pendientes. " + (remaining or {}).get('message_es',''))
