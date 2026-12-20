"""Manual customer email. Never scheduled, never retry an uncertain provider response.

Two kinds share one switch, one table and one set of rules: the order confirmation and the
"ready for pickup" email. A pickup row carries envelope->>'kind'='pickup'; a row without the
marker is a confirmation. The marker stays in the database and is never sent to the provider.
"""
import hashlib
import json
from decimal import Decimal
import os
import re
from email.utils import parseaddr

import httpx
from fastapi import Depends, Request
from psycopg2.extras import Json
from pydantic import Field, StrictBool

import permissions
import ready_check
import reconciliation
from order_drafts import Strict, authorize, fail


CONFIRMATION, PICKUP = 'confirmation', 'pickup'
# kind -> (route prefix, provider idempotency prefix)
KINDS = {CONFIRMATION: ('/order-confirmations', 'order-confirmation-'),
         PICKUP: ('/order-pickup-emails', 'order-pickup-')}
# Why the pickup email cannot be written yet, in the order the checks run.
PICKUP_BLOCKS = {
    'cancelled': ('This order is cancelled.', 'Este pedido está cancelado.'),
    'closed': ('This order is closed.', 'Este pedido está cerrado.'),
    'no_products': ('This order has no products.', 'Este pedido no tiene productos.'),
    'not_ready': ('This order is not marked Ready to ship yet.',
                  'Este pedido todavía no está marcado como listo para enviar.'),
    'nothing_left': ('Everything on this order has already shipped.', 'Todo este pedido ya se envió.'),
    # "Ready short: waiting for the office" (order_status.py): nothing goes out until the office chooses.
    'short_waiting': ('This order goes out short and the office has not chosen yet. '
                      'The pickup email can be written after that.',
                      'Este pedido sale incompleto y la oficina aún no ha elegido. '
                      'El correo de listo para recoger se puede escribir después de eso.'),
}
# Ready from pallets that hold less than the order (order_status.py): the email lists the pallets.
SHORT_CODES = ('ready_short', 'ready_short_approved')
_API = None  # The main module, kept by register_routes: order_status.read needs it for the pounds shipped.
LEFT_MIN = Decimal('0.0001')  # Same threshold as ready_check.READY_SQL.
KIND_SQL = "coalesce(envelope->>'kind','confirmation')=%s"


class Check(Strict):
    attempt: int = Field(gt=0)
    arrived: StrictBool


class Send(Strict):
    preview: str = Field(min_length=64, max_length=64)
    address: str = Field(max_length=254)
    confirm_resend: StrictBool = False


def address_ok(address):
    if not address or len(address) > 254 or '..' in address:
        return False
    local, _, domain = address.partition('@')
    return (0 < len(local) <= 64 and not local.startswith('.') and not local.endswith('.')
            and bool(re.fullmatch(r"[A-Za-z0-9.!#$%&'*+/=?^_`{|}~-]+", local))
            and '.' in domain and all(re.fullmatch(r'[a-zA-Z0-9](?:[a-zA-Z0-9-]{0,61}[a-zA-Z0-9])?', part)
                                      for part in domain.split('.')))


def configured(reply):
    sender = os.environ.get('RECONCILIATION_EMAIL_FROM', '').strip()
    return bool(os.environ.get('ORDER_CONFIRMATION_EMAIL_ENABLED') == '1'
                and os.environ.get('RESEND_API_KEY', '').strip()
                and address_ok(reply) and address_ok(parseaddr(sender)[1])
                and parseaddr(sender)[1].lower() != reply.lower())


def clean(value):
    return ' '.join(value.split())


def products(lines):
    text = []
    for line in lines:
        unit = line['ordered_unit'] or 'lb'
        amount = line['ordered_quantity']
        if amount is None:
            unit, amount = 'lb', line['quantity_lb']
        quantity = str(amount)
        if '.' in quantity:
            quantity = quantity.rstrip('0').rstrip('.')
        text.append(f"- {clean(line['name'])} — {quantity} {unit}")
    return text


def message(order, lines):
    # Explicit allowlist. Never render a ticket, notes, prices, original documents or availability.
    subject = 'Order confirmation ' + clean(order['order_number'])
    text = ['Thank you for your order.', '', subject, 'Date wanted: ' + str(order['requested_ship_date']), '']
    text.extend(products(lines))
    text.extend(['', 'Please reply if any details need to change.', 'Thank you.'])
    return subject, '\n'.join(text)


def pickup_rest(cur, order_id, lines):
    """What is still to pick up, per product, and whether anything already left.

    Posted shipments only (ready_check.SHIPPED_SQL, the rule the Ready check and the order page
    use), so a voided shipment counts back. A product with nothing left is left out. The rest is
    written in the line's own unit when it is a whole number of them, otherwise in pounds.
    """
    cur.execute(f"""SELECT l.id, {ready_check.SHIPPED_SQL} AS shipped_lb FROM sales_order_lines l
                    WHERE l.sales_order_id=%s""", (order_id,))
    shipped = {row['id']: Decimal(str(row['shipped_lb'] or 0)) for row in cur.fetchall()}
    rest, partly = [], False
    for line in lines:
        total, gone = Decimal(str(line['quantity_lb'] or 0)), shipped.get(line['id'], Decimal(0))
        if gone <= LEFT_MIN:
            rest.append(line)
            continue
        partly = True
        left = total - gone
        if left <= LEFT_MIN:
            continue
        pounds = dict(name=line['name'], ordered_quantity=None, ordered_unit='lb', quantity_lb=left.quantize(Decimal('0.01')))
        amount, unit = line['ordered_quantity'], line['ordered_unit'] or 'lb'
        if amount is None or unit == 'lb' or not amount or not total:
            rest.append(pounds)
            continue
        units = left * Decimal(str(amount)) / total
        whole = units.quantize(Decimal(1))
        rest.append(dict(line, ordered_quantity=int(whole)) if whole > 0 and abs(units - whole) <= LEFT_MIN else pounds)
    return rest, partly


def pallet_status(cur, order_id):
    """The order's one status (order_status.py) when the Pallets changes are in the database, else None.
    Read-only. Without marker 125 nothing here is asked and the email behaves as before."""
    import order_status
    import pallet_entry
    if _API is None or not pallet_entry.active(cur):
        return None
    return (order_status.read(_API, cur, order_id) or {}).get('code')


def pickup_pallets(cur, order_id):
    """For an order that goes out short: what is on its pallets now, per product (pallet_entry.compare,
    after posted shipments), counted as the bill of lading and the packing slip count it
    (bill_of_lading.load): from the case weight saved with each pallet entry, never the catalog's case
    weight of today. Cases when every line of the product holds whole cases of one saved weight;
    otherwise pounds (part cases, pounds entered, or saved weights that differ). A product with nothing
    on a pallet is left out, so the email never promises more than is going out."""
    import bill_of_lading
    import pallet_entry
    rows, current = pallet_entry.compare(cur, order_id)[:2]
    counted = bill_of_lading.load(current)[1]
    lines = []
    for p in rows:                                             # the order of the comparison, as before
        load = counted.get(p['product_id'])
        if not load or load['lb'] <= LEFT_MIN:
            continue
        if load['cases'] > 0 and not load['loose_lb'] and len(load['case_weights']) == 1:
            lines.append(dict(name=p['name'], ordered_quantity=int(load['cases']), ordered_unit='cases', quantity_lb=load['lb']))
        else:
            lines.append(dict(name=p['name'], ordered_quantity=None, ordered_unit='lb',
                              quantity_lb=load['lb'].quantize(Decimal('0.01'))))
    return lines


def pickup_message(order, lines, partly=False):
    # Explicit allowlist, as above. No pickup hours or address: the customer replies to arrange it.
    number = clean(order['order_number'])
    subject = 'Your order ' + number + ' is ready for pickup'
    text = ['Thank you for your order.', '', 'Order ' + number + ' is ready for pickup.']
    po = clean(order['customer_po'] or '')
    if po:
        text.append('Your PO: ' + po)
    text.append('')
    if partly:
        text.append('Part of this order was already picked up. Still to pick up:')
    text.extend(products(lines))
    text.extend(['', 'Please reply to this email to arrange the pickup.', 'Thank you.'])
    return subject, '\n'.join(text)


def pickup_block(cur, order_id, order, lines, lock):
    """The first reason the pickup email may not be sent, or None."""
    if order['state'] != 'open':
        return 'cancelled' if order['state'] == 'cancelled' else 'closed'
    if not lines:
        return 'no_products'
    cur.execute('SELECT ready FROM sales_order_flags WHERE so_number=%s' + (' FOR SHARE' if lock else ''),
                (order['order_number'],))
    if not (cur.fetchone() or {}).get('ready'):
        return 'not_ready'
    import ready_from_pallets
    if ready_from_pallets.unconfirmed_short(cur, order_id):
        return 'not_ready'                    # issue 490: "Ready, short" on a confirmation that no longer stands
    cur.execute(ready_check.READY_SQL + ' AND so.id=%s', (order_id,))
    return None if cur.fetchone() else 'nothing_left'


def review(cur, order_id, actor, *, kind=CONFIRMATION, lock=False):
    name = authorize(cur, actor)
    cur.execute("""SELECT so.order_number,so.customer_id,so.requested_ship_date,so.state,so.customer_po,c.email
                   FROM sales_orders so JOIN customers c ON c.id=so.customer_id WHERE so.id=%s"""
                + (' FOR UPDATE OF so FOR SHARE OF c' if lock else ''), (order_id,))
    order = cur.fetchone()
    if not order:
        fail(404, 'ORDER_MISSING', 'Refresh the orders list.', 'Actualiza la lista de pedidos.')
    cur.execute("""SELECT l.ordered_quantity,l.ordered_unit,l.quantity_lb,p.name,l.id
                   FROM sales_order_lines l JOIN products p ON p.id=l.product_id
                   WHERE l.sales_order_id=%s AND l.line_status<>'cancelled' AND NOT coalesce(p.is_service,false)
                   AND l.ordered_unit IS DISTINCT FROM 'each' ORDER BY l.id""" + (' FOR SHARE OF l,p' if lock else ''),
                (order_id,))
    lines = cur.fetchall()
    cur.execute("SELECT email FROM notice_people WHERE display_name='Luz'")
    reply = ((cur.fetchone() or {}).get('email') or '').strip()
    cur.execute("""SELECT id,actor_name,requested_at,sent_at,status,envelope->>'to' AS address,
                          envelope->'delivery_check' AS delivery_check
                   FROM order_confirmation_mail WHERE sales_order_id=%s AND """ + KIND_SQL + """
                   ORDER BY id DESC""", (order_id, kind))
    history = [dict(row) for row in cur.fetchall()]
    cur.execute("""SELECT id::text AS id,original_type,original_name,form->>'source_note' AS source_note
                   FROM customer_order_drafts WHERE sales_order_id=%s""", (order_id,))
    source = cur.fetchone()
    address = (order['email'] or '').strip()
    blocked = None
    if kind == PICKUP:
        blocked = pickup_block(cur, order_id, order, lines, lock)
        status = None if blocked else pallet_status(cur, order_id)
        if status == 'ready_short_waiting':
            blocked = 'short_waiting'
        rest, partly = ([], False) if blocked else pickup_rest(cur, order_id, lines)
        if not blocked and status in SHORT_CODES:
            rest = pickup_pallets(cur, order_id)
        if not blocked and not rest:
            blocked = 'nothing_left'
        ready = blocked is None
        # The text is part of the preview, so a shipment recorded after the review changes it.
        subject, text = pickup_message(order, rest, partly) if ready else ('', '')
    else:
        ready = bool(order['state'] != 'cancelled' and lines and order['requested_ship_date'])
        subject, text = message(order, lines) if ready else ('', '')
    sender = os.environ.get('RECONCILIATION_EMAIL_FROM', '').strip()
    # Changing the order, recorded address, sender, viewer or attempt invalidates the old screen.
    snapshot = [order_id, order['customer_id'], order['state'], actor['id'], subject, text, sender,
                reply, address, [(h['id'],h['status'],h['delivery_check']) for h in history]]
    if kind != CONFIRMATION:
        snapshot.append(kind)  # The same order never shares a preview between the two kinds.
    why = PICKUP_BLOCKS.get(blocked)
    return dict(kind=kind, blocked=blocked, blocked_message=why and why[0], blocked_message_es=why and why[1],
                order=order['order_number'], preview=hashlib.sha256(json.dumps(snapshot).encode()).hexdigest(),
                address=address, sender=sender, reply_to=reply, subject=subject, text=text,
                enabled=configured(reply), ready=ready, source=source, history=history, viewer=name,
                can_check=name=='Michael' and permissions.role_of(actor)==permissions.OWNER,
                uncertain=any(h['status'] in ('sending', 'unknown') and not h['delivery_check'] for h in history),
                already_sent=any(h['status']=='sent' or (h['delivery_check'] or {}).get('arrived') for h in history))


def deliver(envelope, key):
    """Use the same mail service as notices, with a single recipient and a separate Reply-To."""
    envelope = {k: v for k, v in envelope.items() if k != 'kind'}
    response = httpx.post(reconciliation.RESEND_URL, timeout=12,
                          headers={'Authorization': 'Bearer ' + os.environ['RESEND_API_KEY'].strip(),
                                   'Idempotency-Key': key},
                          json={**envelope, 'to': [envelope['to']]})
    if response.is_success:
        return 'sent', response.json().get('id')
    if 400 <= response.status_code < 500 and response.status_code not in (408, 409):
        return 'failed', None
    return 'unknown', None


def send(api, actor, order_id, req, kind=CONFIRMATION):
    with api.get_transaction() as cur:
        view = review(cur, order_id, actor, kind=kind, lock=True)
        if not view['enabled']:
            fail(403, 'MAIL_OFF', 'Email is off or incomplete. Ask the owner to check settings.',
                 'El correo está apagado o incompleto. Pide al dueño que revise la configuración.')
        if kind == PICKUP and view['blocked']:
            fail(409, 'MAIL_NOT_READY', view['blocked_message'], view['blocked_message_es'])
        if not view['ready'] or view['preview'] != req.preview:
            fail(409, 'MAIL_CHANGED', 'Check the order and open the email again.',
                 'Verifica el pedido y vuelve a abrir el correo.')
        if view['uncertain']:
            fail(409, 'MAIL_UNKNOWN', 'A send is pending or uncertain. Check delivery before sending again.',
                 'Hay un envío pendiente o incierto. Verifica la entrega antes de enviar de nuevo.')
        if view['already_sent'] and not req.confirm_resend:
            fail(409, 'MAIL_SENT', 'Already sent. Confirm a second copy first.',
                 'Ya se envió. Confirma primero si quieres otra copia.')
        address = req.address.strip()
        if not address_ok(address) or (view['address'] and view['address'] != address):
            fail(422, 'MAIL_ADDRESS', 'Check the customer email. Use one valid address.',
                 'Revisa el correo del cliente. Usa una sola dirección válida.')
        envelope = {'from': view['sender'], 'to': address, 'reply_to': view['reply_to'],
                    'subject': view['subject'], 'text': view['text']}
        cur.execute("""INSERT INTO order_confirmation_mail(sales_order_id,actor_id,actor_name,preview_hash,envelope)
                       VALUES (%s,%s,%s,%s,%s) RETURNING id""",
                    (order_id, actor['id'], view['viewer'], req.preview,
                     Json(envelope if kind == CONFIRMATION else {**envelope, 'kind': kind})))
        attempt = cur.fetchone()['id']
    # The durable reservation is visible first. A lost response must not trigger a second delivery.
    try:
        state, provider_id = deliver(envelope, KINDS[kind][1] + req.preview)
    except Exception:
        state, provider_id = 'unknown', None
    with api.get_transaction() as cur:
        cur.execute("""UPDATE order_confirmation_mail SET status=%s,provider_id=%s,
                       sent_at=CASE WHEN %s='sent' THEN clock_timestamp() END
                       WHERE id=%s AND status='sending' AND NOT (envelope ? 'delivery_check')""", (state, provider_id, state, attempt))
    return {'delivery': state}


def check(api, actor, order_id, req, kind=CONFIRMATION):
    with api.get_transaction() as cur:
        name = authorize(cur, actor)
        if name != 'Michael' or permissions.role_of(actor) != permissions.OWNER:
            fail(403, 'MAIL_OWNER', 'Ask Michael to check delivery.', 'Pide a Michael que verifique la entrega.')
        # Preserve the original envelope and provider outcome. A decision
        # belongs to one attempt and can never initiate another send.
        cur.execute("SELECT id FROM sales_orders WHERE id=%s FOR UPDATE", (order_id,))
        cur.execute("""UPDATE order_confirmation_mail SET envelope=envelope || jsonb_build_object(
                     'delivery_check',jsonb_build_object('actor_id',%s::int,'name',%s::text,
                         'at',clock_timestamp(),'arrived',%s::boolean))
                     WHERE sales_order_id=%s AND id=%s AND status IN ('sending','unknown')
                     AND NOT (envelope ? 'delivery_check') AND """ + KIND_SQL,
                    (actor['id'], name, req.arrived, order_id, req.attempt, kind))
        if cur.rowcount != 1:
            fail(409, 'MAIL_RECHECK', 'Refresh send history before checking this attempt.',
                 'Actualiza el historial antes de verificar este intento.')
        return {'checked': True}


def register_kind(app, api, kind):
    prefix = KINDS[kind][0]

    @app.get(prefix + '/{order_id}')
    def preview(order_id: int, request: Request, _: bool = Depends(api.verify_api_key)):
        with api.get_transaction() as cur:
            return review(cur, order_id, api._actor_identity(request), kind=kind)

    @app.post(prefix + '/{order_id}/check')
    def check_delivery(order_id: int, req: Check, request: Request, _: bool = Depends(api.verify_api_key)):
        return check(api, api._actor_identity(request), order_id, req, kind)

    @app.post(prefix + '/{order_id}/send')
    def confirm_mail(order_id: int, req: Send, request: Request, _: bool = Depends(api.verify_api_key)):
        return send(api, api._actor_identity(request), order_id, req, kind)


def register_routes(app, api):
    global _API
    _API = api
    for kind in KINDS:
        register_kind(app, api, kind)
