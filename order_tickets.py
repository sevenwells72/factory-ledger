"""A7: order tickets — prepare/commit for every §4.3 order action.

Thin wrappers over the live order cores in main.py. A prepare DRY-RUNS the
same core inside a savepoint (so the draft is exactly what commit will
return), rolls it back and issues the ticket; commit runs the core for real
under the A1 ticket lifecycle in write_tickets (single use, expiry, bound to
user and payload, replay, concurrent double-commit → one result). No name
resolution and no order rules of its own: customer_po duplicate block with
explicit override, the No-PO flag, service lines, external_order_reference,
the state model and the status table all live in main.py and are reused.

Hook points in shared files are marked "A7 hook": write_tickets (registry,
issue_ticket, commit and receipt hooks), permissions ('close_order' row),
main.py (`_insert_order_lines_core`, `_validate_requested_order_status`,
eight `_*_core` extractions — handler bodies moved verbatim).
"""
import json
from datetime import date, datetime
from decimal import Decimal
from typing import List, Literal, Optional

import psycopg2.errors
from fastapi import Depends, HTTPException, Request
from psycopg2.extras import Json
from pydantic import Field, confloat, root_validator, validator

import order_drafts
import order_notices
import order_status
import permissions
import person_notices
import ready_from_pallets
import ship_proof
import ticket_actions
import write_tickets as wt
import expected_receipt_tickets as er_tickets
import sales_document_tickets as so_documents

ACTIONS = wt.ORDER_ACTIONS
PositiveId = wt.PositiveId
fail = wt.fail
DUPLICATE_WINDOW = '24 hours'
SIMILAR_ORDER_DAYS = 3        # B48: "around the same date wanted", either way
REFERENCE_CONSTRAINTS = ('sales_orders_customer_external_reference_uniq', 'sales_order_create_receipts_pkey',
                         'sales_orders_external_reference_uniq', 'sales_order_receipts_reference_uniq',
                         'write_tickets_order_reference_uniq')


# ---------------------------------------------------------------------------
# A6 hook — ship gate. Closing an order as shipped will require a recorded
# shipment (BOL / proof, design §8.2). A6 owns the policy body.
# Both callers (close_order, status=invoiced) treat the result
# as draft blockers at prepare and as a stale-ticket refusal at commit.
# ---------------------------------------------------------------------------
def shipment_gate(api, cur, order, close_reason):
    import ship_tickets
    return ship_tickets.shipment_gate(api, cur, order, close_reason)


# ---------------------------------------------------------------------------
# Request models: ids only. Names, self-reported identities and the legacy
# mode flag are rejected before any database work.
# ---------------------------------------------------------------------------
def _trim(value):
    return (value.strip() or None) if value is not None else None


class OrderRequest(wt.IdInput):
    client_source: wt.ClientSource = 'api'

    @root_validator(pre=True)
    def ids_and_key_identity_only(cls, values):
        if isinstance(values, dict):
            if any(k in values for k in ('customer_name', 'customer_address')):
                fail(422, 'IDS_REQUIRED', "The customer must come from the list. Search for the customer and select the matching record.",
                     message_es="El cliente debe estar en la lista. Busca al cliente y elige el registro correcto.")
            if any(k in values for k in ('by', 'changed_by')):
                fail(422, 'SELF_REPORTED_IDENTITY_REJECTED',
                     "The name comes from your sign-in. Remove the supplied name and check who is signed in.",
                     message_es="Se usa el nombre de tu sesión. Quita el nombre ingresado y comprueba quién inició sesión.")
        return values


class OrderLine(wt.IdInput):
    product_id: PositiveId
    quantity: Optional[confloat(gt=0)] = None
    unit: Optional[Literal['lb', 'cases', 'bags', 'boxes', 'each']] = None
    case_weight_lb: Optional[confloat(gt=0)] = None
    quantity_lb: Optional[confloat(ge=0)] = None
    unit_price: Optional[confloat(ge=0)] = None
    amount: Optional[confloat(ge=0)] = None
    notes: Optional[str] = None
    notes_es: Optional[str] = None

    @root_validator(skip_on_failure=True)
    def quantity_required(cls, values):
        if values.get('quantity') is None and values.get('quantity_lb') is None:
            fail(422, 'QUANTITY_REQUIRED', "A line is missing its quantity or unit. Enter both for each product, or give the weight in pounds.",
                 message_es="Falta la cantidad o la unidad en una línea. Escribe ambas para cada producto o indica el peso en libras.")
        return values


class CreateOrderRequest(OrderRequest):
    saved_draft: Optional[order_drafts.Reference] = None
    customer_id: PositiveId
    customer_po: Optional[str] = None
    external_order_reference: Optional[str] = None
    allow_duplicate_po: bool = False
    requested_ship_date: Optional[date] = None
    order_date: Optional[date] = None
    notes: Optional[str] = None
    notes_es: Optional[str] = None
    lines: List[OrderLine] = Field(min_length=1)

    _text = validator('customer_po', 'external_order_reference', allow_reuse=True)(_trim)


class AddLinesRequest(OrderRequest):
    lines: List[OrderLine] = Field(min_length=1)


class UpdateLineRequest(OrderRequest):
    quantity_lb: Optional[confloat(gt=0)] = None
    unit_price: Optional[confloat(ge=0)] = None
    # Why the rest of the line is dropped (Michael, 2026-12-16): required when quantity_lb is exactly
    # what already shipped (main._update_order_line_core), kept on the receipt and shown on the order.
    reason: Optional[str] = Field(default=None, max_length=500)

    _reason = validator('reason', allow_reuse=True)(_trim)


SHIPPED_REASON_MIN = 5


class CorrectShippedRequest(OrderRequest):
    """The ordered quantity of a line that already shipped (Michael, 2026-12-09): Luz or Michael,
    with a photo of the paperwork and a typed reason; Michael gets an email. `quantity_lb` is the
    new ORDERED pounds. What shipped, the stock and the price never change."""
    quantity_lb: confloat(gt=0, allow_inf_nan=False)
    reason: Optional[str] = Field(default=None, max_length=500)
    attachment_ref: Optional[str] = Field(default=None, max_length=100)     # sent as attachment_id (wt.IdInput)

    _reason = validator('reason', 'attachment_ref', allow_reuse=True)(_trim)

    @root_validator(skip_on_failure=True)
    def reason_and_photo(cls, values):
        if len(' '.join((values.get('reason') or '').split())) < SHIPPED_REASON_MIN:
            fail(422, 'CORRECTION_REASON_REQUIRED',
                 f'Type why the quantity changes (at least {SHIPPED_REASON_MIN} characters). Nothing was recorded.',
                 message_es=f'Escribe por qué cambia la cantidad (al menos {SHIPPED_REASON_MIN} caracteres). No se registró nada.')
        if not values.get('attachment_ref'):
            fail(422, 'CORRECTION_PHOTO_REQUIRED',
                 'Attach a photo of the paperwork that shows the right quantity. Nothing was recorded.',
                 message_es='Adjunta una foto del papel que muestra la cantidad correcta. No se registró nada.')
        return values


class CancelLineRequest(OrderRequest):
    # Why the line is cancelled, in the person's own words (Michael, 2026-12-15). Kept on the
    # cancel ticket's receipt and shown on the order with who cancelled the line and when.
    reason: Optional[str] = Field(default=None, max_length=500)

    _reason = validator('reason', allow_reuse=True)(_trim)

    @root_validator(skip_on_failure=True)
    def reason_required(cls, values):
        if not values.get('reason'):
            fail(422, 'CANCEL_REASON_REQUIRED', 'Type why this line is cancelled.',
                 message_es='Escribe por qué se cancela esta línea.')
        return values


class HeaderRequest(OrderRequest):
    requested_ship_date: Optional[date] = None
    notes: Optional[str] = None
    notes_es: Optional[str] = None
    customer_id: Optional[PositiveId] = None
    customer_po: Optional[str] = None
    allow_duplicate_po: bool = False

    _text = validator('customer_po', allow_reuse=True)(_trim)


class StatusRequest(OrderRequest):
    status: str = Field(min_length=1)


class ReadyRequest(OrderRequest):
    ready: bool = True
    note: Optional[str] = None


class CancelOrderRequest(OrderRequest):
    reason: Literal['customer_cancelled', 'cns_declined', 'duplicate', 'superseded', 'other']
    note: Optional[str] = None
    related_so_id: Optional[PositiveId] = None


class CloseOrderRequest(OrderRequest):
    reason: Literal['shipped_recorded', 'shipped_not_recorded', 'short_closed']
    note: Optional[str] = None
    related_so_id: Optional[PositiveId] = None


class ReopenRequest(OrderRequest):
    note: Optional[str] = None


# ---------------------------------------------------------------------------
# Reads
# ---------------------------------------------------------------------------
def load_order(cur, order_id, *, lock=False):
    cur.execute('''SELECT so.id, so.order_number, so.status, so.state, so.state_reason, so.customer_id,
                          c.name AS customer, so.customer_po, so.requested_ship_date, so.order_date,
                          so.external_order_reference, so.status_before_exit, so.ticket_id, so.created_at,
                          COALESCE(f.ready, false) AS ready
                   FROM sales_orders so JOIN customers c ON c.id=so.customer_id
                   LEFT JOIN sales_order_flags f ON f.so_number=so.order_number
                   WHERE so.id=%s''' + (' FOR NO KEY UPDATE OF so' if lock else ''), (order_id,))
    row = cur.fetchone()
    if not row:
        fail(404, 'ORDER_NOT_FOUND', f"Order #{order_id} was not found. Refresh the list and check the order number.",
             message_es=f"No se encontró el pedido #{order_id}. Actualiza la lista y revisa el número de pedido.")
    return dict(row)


def order_lines(cur, order_id):
    cur.execute('''SELECT id, product_id, quantity_lb, quantity_shipped_lb, line_status, unit_price,
                          ordered_quantity, ordered_unit, amount
                   FROM sales_order_lines WHERE sales_order_id=%s ORDER BY id''', (order_id,))
    return [dict(row) for row in cur.fetchall()]


def customer(cur, customer_id, *, lock=False):
    cur.execute('SELECT id, name, active FROM customers WHERE id=%s' + (' FOR SHARE' if lock else ''),
                (customer_id,))
    row = cur.fetchone()
    if not row:
        fail(422, 'CUSTOMER_NOT_FOUND', "The selected customer was not found. Search again and choose an active customer.",
             message_es="No se encontró el cliente seleccionado. Vuelve a buscar y elige un cliente activo.")
    if row['active'] is False:
        fail(422, 'CUSTOMER_INACTIVE', f"{row['name']} is inactive. Search for the correct active customer before saving.",
             message_es=f"{row['name']} está inactivo. Busca al cliente activo correcto antes de guardar.")
    return dict(row)


def reference_order(cur, reference):
    cur.execute('''SELECT id, order_number FROM sales_orders WHERE external_order_reference=%s
                   UNION ALL
                   SELECT so.id, so.order_number FROM sales_order_create_receipts r
                   JOIN sales_orders so ON so.id=r.order_id
                   WHERE r.external_order_reference=%s
                   LIMIT 1''', (reference, reference))
    row = cur.fetchone()
    return dict(row) if row else None


def create_intent(payload):
    # The original immutable request, independent of entry day and current order/customer fields.
    return wt.canonical_hash({k: v for k, v in payload.items() if k not in ('occurred_at', 'allow_duplicate_po')})


def reference_receipt(cur, reference, payload):
    cur.execute('''SELECT id, payload, response, result_ref FROM write_tickets
                   WHERE action='create_order' AND status='committed' AND receipt_number IS NOT NULL
                     AND COALESCE(payload->>'external_order_reference', receipt_number)=%s''', (reference,))
    original = cur.fetchone()
    if original and create_intent(original['payload']) != create_intent(payload):
        fail(409, 'EXTERNAL_ORDER_REFERENCE_CONFLICT',
             'This reference belongs to a different create request; retry the original request.')
    return dict(original) if original else None


def order_snapshot(order, lines):
    keys = ('id', 'status', 'state', 'state_reason', 'customer_id', 'customer_po', 'requested_ship_date',
            'external_order_reference', 'status_before_exit', 'ready')
    return {'order': {k: order[k] for k in keys},
            'lines': [{k: line[k] for k in ('id', 'product_id', 'quantity_lb', 'quantity_shipped_lb',
                                             'line_status', 'unit_price')} for line in lines]}


def core_lines(payload_lines, products):
    return [{'product_id': line['product_id'], 'product_name': products[line['product_id']]['name'],
             'quantity': line.get('quantity'), 'unit': line.get('unit'),
             'case_weight_lb': line.get('case_weight_lb'), 'quantity_lb': line.get('quantity_lb'),
             'unit_price': line.get('unit_price'), 'amount': line.get('amount'),
             'notes': line.get('notes'), 'notes_es': line.get('notes_es')} for line in payload_lines]


# ---------------------------------------------------------------------------
# Permissions that depend on the payload (the matrix row itself is checked by
# the ticket layer on the stored action, at prepare and again at commit).
# ---------------------------------------------------------------------------
def require_shipped_quantity_editor(cur, actor):
    """Luz or Michael, by name, however they signed in (the matrix row alone would let Miriam in)."""
    permissions.require('correct_shipped_quantity', actor)
    if permissions.name_only(actor) or permissions.role_of(actor) == permissions.OWNER:
        return
    if person_notices.name_of(cur, actor.get('id')) not in permissions.SHIPPED_QUANTITY_EDITORS:
        who = actor.get('name') or 'This person'
        fail(403, 'PERSON_NOT_ALLOWED',
             f'{who} cannot correct an ordered quantity after shipping. Luz or Michael can. Nothing was recorded.',
             message_es=f'{who} no puede corregir la cantidad pedida después del envío. '
                        'Luz o Michael pueden hacerlo. No se registró nada.',
             action='correct_shipped_quantity', actor=actor.get('name'))


def correction_photo(api, cur, payload, actor, *, ticket_id=None):
    """The paperwork photo: this person's own upload, still readable, used for one correction."""
    import attachments
    row = attachments.verified(cur, payload['after_shipping']['attachment_ref'], actor, ticket_id=ticket_id,
                               kinds=('correction_photo',) + ship_proof.PROOF_KINDS, claim=ticket_id is not None)
    if row['shipment_id'] is not None:
        fail(422, 'ATTACHMENT_WRONG_CONTEXT', 'This photo already belongs to a shipment. Upload the paperwork photo again.',
             message_es='Esta foto ya pertenece a un envío. Sube otra vez la foto del papel.')
    if not (row['content_type'] or '').startswith('image/'):
        fail(422, 'CORRECTION_PHOTO_REQUIRED', "A PDF cannot serve as the correction photo. Attach a photo that shows the correct quantity.",
             message_es="Un PDF no sirve como foto de la corrección. Adjunta una foto que muestre la cantidad correcta.")
    attachments.load(api, row)      # the bytes must still be there before it can count as evidence
    return attachments.public(row)


def _pounds(value):
    return f'{float(value or 0):,.2f}'.rstrip('0').rstrip('.')


def notify_shipped_correction(api, cur, ctx, payload, response, actor, ticket_id, receipt):
    """Michael's email. It is a condition of the correction: without it nothing is recorded."""
    order, facts = ctx['order'], ctx['after_shipping']
    who = actor.get('name') or 'Someone'
    old, new, shipped = (_pounds(v) for v in (facts['old_quantity_lb'], payload['quantity_lb'], facts['shipped_lb']))
    number = order['order_number']
    ids = person_notices.notify(
        api, cur, to=['Michael'], kind='order_quantity_corrected', source_key=f'order_quantity_corrected:{ticket_id}',
        subject=f'{who} corrected a quantity after shipping on {number}',
        body=(f"{who} changed the ordered quantity of {facts['product']} on order {number} ({order['customer']}) "
              f"from {old} lb to {new} lb. {shipped} lb shipped; the shipment and the stock did not change. The line amount follows the new quantity at the same price.\n"
              f"Reason: {payload['after_shipping']['reason']}\nThe photo of the paperwork is on receipt {receipt}."),
        subject_es=f'{who} corrigió una cantidad después del envío en {number}',
        body_es=(f"{who} cambió la cantidad pedida de {facts['product']} en el pedido {number} ({order['customer']}) "
                 f"de {old} lb a {new} lb. Se enviaron {shipped} lb; el envío y el inventario no cambiaron. El importe de la línea sigue la nueva cantidad al mismo precio.\n"
                 f"Motivo: {payload['after_shipping']['reason']}\nLa foto del papel está en el recibo {receipt}."),
        link=f'receipt.html?number={receipt}')
    if not ids:
        fail(503, 'NOTICE_NOT_RECORDED', 'FL could not queue the email to Michael, so nothing was recorded. Try again.',
             message_es='FL no pudo preparar el correo para Michael, así que no se registró nada. Inténtalo otra vez.')


def require_reason_permissions(api, cur, action, payload, actor, *, lock=False):
    if payload.get('after_shipping'):
        require_shipped_quantity_editor(cur, actor)
        # Order first, then the photo: the order Ship takes them in, so the two never wait for each other.
        try:
            load_order(cur, payload['order_id'], lock=True)
        except HTTPException as exc:
            if exc.status_code == 404: return  # validate reports the missing order
            raise
        # Checked before the dry run or the post: a missing photo or an email that cannot be
        # queued is a plain refusal, not a draft to review.
        correction_photo(api, cur, payload, actor)
        if not person_notices.active(cur) or not person_notices.emails_to(cur, 'Michael'):
            fail(409, 'NOTICE_UNAVAILABLE', "The required email to the owner is not set up. Nothing was recorded. Ask the owner to check the email settings.",
                 message_es="Falta configurar el correo obligatorio al dueño. No se registró nada. Pide al dueño que revise la configuración del correo.")
    if action == 'close_order' and payload['reason'] == 'shipped_not_recorded':
        permissions.require('close_order_shipped_not_recorded', actor)
        # The close note is optional for every reason (Michael, 2026-11-16).
        try:
            order=load_order(cur,payload['order_id'],lock=lock)
        except HTTPException as exc:
            if exc.status_code==404: return  # validate reports the missing order
            raise
        shipment_gate(api,cur,order,payload['reason'])  # cutoff refusal is a plain 403 at prepare and commit
    if action == 'reopen_order':
        try:
            order = load_order(cur, payload['order_id'], lock=lock)
        except HTTPException as exc:
            if exc.status_code == 404: return  # validate reports the missing order
            raise
        if order['state'] == 'closed' and order['state_reason'] == 'shipped_not_recorded':
            # Plain permission/note/cutoff refusals at prepare and again before
            # commit posting; ordinary shipment blockers stay in the dry run.
            api._require_order_reopen_policy(cur, actor, order, payload.get('note'))
    if action == 'update_order_status':
        if payload['status'] == 'cancelled':
            permissions.require('cancel_order', actor)
        elif payload['status'] == 'invoiced':
            permissions.require('close_order', actor)



# ---------------------------------------------------------------------------
# Validate (ids exist, order state, the A6 gate) and post (the live cores).
# ---------------------------------------------------------------------------
def validate(api, cur, action, payload, *, lock=False):
    """Pre-checks the cores do not make, plus the state snapshot. Returns context."""
    if action in er_tickets.ACTIONS:
        return er_tickets.validate(api, cur, action, payload, lock=lock)
    if action == 'create_order' and 'document_id' in payload:
        return so_documents.validate(api, cur, payload, lock=lock)
    ctx = {'blockers': []}
    if action == 'create_order':
        reference = payload.get('external_order_reference')
        if reference:
            if lock:
                api._lock_order_reference(cur, None, reference)
            original = reference_receipt(cur, reference, payload)
            if original:
                return {'blockers': [], 'replay': original, 'state': {'original_ticket_id': original['id']}}
        cust = customer(cur, payload['customer_id'], lock=lock)
        api.validate_bilingual(payload.get('notes'), payload.get('notes_es'), 'notes')
        products = {}
        for line in payload['lines']:
            api.validate_bilingual(line.get('notes'), line.get('notes_es'), 'notes')
            products[line['product_id']] = ticket_actions.product(api, cur, line['product_id'], lock)
        reference = payload.get('external_order_reference')
        if reference:
            if lock:
                api._lock_order_reference(cur, cust['id'], reference)
            existing = reference_order(cur, reference)
            if existing:
                fail(409, 'EXTERNAL_ORDER_REFERENCE_EXISTS',
                     f"Order {existing['order_number']} already carries reference '{reference}' for "
                     f"{cust['name']}; look it up instead of creating it again.",
                     order_id=existing['id'], order_number=existing['order_number'])
        duplicates = (api._dedupe_existing_sales_orders(cur, cust['id'], payload['customer_po'])
                      if payload.get('customer_po') else [])
        ctx.update(customer=cust, products=products, duplicates=duplicates)
        ctx['state'] = {'customer': cust, 'duplicate_order_ids': [d['order_id'] for d in duplicates],
                        'products': {pid: {'active': p['active'], 'is_service': p.get('is_service'),
                                           'case_size_lb': p.get('case_size_lb')} for pid, p in products.items()}}
        return ctx
    order = load_order(cur, payload['order_id'], lock=lock)
    lines = order_lines(cur, order['id'])
    ctx.update(order=order, lines=lines, state=order_snapshot(order, lines))
    if action == 'add_order_lines':
        api._require_open_state(order['state'], order['order_number'], order['id'], 'adding lines', cur=cur)
        if order['status'] in ('shipped', 'invoiced', 'cancelled'):
            fail(409, 'ORDER_LINES_LOCKED', f"Order {order['order_number']} is {order_notices.status_words(order['status'])[0]} and cannot take more lines. Check the status with the office.",
                 message_es=f"El pedido {order['order_number']} está {order_notices.status_words(order['status'])[1]} y no admite más líneas. Revisa el estado con la oficina.")
        products = {}
        for line in payload['lines']:
            api.validate_bilingual(line.get('notes'), line.get('notes_es'), 'notes')
            products[line['product_id']] = ticket_actions.product(api, cur, line['product_id'], lock)
        ctx['products'] = products
        ctx['state']['products'] = {pid: {'active': p['active'], 'is_service': p.get('is_service'),
                                          'case_size_lb': p.get('case_size_lb')} for pid, p in products.items()}
    elif action in ('update_order_line', 'cancel_order_line'):
        line = next((l for l in lines if l['id'] == payload['line_id']), None)
        if line is None:
            fail(404, 'LINE_NOT_FOUND', f"Line #{payload['line_id']} is missing from order {order['order_number']}. Refresh the order and select the line again.",
                 message_es=f"La línea #{payload['line_id']} no aparece en el pedido {order['order_number']}. Actualiza el pedido y vuelve a elegir la línea.")
        ctx['line'] = line
        if payload.get('after_shipping'):
            shipped = api._shipped_line_correction_guard(cur, order, line)
            if abs(float(line['quantity_lb']) - payload['quantity_lb']) <= api.BALANCE_EPSILON:
                fail(409, 'QUANTITY_UNCHANGED', "The order already shows this quantity. Check the paperwork and enter a different quantity only if needed.",
                     message_es="El pedido ya muestra esta cantidad. Revisa el documento y cambia la cantidad solo si hace falta.")
            cur.execute('SELECT name FROM products WHERE id=%s', (line['product_id'],))
            ctx['after_shipping'] = {'product': cur.fetchone()['name'], 'shipped_lb': float(shipped),
                                     'old_quantity_lb': float(line['quantity_lb'])}
            ctx['state']['shipped_effective_lb'] = float(shipped)
            return ctx
        if line['line_status'] in ('fulfilled', 'cancelled'):
            fail(409, 'LINE_NOT_EDITABLE', f"Line #{line['id']} is already {order_notices.status_words(line['line_status'])[0]}. Refresh the order and select an open line.",
                 message_es=f"La línea #{line['id']} ya está {order_notices.status_words(line['line_status'], line=True)[1]}. Actualiza el pedido y elige una línea abierta.")
        api._order_line_edit_guard(cur, order, line, action, payload.get('unit_price'))
    elif action == 'update_order_header':
        fields = payload['fields']
        # A field left out is left alone; a field sent as null is cleared, except the customer,
        # which every order must keep.
        if 'customer_id' in fields and payload.get('customer_id') is None:
            fail(422, 'CUSTOMER_REQUIRED',
                 'An order must keep its customer, so the customer cannot be cleared. Choose a customer '
                 'or leave the customer field as it is.',
                 message_es='Un pedido debe tener su cliente, así que el cliente no se puede borrar. '
                            'Elige un cliente o deja el campo de cliente como está.')
        cur.execute('SELECT notes, notes_es FROM sales_orders WHERE id=%s', (order['id'],))
        current_notes = cur.fetchone()
        notes = payload.get('notes') if 'notes' in fields else current_notes['notes']
        notes_es = payload.get('notes_es') if 'notes_es' in fields else current_notes['notes_es']
        if (notes_es or '').strip() and not (notes or '').strip():
            fail(422, 'NOTES_ENGLISH_REQUIRED',
                 'The Spanish note needs the English note. Clear both notes, or keep an English note.',
                 message_es='La nota en español necesita la nota en inglés. Borra las dos notas, '
                            'o deja una nota en inglés.')
        customer_id = order['customer_id']
        if 'customer_id' in fields and payload.get('customer_id') is not None:
            customer_id = customer(cur, payload['customer_id'], lock=lock)['id']
        customer_po = payload['customer_po'] if 'customer_po' in fields else order['customer_po']
        duplicates = []
        if customer_po and ('customer_po' in fields or 'customer_id' in fields):
            duplicates = [d for d in api._dedupe_existing_sales_orders(cur, customer_id, customer_po)
                          if d['order_id'] != order['id']]
        ctx.update(duplicates=duplicates, resulting_customer_po=customer_po)
        ctx['state']['duplicate_order_ids'] = [d['order_id'] for d in duplicates]
    elif action == 'update_order_status':
        api._validate_requested_order_status(payload['status'])
        if payload['status'] == 'invoiced':
            state_row = api._load_so_for_state_change(cur, order['id'])
            if state_row['state'] in ('open', 'closed'):
                ctx['blockers'] = shipment_gate(api, cur, order, 'shipped_recorded')
    elif action == 'mark_order_ready':
        if order['state'] != 'open':
            fail(409, 'ORDER_NOT_OPEN', f"Order {order['order_number']} is {order_status.stored_words(cur, order['id'], order['state'])[0]}. Only open orders can be marked ready. Refresh the list and check the order.",
                 message_es=f"El pedido {order['order_number']} está {order_status.stored_words(cur, order['id'], order['state'])[1]}. Solo puedes marcar como listos los pedidos abiertos. Actualiza la lista y revisa el pedido.")
        # Card B11 (migration 130): refused when the draft is prepared, not only when it is recorded.
        ready_from_pallets.hand_tick(cur, order['order_number'], payload['ready'])
    elif action == 'close_order':
        ctx['blockers'] = shipment_gate(api, cur, order, payload['reason'])
    return ctx


def post(api, cur, action, payload, request, ctx, *, ticket_id, receipt, allow_duplicate_po):
    """Run the live core for real. ticket_id/receipt are None on the prepare dry run."""
    if action in er_tickets.ACTIONS:
        return er_tickets.post(api, cur, action, payload, request, ctx, ticket_id=ticket_id,
                               allow_duplicate=allow_duplicate_po)
    if action == 'create_order' and 'document_id' in payload:
        return so_documents.post(api, cur, payload, request, ticket_id, allow_duplicate_po)
    if ctx.get('replay'):
        return {**ctx['replay']['response'], 'replayed': True}
    order_id = payload.get('order_id')
    if action == 'create_order':
        cust = ctx['customer']
        api._check_order_po(cur, cust['id'], payload.get('customer_po'), allow_duplicate_po)
        # The ticket is the external reference for chat-created orders (design §1.3)
        # unless the client brought its own.
        reference = payload.get('external_order_reference') or receipt
        result = api._create_sales_order_core(
            cur, cust['id'], cust['name'], payload.get('requested_ship_date'),
            payload.get('notes'), payload.get('notes_es'), core_lines(payload['lines'], ctx['products']),
            order_date=payload.get('order_date'), customer_po=payload.get('customer_po'),
            external_order_reference=reference, save_contract=True, request=request)
        if ticket_id is not None:
            cur.execute('UPDATE sales_orders SET ticket_id=%s WHERE id=%s', (ticket_id, result['order_id']))
            cur.execute('UPDATE sales_order_lines SET ticket_id=%s WHERE sales_order_id=%s',
                        (ticket_id, result['order_id']))
        amounts = [line['amount'] for line in result['line_results']]
        return {'order_id': result['order_id'], 'order_number': result['order_number'],
                'customer': cust['name'], 'customer_id': cust['id'],
                'requested_ship_date': payload.get('requested_ship_date'), 'status': 'confirmed',
                'total_lb': result['total_lb'], 'lines': result['line_results'],
                'warnings': result['warnings'] or None,
                'customer_po': payload.get('customer_po'),
                'customer_po_status': 'No PO' if payload.get('customer_po') is None else 'PO provided',
                'external_order_reference': reference,
                'total': (float(sum(Decimal(str(a)) for a in amounts))
                          if amounts and all(a is not None for a in amounts) else None),
                'message': f"Order {result['order_number']} created with {len(result['line_results'])} line(s)"}
    order = ctx['order']
    if action == 'add_order_lines':
        api._lock_sales_order(cur, order_id)
        line_results, total_lb, warnings = api._insert_order_lines_core(
            cur, request, order_id, order['customer_id'], order['customer'],
            core_lines(payload['lines'], ctx['products']), save_contract=True)
        if ticket_id is not None:
            cur.execute('UPDATE sales_order_lines SET ticket_id=%s WHERE id=ANY(%s)',
                        (ticket_id, [line['line_id'] for line in line_results]))
        return {'order_id': order_id, 'order_number': order['order_number'], 'lines_added': line_results,
                'total_lb_added': total_lb, 'warnings': warnings or None,
                'message': f"Added {len(line_results)} line(s) to {order['order_number']}"}
    if action == 'update_order_line':
        if payload.get('after_shipping'):
            facts = ctx['after_shipping']
            response = api._update_order_line_core(cur, request, order_id, payload['line_id'],
                                                   payload['quantity_lb'], None, after_shipping=True)
            return {**response, 'after_shipping': {
                **facts, 'new_quantity_lb': payload['quantity_lb'], 'reason': payload['after_shipping']['reason'],
                'previous_order_status': order['status']}}
        return api._update_order_line_core(cur, request, order_id, payload['line_id'],
                                           payload.get('quantity_lb'), payload.get('unit_price'),
                                           reason=payload.get('reason'))
    if action == 'cancel_order_line':
        return api._cancel_order_line_core(cur, request, order_id, payload['line_id'])
    if action == 'update_order_header':
        values = {k: payload[k] for k in payload['fields']}
        # The core ignores None (the direct PATCH route's "not given") and clears on ''. Here a field
        # is sent only when the person changed it, so an explicit null means "clear it".
        for k in ('requested_ship_date', 'notes', 'notes_es'):
            if k in values and values[k] is None:
                values[k] = ''
        req = api.OrderHeaderUpdate(**values)
        req.allow_duplicate_po = allow_duplicate_po
        return api._update_order_header_core(cur, request, order_id, req)
    if action == 'update_order_status':
        return api._update_order_status_core(cur, request, order_id, api.OrderStatusUpdate(status=payload['status']))
    if action == 'mark_order_ready':
        req = api.SalesOrderReadyFlagRequest(ready=payload['ready'], by=None, note=payload.get('note'))
        return ticket_actions.response_dict(
            api._set_sales_order_ready_flag_core(cur, request, order['order_number'], req))
    if action == 'cancel_order':
        req = api.SalesOrderCancelRequest(reason=payload['reason'], note=payload.get('note'),
                                          related_so_id=payload.get('related_so_id'), mode='commit')
        return api._cancel_sales_order_core(cur, request, order_id, req)
    if action == 'close_order':
        req = api.SalesOrderCloseRequest(reason=payload['reason'], note=payload.get('note'),
                                         related_so_id=payload.get('related_so_id'), mode='commit')
        return api._close_sales_order_core(cur, request, order_id, req)
    if action == 'reopen_order':
        req = api.SalesOrderReopenRequest(note=payload.get('note'), mode='commit')
        return api._reopen_sales_order_core(cur, request, order_id, req)
    fail(409, 'TICKET_ACTION_UNAVAILABLE', "This draft uses an unavailable action. Return to the order and prepare a new draft.",
         message_es="La acción de este borrador no está disponible. Vuelve al pedido y prepara otro borrador.")


# ---------------------------------------------------------------------------
# Draft and warnings
# ---------------------------------------------------------------------------
def _lb(value):
    return f'{float(value or 0):,.0f} lb'


def draft_from(action, payload, response, ctx):
    if action in er_tickets.ACTIONS:
        return er_tickets.draft_from(action, response)
    draft = dict(response)
    if ctx.get('replay'):
        draft['summary'] = f"Return original order {response['order_number']} / {response['receipt_number']}"
        draft['summary_es'] = f"Devolver pedido original {response['order_number']} / {response['receipt_number']}"
        return draft
    if action == 'create_order':
        cust = ctx['customer']
        draft.pop('order_id', None)
        provisional = draft.pop('order_number', None)
        if not payload.get('saved_draft'):
            draft['order_number_provisional'] = provisional
        for line in draft.get('lines') or []:
            line.pop('line_id', None)
        po = payload.get('customer_po')
        n = len(payload['lines'])
        draft['summary'] = (f"Create order for {cust['name']}: {n} line(s), {_lb(draft.get('total_lb'))}, "
                            + (f"PO {po}" if po else 'no PO'))
        draft['summary_es'] = (f"Crear pedido para {cust['name']}: {n} línea(s), {_lb(draft.get('total_lb'))}, "
                               + (f"PO {po}" if po else 'sin PO'))
        draft['notes'] = payload.get('notes')
        draft['notes_es'] = payload.get('notes_es')
        draft['note'] = 'order_id, line ids and the order number are assigned at commit.'
        return draft
    order = ctx['order']
    draft['order'] = {k: order[k] for k in ('id', 'order_number', 'status', 'state', 'customer', 'customer_id',
                                             'customer_po', 'requested_ship_date')}
    label = f"{order['order_number']} ({order['customer']})"
    if action == 'add_order_lines':
        for line in draft.get('lines_added') or []:
            line.pop('line_id', None)
        n = len(payload['lines'])
        draft['summary'] = f"Add {n} line(s), {_lb(draft.get('total_lb_added'))}, to order {label}"
        draft['summary_es'] = f"Agregar {n} línea(s), {_lb(draft.get('total_lb_added'))}, al pedido {label}"
        draft['note'] = 'line ids are assigned at commit.'
    elif action == 'update_order_line' and payload.get('after_shipping'):
        facts = ctx['after_shipping']
        old, new, shipped = (_pounds(v) for v in (facts['old_quantity_lb'], payload['quantity_lb'], facts['shipped_lb']))
        draft['summary'] = (f"Correct the ordered quantity of {facts['product']} on {label}: {old} lb → {new} lb. "
                            f"{shipped} lb shipped; the shipment and the stock do not change. The amount follows the new quantity at the same price.")
        draft['summary_es'] = (f"Corregir la cantidad pedida de {facts['product']} en {label}: {old} lb → {new} lb. "
                               f"Se enviaron {shipped} lb; el envío y el inventario no cambian. El importe sigue la nueva cantidad al mismo precio.")
    elif action == 'update_order_line':
        changes = []
        if payload.get('quantity_lb') is not None:
            changes.append(f"quantity {_lb(ctx['line']['quantity_lb'])} → {_lb(payload['quantity_lb'])}")
        if payload.get('unit_price') is not None:
            changes.append(f"unit price → {payload['unit_price']}")
        draft['summary'] = f"Update line #{payload['line_id']} on {label}: " + ', '.join(changes)
        draft['summary_es'] = f"Modificar línea #{payload['line_id']} de {label}: " + ', '.join(changes)
        if draft.get('dropped_rest'):
            left = _pounds(draft['dropped_rest']['dropped_lb'])
            draft['summary'] += f". {left} lb will not ship"
            draft['summary_es'] += f". {left} lb no se enviarán"
    elif action == 'cancel_order_line':
        draft['summary'] = f"Cancel line #{payload['line_id']} on {label}"
        draft['summary_es'] = f"Cancelar línea #{payload['line_id']} de {label}"
    elif action == 'update_order_header':
        fields = ', '.join(payload['fields'])
        draft['summary'] = f"Update {fields} on {label}"
        draft['summary_es'] = f"Modificar {fields} de {label}"
    elif action == 'update_order_status':
        draft['summary'] = f"Order {label}: {order['status']} → {payload['status']}"
        draft['summary_es'] = f"Pedido {label}: {order['status']} → {payload['status']}"
    elif action == 'mark_order_ready':
        draft['summary'] = f"Mark {label} {'ready' if payload['ready'] else 'not ready'} to ship"
        draft['summary_es'] = f"Marcar {label} como {'listo' if payload['ready'] else 'no listo'} para enviar"
    elif action == 'cancel_order':
        draft['summary'] = f"Cancel {label} ({payload['reason']})"
        draft['summary_es'] = f"Cancelar {label} ({payload['reason']})"
    elif action == 'close_order':
        draft['summary'] = f"Close {label} ({payload['reason']})"
        draft['summary_es'] = f"Cerrar {label} ({payload['reason']})"
    elif action == 'reopen_order':
        draft['summary'] = f"Reopen {label} as '{response['status']}'"
        draft['summary_es'] = f"Reabrir {label} como '{response['status']}'"
    return draft


# ---------------------------------------------------------------------------
# Cancel as duplicate: read-only facts and the suggested original. Nothing here
# decides whether a cancel is allowed — the cancel_order ticket does that.
# ---------------------------------------------------------------------------
DUPLICATE_LOOKBACK_DAYS = 7


def duplicate_summary(api, cur, order_id):
    """One order as the duplicate panel shows it, or None when it does not exist."""
    cur.execute('''SELECT so.id, so.order_number, so.customer_id, c.name AS customer, so.customer_po,
                          so.state, so.state_reason, so.status, so.order_date, so.requested_ship_date,
                          so.created_at, COALESCE(sof.ready, false) AS ready,
                          CASE WHEN w.actor_id IS NOT NULL THEN COALESCE(NULLIF(w.operator_id, ''), a.name) END AS created_by
                   FROM sales_orders so JOIN customers c ON c.id=so.customer_id
                   LEFT JOIN sales_order_flags sof ON sof.so_number=so.order_number
                   LEFT JOIN write_tickets w ON w.id=so.ticket_id
                   LEFT JOIN actors a ON a.id=w.actor_id
                   WHERE so.id=%s''', (order_id,))
    row = cur.fetchone()
    if not row:
        return None
    readiness, _ = api._load_sales_order_readiness(cur, [row])
    order_readiness = readiness[row['id']]
    cur.execute('''SELECT sol.product_id, p.name AS product, p.odoo_code AS sku, sol.quantity_lb,
                          sol.ordered_quantity, sol.ordered_unit, sol.line_status
                   FROM sales_order_lines sol JOIN products p ON p.id=sol.product_id
                   WHERE sol.sales_order_id=%s ORDER BY sol.id''', (row['id'],))
    lines = [{'product_id': r['product_id'], 'product': r['product'], 'sku': r['sku'],
              'quantity_lb': float(r['quantity_lb']),
              'quantity': float(r['ordered_quantity']) if r['ordered_quantity'] is not None else None,
              'unit': r['ordered_unit'], 'line_status': r['line_status']} for r in cur.fetchall()]
    created_date, created_time = api.format_timestamp(row['created_at'])
    return {'order_id': row['id'], 'order_number': row['order_number'], 'customer_id': row['customer_id'],
            'customer': row['customer'], 'customer_po': row['customer_po'], 'state': row['state'],
            'state_reason': row['state_reason'], 'status': row['status'],
            'order_date': str(row['order_date']) if row['order_date'] else None,
            'requested_ship_date': str(row['requested_ship_date']) if row['requested_ship_date'] else None,
            'created_at': row['created_at'].isoformat(), 'created_date': created_date,
            'created_time': created_time, 'created_by': row['created_by'],
            'fulfillment': api.derive_fulfillment(order_readiness),
            'order_status': order_status.read(api, cur, row['id']),       # card B27: the one status and its words
            'shipped_lb': float(order_readiness.get('shipped_effective_lb') or 0), 'lines': lines}


def _line_signature(lines):
    return sorted((l['product_id'], round(l['quantity_lb'], 3)) for l in lines if l['line_status'] != 'cancelled')


def _po_key(value):
    return ' '.join(value.split()).upper() if value and value.strip() else None


def duplicate_candidates(api, cur, order):
    """Same-customer, not-cancelled orders created within DUPLICATE_LOOKBACK_DAYS of this
    one that share its customer PO or its exact lines. Best first: PO match, then line
    match, then an order created before this one, then the closest in time."""
    cur.execute('''SELECT so.id FROM sales_orders so
                   WHERE so.customer_id=%s AND so.id<>%s AND so.state<>'cancelled'
                     AND so.created_at BETWEEN %s::timestamptz - make_interval(secs => %s)
                                           AND %s::timestamptz + make_interval(secs => %s)
                   ORDER BY so.created_at, so.id''',
                (order['customer_id'], order['order_id'], order['created_at'], DUPLICATE_LOOKBACK_DAYS * 86400,
                 order['created_at'], DUPLICATE_LOOKBACK_DAYS * 86400))
    ids = [r['id'] for r in cur.fetchall()]
    po, signature = _po_key(order['customer_po']), _line_signature(order['lines'])
    created = datetime.fromisoformat(order['created_at'])
    found = []
    for candidate_id in ids:
        other = duplicate_summary(api, cur, candidate_id)
        matches = []
        if po and _po_key(other['customer_po']) == po:
            matches.append('customer_po')
        if signature and _line_signature(other['lines']) == signature:
            matches.append('lines')
        if not matches:
            continue
        other_created = datetime.fromisoformat(other['created_at'])
        found.append(({**other, 'matches': matches},
                      ('customer_po' not in matches, 'lines' not in matches, other_created > created,
                       abs(other_created - created), other['order_id'])))
    found.sort(key=lambda item: item[1])
    return [item[0] for item in found[:5]]


def no_po_warning():
    return {'code': 'NO_PO', 'requires_ack': False,
            'message': "This order has no customer PO; it will be flagged 'No PO'.",
            'message_es': "Este pedido no tiene PO del cliente; quedará marcado 'No PO'.", 'refs': {}}


def duplicate_po_warning(customer_po, duplicates, allow_duplicate_po):
    numbers = ', '.join(d['order_number'] for d in duplicates)
    return {'code': 'DUPLICATE_CUSTOMER_PO', 'requires_ack': not allow_duplicate_po,
            'message': f"This customer already has order {numbers} with PO '{customer_po}'. "
                       + ('allow_duplicate_po is set; saving anyway.' if allow_duplicate_po else
                          'Acknowledge DUPLICATE_CUSTOMER_PO at commit (or set allow_duplicate_po) to save anyway.'),
            'message_es': f"Este cliente ya tiene el pedido {numbers} con PO '{customer_po}'. "
                          + ('allow_duplicate_po está activo; se guarda igual.' if allow_duplicate_po else
                             'Confirme DUPLICATE_CUSTOMER_PO al registrar (o active allow_duplicate_po) para guardarlo igual.'),
            'refs': {'existing_orders': duplicates}}


def canonical_lines(lines):
    # JSON strings give a total ordering even when the same product mixes
    # quantity/unit and quantity_lb. Preserve duplicate multiplicity and nulls.
    return sorted(json.dumps([l['product_id'], l.get('quantity'), l.get('unit'), l.get('quantity_lb')],
                             separators=(',', ':')) for l in lines)


def possible_duplicate(cur, action, payload, key_field):
    """A committed ticket for the same action, same customer/order and the same
    lines within 24 h, by any actor (design §1.5 — create/add lines only)."""
    cur.execute(f'''SELECT id, receipt_number, operator_id, result_ref,
                           payload->'lines' AS lines,
                           EXTRACT(EPOCH FROM (clock_timestamp()-committed_at))/60 AS minutes_ago
                    FROM write_tickets
                    WHERE action=%s AND status='committed' AND receipt_number IS NOT NULL
                      AND committed_at >= clock_timestamp()-interval '{DUPLICATE_WINDOW}'
                      AND (payload->>%s)::bigint=%s
                    ORDER BY committed_at DESC, id DESC''',
                (action, key_field, payload[key_field]))
    mine = canonical_lines(payload['lines'])
    for row in cur.fetchall():
        if canonical_lines(row['lines'] or []) != mine:
            continue
        minutes = max(0, int(row['minutes_ago']))
        ref = row['result_ref'] or {}
        return [{'code': 'POSSIBLE_DUPLICATE', 'requires_ack': True,
                 'message': f"The same lines were recorded {minutes} minutes ago as {row['receipt_number']} "
                            f"(order {ref.get('order_number')}) by {row['operator_id']}.",
                 'message_es': f"Las mismas líneas se registraron hace {minutes} {'minuto' if minutes == 1 else 'minutos'} como {row['receipt_number']} "
                               f"(pedido {ref.get('order_number')}) por {row['operator_id']}.",
                 'refs': {'receipt_number': row['receipt_number'], 'ticket_id': row['id'],
                          'order_id': ref.get('order_id'), 'order_number': ref.get('order_number'),
                          'operator_id': row['operator_id'], 'minutes_ago': minutes}}]
    return []


def similar_orders(cur, payload, named=()):
    """B48: this customer already has an order with the same products around the same date wanted.

    Same products: every product of one order is on the other, whatever the quantities; services
    (freight, pallets) and cancelled lines do not count. Around: the dates wanted are at most
    SIMILAR_ORDER_DAYS apart; an order without a date wanted has nothing to compare. Cancelled
    orders do not count. `named` holds the orders another warning already shows. A warning only:
    the order can always be saved."""
    wanted = payload.get('requested_ship_date')
    if not wanted:
        return []
    product_ids = sorted({line['product_id'] for line in payload['lines']})
    cur.execute('SELECT id FROM products WHERE id=ANY(%s) AND NOT COALESCE(is_service,false)', (product_ids,))
    mine = {r['id'] for r in cur.fetchall()}
    if not mine:
        return []
    cur.execute('''SELECT so.id, so.order_number, so.requested_ship_date, so.customer_po, so.state,
                          array_agg(DISTINCT sol.product_id) AS product_ids
                   FROM sales_orders so
                   JOIN sales_order_lines sol ON sol.sales_order_id=so.id AND sol.line_status<>'cancelled'
                   JOIN products p ON p.id=sol.product_id AND NOT COALESCE(p.is_service,false)
                   WHERE so.customer_id=%(customer)s AND so.state<>'cancelled' AND so.id<>ALL(%(named)s)
                     AND so.requested_ship_date BETWEEN %(wanted)s::date - %(days)s AND %(wanted)s::date + %(days)s
                   GROUP BY so.id ORDER BY abs(so.requested_ship_date - %(wanted)s::date), so.id''',
                {'customer': payload['customer_id'], 'named': list(named), 'wanted': wanted, 'days': SIMILAR_ORDER_DAYS})
    found = [r for r in cur.fetchall() if mine <= set(r['product_ids']) or set(r['product_ids']) <= mine]
    if not found:
        return []

    def name(row, es):
        day = row['requested_ship_date']
        words = [f'fecha pedida {day}' if es else f'wanted {day}']
        if row['customer_po']:
            words.append(f"PO {row['customer_po']}")
        if row['state'] == 'closed':
            words.append('ya cerrado' if es else 'already closed')
        return f"{row['order_number']} ({', '.join(words)})"
    shown, more = found[:3], len(found) - 3
    en = ', '.join(name(r, False) for r in shown) + (f' and {more} more' if more > 0 else '')
    es = ', '.join(name(r, True) for r in shown) + (f' y {more} más' if more > 0 else '')
    return [{'code': 'SIMILAR_ORDER', 'requires_ack': True,
             'message': f'This customer already has an order with the same products around the same date: {en}. '
                        'Tick to save this one too.',
             'message_es': f'Este cliente ya tiene un pedido con los mismos productos alrededor de la misma fecha: {es}. '
                           'Marca la casilla para guardar este también.',
             'refs': {'existing_orders': [{'order_id': r['id'], 'order_number': r['order_number']} for r in found]}}]


def shipped_correction_warnings(payload, ctx):
    """What the new quantity does to the order, said before recording. Nothing to acknowledge."""
    shipped, new = ctx['after_shipping']['shipped_lb'], payload['quantity_lb']
    refs = {'shipped_lb': shipped, 'new_quantity_lb': new}
    warnings = [{'code': 'MICHAEL_EMAILED', 'requires_ack': False,
                 'message': 'Michael gets an email about this correction.',
                 'message_es': 'Michael recibe un correo sobre esta corrección.', 'refs': {}}]
    if new - shipped > 0.00005:
        left = _pounds(new - shipped)
        is_open = ctx['order']['state'] == 'open'
        warnings.append({'code': 'ORDERED_ABOVE_SHIPPED', 'requires_ack': False, 'refs': refs,
            'message': f'{left} lb more than what shipped. '
                       + ('The order goes back to Partly shipped and FL expects the rest to ship.' if is_open
                          else 'The order stays closed, so FL does not expect the rest to ship.'),
            'message_es': f'{left} lb más de lo que se envió. '
                          + ('El pedido vuelve a Enviado en parte y FL espera que se envíe el resto.' if is_open
                             else 'El pedido sigue cerrado, así que FL no espera que se envíe el resto.')})
    elif shipped - new > 0.00005:
        over = _pounds(shipped - new)
        warnings.append({'code': 'ORDERED_BELOW_SHIPPED', 'requires_ack': False, 'refs': refs,
            'message': f'{over} lb less than what shipped. The shipment does not change: if it is the shipment that is '
                       'wrong, stop here and ask Michael.',
            'message_es': f'{over} lb menos de lo que se envió. El envío no cambia: si lo que está mal es el envío, '
                          'detente y pregúntale a Michael.'})
    return warnings


def warnings_for(cur, action, payload, ctx):
    if action in er_tickets.ACTIONS:
        return er_tickets.warnings_for(cur, action, payload, ctx)
    if ctx.get('replay'):
        return []
    warnings = []
    if action == 'create_order':
        if payload.get('customer_po') is None:
            warnings.append(no_po_warning())
        if ctx['duplicates']:
            warnings.append(duplicate_po_warning(payload['customer_po'], ctx['duplicates'], payload['allow_duplicate_po']))
        warnings += possible_duplicate(cur, action, payload, 'customer_id')
        # One order, one tick: what the warnings above already name is not named again.
        named = [ctx.get('dry_run_order_id')] + [d.get('order_id') for d in ctx['duplicates'] or []] + [
            w['refs']['order_id'] for w in warnings if w['code'] == 'POSSIBLE_DUPLICATE']
        warnings += similar_orders(cur, payload, [n for n in named if n])
    elif action == 'add_order_lines':
        warnings += possible_duplicate(cur, action, payload, 'order_id')
    elif action == 'update_order_line' and payload.get('after_shipping'):
        warnings += shipped_correction_warnings(payload, ctx)
    elif action == 'update_order_header':
        if 'customer_po' in payload['fields'] and payload.get('customer_po') is None:
            warnings.append(no_po_warning())
        if ctx['duplicates']:
            warnings.append(duplicate_po_warning(ctx['resulting_customer_po'], ctx['duplicates'], payload['allow_duplicate_po']))
    return warnings


# ---------------------------------------------------------------------------
# Commit (called from write_tickets.commit_ticket after the shared checks) and
# the receipt read hook.
# ---------------------------------------------------------------------------
def commit(api, cur, row, body, actor, request, entry_timing):
    if body.lot_confirmations:
        fail(422, 'UNUSED_LOT_CONFIRMATION', "An order change does not use ingredient lots. Remove the lot confirmations and prepare the change again.",
             message_es="Un cambio de pedido no usa lotes de ingredientes. Quita las confirmaciones de lotes y vuelve a preparar el cambio.")
    if body.attachment_ref:
        fail(422, 'UNUSED_ATTACHMENT', "This order action does not accept an attached photo. Remove the attachment and prepare the change again.",
             message_es="Esta acción del pedido no admite una foto adjunta. Quita el archivo y vuelve a preparar el cambio.")
    action, payload = row['action'], row['payload']
    acknowledged = set(body.acknowledged_warnings)
    # Reason-dependent roles, re-checked now: a plain 403, the ticket stays prepared.
    require_reason_permissions(api, cur, action, payload, actor, lock=True)
    cur.execute('SAVEPOINT ticket_post')
    try:
        if actor['id'] is not None and not permissions.name_only(actor):
            cur.execute('SELECT active FROM actors WHERE id=%s FOR SHARE', (actor['id'],))
            current = cur.fetchone()
            if not (current and current['active']):
                fail(403, 'ACTOR_INACTIVE', "The account that prepared this draft is inactive. Ask the owner to check access before preparing another draft.",
                     message_es="La cuenta que preparó el borrador está inactiva. Pide al dueño que revise el acceso antes de preparar otro borrador.")
        unresolved = row['draft'].get('blockers', [])
        if unresolved:
            fail(409, 'DRAFT_BLOCKED', "The draft still has unresolved issues. Review the listed problems, correct them and prepare the draft again.",
                 message_es="Quedan problemas en el borrador. Revisa la lista, corrige los problemas y vuelve a preparar el borrador.", blockers=unresolved)
        if action == 'create_order' and payload.get('saved_draft'):
            order_drafts.check_conversion(cur, actor, payload, lock=True)
        ctx = validate(api, cur, action, payload, lock=True)
        if ctx['blockers']:
            fail(409, ctx['blockers'][0]['code'], ctx['blockers'][0]['message'], blockers=ctx['blockers'])
        state_changed = wt.canonical_hash(wt.json_value(api, ctx['state'])) != row['state_hash']
        if state_changed and action in ('update_expected_receipt', 'cancel_expected_receipt'):
            fail(409, 'PURCHASE_CHANGED', 'The purchase order changed. Load it again before continuing.',
                 message_es='Cambió el pedido de compra. Vuelve a cargarlo antes de continuar.')
        if action == 'reopen_order':
            current = api._require_order_reopen_policy(cur, actor, ctx['order'], payload.get('note'))
            if current != row['draft']['status']:
                # The original review cannot authorize a different outcome,
                # including a legacy close changed to a voided recorded close.
                fail(409, 'SHIPMENT_REQUIRED' if current == 'confirmed' else 'ORDER_CHANGED',
                     'Shipment history changed. Review the new reopening status before recording.',
                     message_es='Cambió el historial de envíos. Revisa el nuevo estado antes de reabrir.')
        if payload.get('after_shipping') and state_changed:
            # The person read "from X to Y, Z shipped" on the draft. If any of it moved, they read it again.
            fail(409, 'ORDER_CHANGED', 'The order changed after this draft was prepared. Prepare it again and read it again.',
                 message_es='El pedido cambió después de preparar este borrador. Prepáralo otra vez y vuelve a leerlo.')
        if ctx.get('replay'):
            original = ctx['replay']
            response = {**original['response'], 'replayed': True}
            # Alias ticket: keep the original receipt number uniquely attached
            # to its original ticket, and persist the identical replay result.
            cur.execute('''UPDATE write_tickets SET status='committed',committed_at=clock_timestamp(),
                           result_ref=%s,response=%s,acknowledged=%s WHERE id=%s''',
                        (Json(original['result_ref']), Json(response), Json(sorted(acknowledged)), row['id']))
            cur.execute('RELEASE SAVEPOINT ticket_post')
            return response
        business_date = datetime.fromisoformat(payload['occurred_at']).astimezone(api.PLANT_TIMEZONE).date()
        receipt = wt.allocate_receipt(cur, action, business_date)
        allow_po = (bool(payload.get('allow_duplicate_po') or payload.get('force'))
                    or bool({'DUPLICATE_CUSTOMER_PO', 'DUPLICATE_REFERENCE'} & acknowledged))
        with order_notices.watch(api, cur, request, order_id=payload.get('order_id'), ticket_id=row['id']):
            response = post(api, cur, action, payload, request, ctx, ticket_id=row['id'], receipt=receipt,
                            allow_duplicate_po=allow_po)
        if (action == 'create_expected_receipt' or
                (action == 'update_expected_receipt' and 'oats_kind' in payload['fields'])):
            if er_tickets.reviewed_marks(row['draft']) != er_tickets.reviewed_marks(response):
                fail(409, 'OATS_SEASON_CHANGED', 'The oats mark changed. Review the order again.',
                     message_es='Cambió la marca de avena. Revisa el pedido de nuevo.')
        if payload.get('after_shipping'):
            response['after_shipping']['paperwork_photo'] = correction_photo(api, cur, payload, actor, ticket_id=row['id'])
            notify_shipped_correction(api, cur, ctx, payload, response, actor, row['id'], receipt)
        # The envelope middleware adds success=true on the wire; store it too so
        # the replayed and receipt-page copies equal the first HTTP answer.
        response.update(receipt_number=receipt, ticket_id=row['id'], replayed=False, state_changed=state_changed,
                        success=True)
        cur.execute('SELECT clock_timestamp() AS at')
        entered_at = cur.fetchone()['at']
        response['entry_timing'] = {**permissions.timing(entered_at, entered_at), 'entered_at': entered_at,
                                    'entered_by': actor, 'late_entry_exception_id': None}
        if action == 'create_order':
            if payload.get('saved_draft'):
                order_drafts.finish(cur, actor, payload['saved_draft'], response['order_id'])
            response['notes'] = payload.get('notes')
            response['notes_es'] = payload.get('notes_es')
        if action=='close_order' and payload['reason']=='shipped_not_recorded':
            import ship_tickets
            response['policy_acknowledgements']=[{'code':'SHIPPED_NOT_RECORDED','actor':dict(actor),
                'note':payload.get('note') if (payload.get('note') or '').strip() else None,'acknowledged_at':response['entry_timing']['entered_at'],
                'order_created_on':ctx['order']['created_at'].astimezone(api.PLANT_TIMEZONE).date(),
                'cutoff':ship_tickets.legacy_close_cutoff()}]
        response = wt.json_value(api, response)
    except (HTTPException, psycopg2.errors.UniqueViolation) as exc:
        if isinstance(exc, HTTPException):
            if exc.status_code >= 500:
                raise
            errors = exc.detail.get('blockers') if isinstance(exc.detail, dict) else None
            errors = errors or [wt.blocker(exc)]
        elif exc.diag.constraint_name in REFERENCE_CONSTRAINTS:
            errors = [{'code': 'EXTERNAL_ORDER_REFERENCE_CONFLICT',
                       'message': "An order already uses this reference. Look it up and check the existing order before creating another.",
                       "message_es": "Un pedido ya usa esta referencia. Búscalo y revisa el pedido antes de crear otro."}]
        else:
            raise
        cur.execute('ROLLBACK TO SAVEPOINT ticket_post')
        cur.execute("UPDATE write_tickets SET status='rejected',reject_reason=%s WHERE id=%s",
                    (json.dumps(errors), row['id']))
        return api.JSONResponse(status_code=409, content={'detail': {
            'error_code': 'TICKET_STALE', 'message': "This draft is no longer valid. Refresh the order, review the current details and prepare a new draft.",
            "message_es": "El borrador ya no es válido. Actualiza el pedido, revisa los datos actuales y prepara otro borrador.",
            'blockers': errors}})
    cur.execute('RELEASE SAVEPOINT ticket_post')
    result_ref = {'order_id': response.get('order_id'), 'order_number': response.get('order_number'),
                  'line_ids': result_line_ids(action, payload, response), 'transaction_ids': [], 'lot_ids': []}
    if action in er_tickets.ACTIONS:
        result_ref = {'expected_receipt_ids': er_tickets.result_ids(response), 'transaction_ids': [], 'lot_ids': []}
    cur.execute('''UPDATE write_tickets SET status='committed',committed_at=clock_timestamp(),
        receipt_number=%s,result_ref=%s,response=%s,acknowledged=%s WHERE id=%s''',
        (receipt, Json(result_ref), Json(response), Json(sorted(acknowledged)), row['id']))
    return response


def result_line_ids(action, payload, response):
    if action == 'create_order':
        return [line['line_id'] for line in response.get('lines') or []]
    if action == 'add_order_lines':
        return [line['line_id'] for line in response.get('lines_added') or []]
    if action in ('update_order_line', 'cancel_order_line'):
        return [payload['line_id']]
    return []


def receipt_order(cur, ticket):
    """The order a committed order ticket created or edited, for GET /receipts/*."""
    if ticket['action'] not in ACTIONS:
        return None
    ref = ticket.get('result_ref') or {}
    order_id = ref.get('order_id') or ticket['payload'].get('order_id')
    if not order_id:
        return None
    cur.execute('''SELECT so.id, so.order_number, so.status, so.state, so.state_reason, so.customer_id,
                          c.name AS customer, so.customer_po, so.external_order_reference, so.ticket_id
                   FROM sales_orders so JOIN customers c ON c.id=so.customer_id WHERE so.id=%s''', (order_id,))
    row = cur.fetchone()
    if not row:
        return {'id': order_id, 'line_ids': ref.get('line_ids', [])}
    return dict(row, line_ids=ref.get('line_ids', []))


# ---------------------------------------------------------------------------
# Prepare routes
# ---------------------------------------------------------------------------
def register_routes(app, api):
    def prepare(action, req, request, **ids):
        actor = wt.identity(api, request)
        permissions.require(action, actor)   # matrix row on the ticket action, before any row exists
        payload = json.loads(req.json(exclude={'client_source'}))
        if action in ('update_order_header', 'update_expected_receipt'):
            payload['fields'] = sorted(req.__fields_set__ - {'client_source'})
            if not payload['fields']:
                fail(422, 'NO_FIELDS_TO_UPDATE', "No order details changed. Choose at least one field to update before saving.",
                     message_es="No cambió ningún dato del pedido. Elige al menos un campo para actualizar antes de guardar.")
        if action in wt.EXPECTED_RECEIPT_ACTIONS and 'oats_kind' not in payload.get('fields', ()) \
                and payload.get('oats_kind') is None:
            payload.pop('oats_kind', None)   # 111: unchanged payload/hash for orders without an oats mark
        if isinstance(req, CorrectShippedRequest):
            payload = {'quantity_lb': payload['quantity_lb'],
                       'after_shipping': {'reason': ' '.join(payload['reason'].split()),
                                          'attachment_ref': payload['attachment_ref']}}
        payload.update(ids)
        # Orders carry an order_date, not an event time: happened_at is the plant
        # DAY the entry is made (never back-dated), so two identical prepares on
        # the same day hash alike and the earlier ticket is superseded.
        now = api.get_plant_now()
        payload['occurred_at'] = now.replace(hour=0, minute=0, second=0, microsecond=0).isoformat()
        entry_timing = permissions.timing(now, now)
        with api.get_transaction() as cur:
            require_reason_permissions(api, cur, action, payload, actor)
            if isinstance(req, CreateOrderRequest):
                if req.saved_draft is None:
                    payload.pop('saved_draft', None)  # Preserve old payload hashes.
                else:
                    order_drafts.check_conversion(cur, actor, payload)
            blockers, draft, state, warnings = [], {}, {}, []
            # Dry run: the live core builds the draft, then everything it wrote is undone.
            cur.execute('SAVEPOINT order_draft')
            try:
                ctx = validate(api, cur, action, payload)
                response = post(api, cur, action, payload, request, ctx, ticket_id=None, receipt=None,
                                allow_duplicate_po=True)
                draft = draft_from(action, payload, wt.json_value(api, response), ctx)
                blockers, state = ctx['blockers'], ctx['state']
                ctx['dry_run_order_id'] = response.get('order_id')    # exists until the rollback below
                warnings = warnings_for(cur, action, payload, ctx)
            except HTTPException as exc:
                if exc.status_code >= 500:
                    raise
                # An approved intake document has no reviewable draft. Refuse
                # at prepare while retaining the core's locked status check.
                if (isinstance(exc.detail, dict)
                        and exc.detail.get('error_code') == 'DOCUMENT_ALREADY_APPROVED'):
                    fail(409, 'DOCUMENT_ALREADY_APPROVED',
                         f"Document #{payload['document_id']} was already approved. Check the existing order before creating another.",
                         message_es=f"El documento #{payload['document_id']} ya se aprobó. Revisa el pedido existente antes de crear otro.")
                # Like a line cancel without a reason: a plain refusal, not a draft to review.
                if isinstance(exc.detail, dict) and exc.detail.get('error_code') == 'DROP_REASON_REQUIRED':
                    raise
                blockers = [wt.blocker(exc)]
            finally:
                cur.execute('ROLLBACK TO SAVEPOINT order_draft')
            if action=='create_order' and not blockers:
                warnings+=order_drafts.review_warnings(cur,actor,payload)
            if action == 'update_order_line' and not payload.get('after_shipping') and not draft.get('dropped_rest'):
                payload.pop('reason', None)     # nothing is dropped: an ordinary change keeps no reason
            draft['entry_timing'] = entry_timing
            return wt.issue_ticket(api, cur, actor=actor, action=action, payload=payload, draft=draft,
                                   state=state, warnings=warnings, blockers=blockers,
                                   client_source=req.client_source, event_time=now)

    @app.get('/sales/orders/{order_id}/office-options')
    def office_options(request: Request, _: bool = Depends(api.verify_api_key),
                       order_id: int = Depends(api.resolve_order_id)):
        actor = wt.identity(api, request)
        grants = permissions.permissions_for(actor)
        with api.get_transaction() as cur:
            order = load_order(cur, order_id)
            reasons = []
            if grants.get('close_order') and order['state'] == 'open':
                for reason in ('shipped_recorded', 'shipped_not_recorded', 'short_closed'):
                    try:
                        require_reason_permissions(api, cur, 'close_order',
                            {'order_id': order_id, 'reason': reason, 'note': 'eligibility check'}, actor)
                        if not shipment_gate(api, cur, order, reason):
                            reasons.append(reason)
                    except HTTPException as exc:
                        if exc.status_code >= 500:
                            raise
            reopen_note_required = (order['state'] == 'closed'
                                    and order['state_reason'] == 'shipped_not_recorded')
            if grants.get('reopen_order') and order['state'] in ('closed', 'cancelled'):
                try:
                    api._require_order_reopen_policy(cur, actor, order, 'eligibility check')
                except HTTPException as exc:
                    if exc.status_code >= 500:
                        raise
                    grants['reopen_order'] = False
            else:
                grants['reopen_order'] = False
            # 'cancelled' and 'invoiced' end the order, so they follow those two permissions.
            ends = {'cancelled': 'cancel_order', 'invoiced': 'close_order'}
            return {'permissions': grants, 'close_reasons': reasons,
                    'reopen_note_required': reopen_note_required,
                    'statuses': [s for s in api.MANUAL_TRANSITIONS.get(order['status'], [])
                                 if s not in ends or grants.get(ends[s])]
                                if grants.get('update_order_status') else []}

    @app.get('/sales/orders/{order_id}/duplicate-check')
    def duplicate_check(request: Request, _: bool = Depends(api.verify_api_key),
                        order_id: int = Depends(api.resolve_order_id), original: Optional[str] = None):
        """Read-only facts for the "Cancel as duplicate" panel. Writes nothing and
        decides nothing: the cancel itself is the cancel_order ticket, whose
        prepare and commit apply the live cancel rules."""
        with api.get_transaction() as cur:
            order = duplicate_summary(api, cur, order_id)
            if order is None:
                fail(404, 'ORDER_NOT_FOUND', f"Order #{order_id} was not found. Refresh the list and check the order number.",
                     message_es=f"No se encontró el pedido #{order_id}. Actualiza la lista y revisa el número de pedido.")
            reservations = api._preview_order_reservations(cur, order_id)
            blockers = []
            if order['state'] != 'open':
                blockers.append({'code': 'ORDER_NOT_OPEN', 'message':
                                 f"Order {order['order_number']} is already {order_status.in_sentence(order['state'], order['state_reason'])[0]}. Refresh the list and choose an open order to cancel.",
                                 "message_es": f"El pedido {order['order_number']} ya está {order_status.in_sentence(order['state'], order['state_reason'])[1]}. Actualiza la lista y elige un pedido abierto para cancelar."})
            elif order['fulfillment'] != 'unshipped':
                blockers.append({'code': 'ORDER_ALREADY_SHIPPED', 'message':
                                 f"{order['order_number']} has recorded shipments ({_lb(order['shipped_lb'])}); "
                                 'an order with shipped pounds cannot be cancelled. Close it instead.'})
            candidates = duplicate_candidates(api, cur, order)
            result = {'order': order, 'cancellable': not blockers, 'blockers': blockers,
                      'reservations': {'count': len(reservations),
                                       'quantity_lb': float(sum(r['quantity_lb'] for r in reservations))},
                      'candidates': candidates, 'suggestion': candidates[0] if candidates else None,
                      'window_days': DUPLICATE_LOOKBACK_DAYS}
            if original:
                chosen = None
                cur.execute('SELECT id FROM sales_orders WHERE id::text=%s OR order_number=%s LIMIT 1',
                            (original.strip(), original.strip()))
                found = cur.fetchone()
                if found:
                    chosen = duplicate_summary(api, cur, found['id'])
                if chosen is None:
                    fail(404, 'RELATED_SO_NOT_FOUND', f"Order {original} was not found. Check the number of the order you want to keep.",
                         message_es=f"No se encontró el pedido {original}. Revisa el número del pedido que quieres conservar.")
                problems = []
                if chosen['order_id'] == order['order_id']:
                    problems.append({'code': 'RELATED_SO_INVALID', 'blocks': True,
                                     'message': 'An order cannot be a duplicate of itself. Choose the order that stays.'})
                if chosen['state'] == 'cancelled':
                    problems.append({'code': 'RELATED_SO_CANCELLED', 'blocks': True,
                                     'message': f"{chosen['order_number']} is already cancelled. Choose the order that stays."})
                if chosen['customer_id'] != order['customer_id']:
                    problems.append({'code': 'DIFFERENT_CUSTOMER', 'blocks': False,
                                     'message': f"Order {chosen['order_number']} belongs to {chosen['customer']}. Check that you chose the correct original for {order['customer']}.",
                                     "message_es": f"El pedido {chosen['order_number']} es de {chosen['customer']}. Verifica que elegiste el pedido original correcto para {order['customer']}."})
                result['original'] = {**chosen, 'problems': problems}
            return result

    er_tickets.register_routes(app, api, prepare)
    so_documents.register_routes(app, api, prepare)

    # verify_api_key is listed first so an unknown key is refused before the
    # order id is even resolved.
    @app.post('/sales/orders/prepare')
    def prepare_create_order(req: CreateOrderRequest, request: Request, _: bool = Depends(api.verify_api_key)):
        return prepare('create_order', req, request)

    @app.post('/sales/orders/{order_id}/lines/prepare')
    def prepare_add_order_lines(req: AddLinesRequest, request: Request, _: bool = Depends(api.verify_api_key),
                                order_id: int = Depends(api.resolve_order_id)):
        return prepare('add_order_lines', req, request, order_id=order_id)

    @app.post('/sales/orders/{order_id}/lines/{line_id}/update/prepare')
    def prepare_update_order_line(req: UpdateLineRequest, request: Request, line_id: int,
                                  _: bool = Depends(api.verify_api_key),
                                  order_id: int = Depends(api.resolve_order_id)):
        return prepare('update_order_line', req, request, order_id=order_id, line_id=line_id)

    @app.post('/sales/orders/{order_id}/lines/{line_id}/correct-shipped/prepare')
    def prepare_correct_shipped_quantity(req: CorrectShippedRequest, request: Request, line_id: int,
                                         _: bool = Depends(api.verify_api_key),
                                         order_id: int = Depends(api.resolve_order_id)):
        return prepare('update_order_line', req, request, order_id=order_id, line_id=line_id)

    @app.post('/sales/orders/{order_id}/lines/{line_id}/cancel/prepare')
    def prepare_cancel_order_line(req: CancelLineRequest, request: Request, line_id: int,
                                  _: bool = Depends(api.verify_api_key),
                                  order_id: int = Depends(api.resolve_order_id)):
        return prepare('cancel_order_line', req, request, order_id=order_id, line_id=line_id)

    @app.post('/sales/orders/{order_id}/header/prepare')
    def prepare_update_order_header(req: HeaderRequest, request: Request, _: bool = Depends(api.verify_api_key),
                                    order_id: int = Depends(api.resolve_order_id)):
        return prepare('update_order_header', req, request, order_id=order_id)

    @app.post('/sales/orders/{order_id}/status/prepare')
    def prepare_update_order_status(req: StatusRequest, request: Request, _: bool = Depends(api.verify_api_key),
                                    order_id: int = Depends(api.resolve_order_id)):
        return prepare('update_order_status', req, request, order_id=order_id)

    @app.post('/sales/orders/{order_id}/ready/prepare')
    def prepare_mark_order_ready(req: ReadyRequest, request: Request, _: bool = Depends(api.verify_api_key),
                                 order_id: int = Depends(api.resolve_order_id)):
        return prepare('mark_order_ready', req, request, order_id=order_id)

    @app.post('/sales/orders/{order_id}/cancel/prepare')
    def prepare_cancel_order(req: CancelOrderRequest, request: Request, _: bool = Depends(api.verify_api_key),
                             order_id: int = Depends(api.resolve_order_id)):
        return prepare('cancel_order', req, request, order_id=order_id)

    @app.post('/sales/orders/{order_id}/close/prepare')
    def prepare_close_order(req: CloseOrderRequest, request: Request, _: bool = Depends(api.verify_api_key),
                            order_id: int = Depends(api.resolve_order_id)):
        return prepare('close_order', req, request, order_id=order_id)

    @app.post('/sales/orders/{order_id}/reopen/prepare')
    def prepare_reopen_order(req: ReopenRequest, request: Request, _: bool = Depends(api.verify_api_key),
                             order_id: int = Depends(api.resolve_order_id)):
        return prepare('reopen_order', req, request, order_id=order_id)
