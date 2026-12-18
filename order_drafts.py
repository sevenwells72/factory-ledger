"""Durable office notes, never sales orders. Only a reviewed create_order ticket can finish one."""
import base64
import binascii
import json
import math
from datetime import date
from decimal import Decimal, InvalidOperation
from typing import Literal
from uuid import UUID

from fastapi import Depends, HTTPException, Request, Response
from psycopg2.extras import Json
from pydantic import BaseModel, ConfigDict, Field

import attachments
import permissions
import resolution

ROUTES = frozenset({
    ('GET', '/order-drafts'), ('POST', '/order-drafts'),
    ('GET', '/order-drafts/{draft_id}'), ('GET', '/order-drafts/{draft_id}/original'),
    ('POST', '/order-drafts/{draft_id}/discard'),
    ('GET', '/order-confirmations/{order_id}'), ('POST', '/order-confirmations/{order_id}/send'),
    ('POST', '/order-confirmations/{order_id}/check'),
    # The "ready for pickup" email: same rules, same switch (order_confirmation.py).
    ('GET', '/order-pickup-emails/{order_id}'), ('POST', '/order-pickup-emails/{order_id}/send'),
    ('POST', '/order-pickup-emails/{order_id}/check')
})


def fail(status, code, en, es):
    raise HTTPException(status, dict(error_code=code, message=en, message_es=es))


def enabled(cur):
    cur.execute("SELECT 1 FROM migration_markers WHERE name='121_order_drafts'")
    return bool(cur.fetchone())


def authorize(cur, actor):
    if actor.get('id') and actor.get('key_kind') == 'actor':
        cur.execute("SELECT display_name FROM person_choices WHERE actor_id=%s", (actor['id'],))
        rows = cur.fetchall()
        if (len(rows) == 1 and rows[0]['display_name'] in permissions.ORDER_EDITORS
                and (not permissions.name_only(actor) or actor['name'] == rows[0]['display_name'])):
            permissions.require('create_order', actor)
            if not enabled(cur):
                fail(409, 'DRAFTS_OFF', 'Order drafts and email are unavailable.', 'Los borradores y correos no están disponibles.')
            return rows[0]['display_name']
    fail(403, 'OFFICE_ONLY', 'Only the office or owner can do this. Check who is signed in.',
         'Solo la oficina o el dueño pueden hacerlo. Verifica quién inició sesión.')


class Strict(BaseModel):
    model_config = ConfigDict(extra='forbid')


class Choice(Strict):
    id: int | None = Field(None, gt=0)
    label: str = ''


class Line(Strict):
    product: Choice = Field(default_factory=Choice)
    quantity: str = ''
    unit: Literal['lb', 'cases', 'bags', 'boxes', 'pouches', 'each', ''] = ''
    unit_price: str = ''


class DraftForm(Strict):
    customer: Choice = Field(default_factory=Choice)
    customer_po: str = ''
    no_po: bool = False
    requested_ship_date: str = ''
    order_date: str = ''
    notes: str = ''
    notes_es: str = ''
    source_note: str = Field('', max_length=500)
    lines: list[Line] = Field(default_factory=list)


class Original(Strict):
    name: str = Field(min_length=1, max_length=255)
    mime: str
    data: str = Field(max_length=4 * (attachments.MAX_BYTES // 3 + 1))


class Save(Strict):
    id: UUID
    version: int = Field(ge=0)
    form: DraftForm
    original: Original | None = None


class Reference(Strict):
    id: UUID
    version: int = Field(gt=0)


class Discard(Strict):
    version: int = Field(gt=0)
    reason: str = Field(max_length=1000)


def positive(text):
    try:
        amount = float(text)
        return math.isfinite(amount) and amount > 0
    except (ValueError, TypeError, OverflowError):
        return False


def missing(form):
    problems = []
    if not form['customer']['id']:
        problems.append('customer')
    try:
        date.fromisoformat(form['requested_ship_date'])
    except ValueError:
        problems.append('date')
    if not form['lines'] or any(not line['product']['id'] for line in form['lines']):
        problems.append('products')
    if not form['lines'] or any(not line['unit'] or not positive(line['quantity']) for line in form['lines']):
        problems.append('quantities')
    return problems


def stale():
    fail(409, 'DRAFT_CHANGED', 'This draft changed or is finished. Open Needs details again.',
         'Este borrador cambió o ya se terminó. Abre de nuevo Faltan datos.')


SUMMARY = 'id::text AS id, version, saved_at, saved_name, form, original_name, original_type, finished_at, sales_order_id'


def read(cur, draft_id, *, lock=False):
    cur.execute(f"SELECT {SUMMARY} FROM customer_order_drafts WHERE id=%s" + (' FOR UPDATE' if lock else ''),
                (str(draft_id),))
    row = cur.fetchone()
    if not row or row['finished_at']:
        stale()
    return dict(row, missing=missing(row['form']))


def save(cur, actor, req):
    name = authorize(cur, actor)
    data = req.form.model_dump()
    if len(json.dumps(data)) > 500_000:
        fail(413, 'FORM_SIZE', 'Shorten the text or attach a file.', 'Acorta el texto o adjunta un archivo.')
    file = req.original
    content = None
    if file:
        try:
            content = base64.b64decode(file.data, validate=True)
            attachments.validate_file(content, file.mime, 'other')
        except (ValueError, binascii.Error, HTTPException):
            fail(422, 'ORIGINAL_INVALID', 'Choose a PDF or JPEG, PNG or WebP photo up to 15 MB.',
                 'Elige un PDF o una foto JPEG, PNG o WebP de hasta 15 MB.')
    params = (Json(data), actor['id'], name, content, file and file.mime, file and file.name, str(req.id))
    if req.version == 0:
        cur.execute("""INSERT INTO customer_order_drafts
            (form,saved_by,saved_name,original,original_type,original_name,id,version)
            VALUES (%s,%s,%s,%s,%s,%s,%s,1) ON CONFLICT (id) DO NOTHING""", params)
    else:
        cur.execute("""UPDATE customer_order_drafts SET form=%s,saved_by=%s,saved_name=%s,
            original=coalesce(%s,original),original_type=coalesce(%s,original_type),
            original_name=coalesce(%s,original_name),version=version+1,saved_at=clock_timestamp()
            WHERE id=%s AND version=%s AND finished_at IS NULL""", (*params, req.version))
    if cur.rowcount != 1:
        # A lost response may replay only the exact preceding write by its author.
        cur.execute("""SELECT 1 FROM customer_order_drafts WHERE id=%s AND version=%s
                       AND finished_at IS NULL AND saved_by=%s AND form=%s::jsonb
                       AND (%s::bytea IS NULL OR (original=%s AND original_type=%s AND original_name=%s))
                       FOR SHARE""",(str(req.id),req.version+1,actor['id'],Json(data),content,content,
                                     file and file.mime,file and file.name))
        if not cur.fetchone():
            stale()
    return read(cur, req.id)


def check_conversion(cur, actor, payload, *, lock=False):
    """Check again under the same transaction and lock that will create the order."""
    authorize(cur, actor)
    ref = payload['saved_draft']
    row = read(cur, ref['id'], lock=lock)
    if row['version'] != ref['version']:
        stale()
    form = row['form']
    lines = payload['lines']
    if (row['missing'] or not payload.get('requested_ship_date') or payload.get('external_order_reference')
            or payload.get('allow_duplicate_po') or form['customer']['id'] != payload['customer_id']
            or form['requested_ship_date'] != payload['requested_ship_date']
            or (None if form['no_po'] else form['customer_po'].strip() or None) != payload.get('customer_po')
            or [item['product']['id'] for item in form['lines']] != [item['product_id'] for item in lines]
            or any(not positive(item.get('quantity')) or not item.get('unit') for item in lines)):
        fail(422, 'DRAFT_INCOMPLETE', 'Check customer, products, quantities, PO and date wanted. Save and review again.',
             'Verifica cliente, productos, cantidades, PO y fecha deseada. Guarda y revisa otra vez.')
    for line, saved in zip(lines, form['lines']):
        if line.get('quantity_lb') is not None or line.get('case_weight_lb') is not None:
            stale()
        # Re-resolve the catalog conversion on the server. A changed pack size needs fresh review.
        quantity, unit = float(saved['quantity']), saved['unit']
        if unit == 'pouches':
            if quantity > 1e12:
                stale()
            result = resolution.resolve(cur, resolution.ResolveRequest(
                kind='unit', query=unit, quantity=quantity,
                context=dict(product_id=line['product_id'], action='order', group='office')))
            if not result.get('draft'):
                stale()
            unit, quantity = 'cases', float(result['draft']['quantity'])
        if line['unit'] != unit or line['quantity'] != quantity:
            stale()


def review_warnings(cur,actor,payload):
    if not enabled(cur):
        return []
    try:
        authorize(cur,actor)
    except HTTPException as exc:
        if exc.status_code==403:
            return []
        raise
    ref=payload.get('saved_draft')
    cid=payload['customer_id']
    cur.execute("""SELECT left(id::text,8) AS ref,saved_name,saved_at FROM customer_order_drafts
                   WHERE finished_at IS NULL AND form->'customer'->>'id'=%s AND id IS DISTINCT FROM %s::uuid
                   ORDER BY saved_at DESC""",(str(cid),ref['id'] if ref else None))
    open_rows=', '.join(f"#{r['ref']} · {r['saved_name']} · {r['saved_at']:%Y-%m-%d}" for r in cur.fetchall())
    warnings=[]
    if open_rows:
        warnings.append(dict(code='OPEN_CUSTOMER_DRAFTS',requires_ack=False,
            message='Check Needs details for this customer before creating another order — '+open_rows,
            message_es='Revisa Faltan datos para este cliente antes de crear otro pedido — '+open_rows))
    if not ref:
        return warnings
    # The form saves again just before review. Use the first save so this
    # refresh cannot hide orders placed while the draft was unfinished.
    cur.execute("""SELECT order_number FROM sales_orders WHERE customer_id=%s AND created_at>=
                   (SELECT created_at FROM customer_order_drafts WHERE id=%s) ORDER BY created_at DESC""",
                (cid,ref['id']))
    newer=', '.join(r['order_number'] for r in cur.fetchall())
    if newer:
        warnings.append(dict(code='ORDERS_SINCE_DRAFT',requires_ack=False,
            message='Check orders created since this draft was started — '+newer,
            message_es='Revisa los pedidos creados desde que se inició este borrador — '+newer))
    saved=read(cur,ref['id'])
    differences=[]
    for pos,(old,new) in enumerate(zip(saved['form']['lines'],payload['lines']),1):
        before=old['unit_price'].strip()
        after=new.get('unit_price')
        try:
            if (Decimal(before) if before else None)==(Decimal(str(after)) if after is not None else None):
                continue
        except InvalidOperation:
            pass
        differences.append(f"#{pos} · {before or '—'} → {after if after is not None else '—'}")
    if differences:
        detail=', '.join(differences)
        warnings.append(dict(code='DRAFT_PRICE_CHANGED',requires_ack=True,
            message='Review the unit price change from draft to order — '+detail,
            message_es='Revisa el cambio de precio unitario del borrador al pedido — '+detail))
    return warnings


def finish(cur, actor, ref, order_id):
    cur.execute("""UPDATE customer_order_drafts SET sales_order_id=%s,finished_by=%s,finished_at=clock_timestamp()
                   WHERE id=%s AND version=%s AND finished_at IS NULL""",
                (order_id, actor['id'], ref['id'], ref['version']))
    if cur.rowcount != 1:
        stale()


def reminders(cur, today):
    from exceptions_enforcement import business_deadline
    if not enabled(cur):
        return []
    cur.execute("SELECT id,created_at FROM customer_order_drafts WHERE finished_at IS NULL ORDER BY created_at FOR SHARE")
    rows = cur.fetchall()
    notices = []
    for days, person in [(1, 'Luz'), (2, 'Michael')]:
        number = sum(business_deadline(row['created_at'], days).date() < today for row in rows)
        if number:
            notices.append(dict(to=[person], kind='unfinished_orders', source_key='unfinished-orders',
                                subject='Order drafts need attention', subject_es='Hay borradores de pedidos pendientes',
                                body=f'Unfinished order drafts: {number}. Open Needs details to review them.',
                                body_es=f'Borradores de pedidos pendientes: {number}. Abre Faltan datos para revisarlos.',
                                link='office.html?action=create_order&drafts=1'))
    return notices


def register_routes(app, api):
    import order_confirmation

    @app.get('/order-drafts')
    def list_drafts(request: Request, _: bool = Depends(api.verify_api_key)):
        with api.get_transaction() as cur:
            authorize(cur, api._actor_identity(request))
            cur.execute(f"SELECT {SUMMARY} FROM customer_order_drafts WHERE finished_at IS NULL ORDER BY saved_at DESC")
            return {'drafts': [dict(id=r['id'], saved_at=r['saved_at'], saved_name=r['saved_name'],
                                    customer=r['form']['customer']['label'], missing=missing(r['form']))
                               for r in cur.fetchall()]}

    @app.post('/order-drafts')
    def save_draft(req: Save, request: Request, _: bool = Depends(api.verify_api_key)):
        with api.get_transaction() as cur:
            return save(cur, api._actor_identity(request), req)

    @app.get('/order-drafts/{draft_id}')
    def get_draft(draft_id: UUID, request: Request, _: bool = Depends(api.verify_api_key)):
        with api.get_transaction() as cur:
            authorize(cur, api._actor_identity(request))
            return read(cur, draft_id)

    @app.post('/order-drafts/{draft_id}/discard')
    def discard(draft_id: UUID, req: Discard, request: Request, _: bool = Depends(api.verify_api_key)):
        with api.get_transaction() as cur:
            actor = api._actor_identity(request)
            authorize(cur, actor)
            if not req.reason.strip():
                fail(422, 'REASON_REQUIRED', 'Type why you are discarding this draft.', 'Escribe por qué descartas el borrador.')
            cur.execute("""UPDATE customer_order_drafts SET discard_reason=%s,finished_by=%s,finished_at=clock_timestamp()
                           WHERE id=%s AND version=%s AND finished_at IS NULL""",
                        (req.reason.strip(), actor['id'], str(draft_id), req.version))
            if cur.rowcount != 1:
                stale()
            return {'discarded': True}

    @app.get('/order-drafts/{draft_id}/original')
    def original(draft_id: UUID, request: Request, _: bool = Depends(api.verify_api_key)):
        with api.get_transaction() as cur:
            authorize(cur, api._actor_identity(request))
            cur.execute("""SELECT original, original_type FROM customer_order_drafts
                           WHERE id=%s AND original IS NOT NULL AND discard_reason IS NULL""", (str(draft_id),))
            row = cur.fetchone()
            if not row:
                fail(404, 'NO_ORIGINAL', 'No file was attached.', 'No se adjuntó un archivo.')
            return Response(bytes(row['original']), media_type=row['original_type'],
                            headers={'Cache-Control': 'private, no-store', 'X-Content-Type-Options': 'nosniff',
                                     'Content-Disposition': 'attachment'})

    order_confirmation.register_routes(app, api)
