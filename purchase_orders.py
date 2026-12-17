"""One purchasing form, one ordinary expected receipt per finished product."""
from datetime import date
from decimal import Decimal, InvalidOperation
from uuid import UUID

from fastapi import Depends, HTTPException, Request
from psycopg2.extras import Json
from pydantic import BaseModel, Field

import permissions
import resolution
import supplier_joins

ROUTES = {('GET', '/purchase-orders'), ('POST', '/purchase-orders')}


class Item(BaseModel):
    product: int | None = None
    name: str = ''
    quantity: str = ''
    unit: str = ''
    oats: str = ''


class Form(BaseModel):
    supplier: int | None = None
    name: str = ''
    number: str = ''
    expected: str = ''
    buyer: str = ''
    channel: str = ''
    note: str = ''
    items: list[Item] = Field(default_factory=list)


class Save(BaseModel):
    id: UUID
    revision: int = Field(ge=0)
    form: Form
    finish: bool = False


def fail(en, es, status=422):
    raise HTTPException(status, dict(error_code='PURCHASE_ORDER', message=en, message_es=es))


def access(cur, actor, write=False):
    cur.execute("SELECT display_name FROM person_choices WHERE actor_id=%s", (actor.get('id'),))
    people = cur.fetchall()
    name = people[0]['display_name'] if len(people) == 1 else None
    edit = name in permissions.ORDER_EDITORS
    if (actor.get('key_kind') != 'actor' or (not edit and (write or name != 'Arturo'))
            or (permissions.name_only(actor) and actor['name'] != name)):
        fail('Ask the office to finish this order.', 'Pide a la oficina que termine esta compra.', 403)
    if write:
        permissions.require("create_expected_receipt", actor)
    cur.execute("SELECT 1 FROM migration_markers WHERE name='122_purchase_orders'")
    if not cur.fetchone():
        fail('Purchase orders are unavailable.', 'Los pedidos de compra no están disponibles.', 409)
    return edit


def pounds(cur, item, product, pos):
    def bad():
        fail(f'Line {pos}: check the quantity and unit. If the pack weight is missing, enter total lb.',
             f'Línea {pos}: revisa cantidad y unidad. Si falta el peso del paquete, escribe el total en lb.')
    try:
        qty = Decimal(item.quantity)
    except InvalidOperation:
        bad()
    if not qty.is_finite() or not 0 < qty < 10**10:
        bad()
    if product['type'] in ('packaging', 'consumable') or product['uom'] == 'each':
        if item.unit != 'each' or qty != int(qty):
            bad()
        return qty
    if item.unit == 'bags' and 'bags' not in resolution.resolve(cur, resolution.ResolveRequest(
            kind='unit', query='bags', context=dict(product_id=item.product)))['allowed_units']:
        bad()
    weight = product['case_size_lb']
    factor = {'lb': 1, 'oz': Decimal('0.0625'), 'cases': weight, 'boxes': weight}.get(item.unit)
    if item.unit == 'bags' and weight:
        if product['pack_format'] == 'bagged' and product['bags_per_case']:
            factor = weight / product['bags_per_case']
        elif 'bag' in (product['uom'] or '').lower():
            factor = weight
    if not factor or factor <= 0 or (item.unit in ('cases','boxes','bags') and qty != int(qty)):
        bad()
    amount = qty * factor
    if not Decimal('0.0001') <= amount < 10**10:
        bad()
    return amount


def finish_lines(api, cur, actor, form):
    if not form.buyer.strip() or not form.items or not form.supplier:
        fail('Choose a supplier, add a product and say who ordered.',
             'Elige proveedor, agrega un producto e indica quién pidió.')
    sid = supplier_joins.current(cur, form.supplier)
    cur.execute('SELECT name FROM suppliers WHERE id=%s AND active FOR SHARE', (sid,))
    supplier = cur.fetchone()
    if not supplier or sid != form.supplier:
        fail('Choose the current supplier again.', 'Vuelve a elegir el proveedor actual.')
    form.name = supplier['name']
    try:
        expected = date.fromisoformat(form.expected) if form.expected else None
    except ValueError:
        fail('Check the expected date.', 'Revisa la fecha prevista.')
    api._lock_supplier_reference(cur, sid, form.number.strip() or None)
    if form.number.strip() and api._dedupe_existing_receipts(cur, sid, form.number.strip()):
        fail('That supplier already has this PO. Check expected deliveries first.',
             'Ese proveedor ya tiene este pedido. Revisa las entregas previstas primero.', 409)
    grouped = {}
    ids = []
    for pos, item in enumerate(form.items, 1):
        cur.execute("""SELECT name,type,uom,case_size_lb,pack_format,bags_per_case,kosher_controlled
                       FROM products WHERE id=%s AND active IS DISTINCT FROM false AND NOT coalesce(is_service,false) FOR SHARE""",
                    (item.product,))
        product = cur.fetchone()
        if not product:
            fail(f'Line {pos}: choose an active product.', f'Línea {pos}: elige un producto activo.')
        item.name = product['name']
        controlled = product['type'] == 'ingredient' and product['kosher_controlled']
        if (controlled and item.oats not in ('regular','yoshon')) or (not controlled and item.oats):
            fail(f'Line {pos}: mark controlled oats Regular or Yoshon. Clear the mark on other products.',
                 f'Línea {pos}: marca la avena controlada Regular o Yoshon. Quita la marca en otros productos.')
        weight = pounds(cur, item, product, pos)
        key = (item.product, item.oats)
        if key in grouped:
            if not controlled:
                fail(f'Line {pos}: combine repeated lines for this product.',
                     f'Línea {pos}: combina las líneas repetidas de este producto.')
            prior, total = grouped[key]
            weight += total
            if weight >= 10**10:
                fail('Check the combined quantity.', 'Revisa la cantidad total.')
            if prior.unit == item.unit:
                prior.quantity = str(Decimal(prior.quantity) + Decimal(item.quantity))
            else:
                prior.quantity, prior.unit = format(weight, 'f'), 'lb'
            item = prior
        grouped[key] = (item, weight)

    form.items = [item for item, _ in grouped.values()]
    for item, weight in grouped.values():
        er = api._create_expected_receipt_core(cur, item.product, sid, weight, expected,
                                               form.number, form.note, actor['name'])
        if item.oats:
            cur.execute('UPDATE expected_receipts SET oats_kind=%s WHERE id=%s', (item.oats, er['id']))
        ids.append(er['id'])
    return ids


def save_order(api, cur, actor, req):
    access(cur, actor, True)
    key = str(req.id)
    cur.execute('SELECT pg_advisory_xact_lock(hashtextextended(%s,122))', (key,))
    cur.execute('SELECT revision,finished_at FROM purchase_orders WHERE id=%s FOR UPDATE', (key,))
    old = cur.fetchone()
    if (old and old['finished_at']) or (old['revision'] if old else 0) != req.revision:
        fail('Already saved or changed. Reopen the purchase list before trying again.',
             'Ya se guardó o cambió. Vuelve a abrir la lista de compras antes de intentar otra vez.', 409)
    ids = finish_lines(api, cur, actor, req.form) if req.finish else []
    cur.execute("""INSERT INTO purchase_orders(id,revision,form,saved_by,finished_at)
        VALUES (%s,%s,%s,%s,CASE WHEN %s THEN clock_timestamp() END)
        ON CONFLICT (id) DO UPDATE SET form=excluded.form, revision=excluded.revision,
        saved_by=excluded.saved_by,saved_at=clock_timestamp(),finished_at=excluded.finished_at""",
                (key, req.revision + 1, Json(req.form.model_dump()), actor['id'], req.finish))
    for index, er in enumerate(ids):
        cur.execute('INSERT INTO purchase_order_items VALUES (%s,%s,%s)', (key, index, er))
    return dict(id=key, revision=req.revision+1, expected=ids)


def register_routes(app, api):
    @app.get('/purchase-orders')
    def purchases(request: Request, _: bool = Depends(api.verify_api_key)):
        with api.get_transaction() as cur:
            edit = access(cur, api._actor_identity(request))
            cur.execute("""SELECT p.id::text,p.form,p.revision,p.saved_at,p.finished_at,
                ARRAY(SELECT e.status FROM purchase_order_items i JOIN expected_receipts e ON e.id=i.expected_id
                      WHERE i.purchase_id=p.id ORDER BY i.position) AS states
                FROM purchase_orders p WHERE %s OR p.finished_at IS NOT NULL ORDER BY p.saved_at DESC""", (edit,))
            return dict(edit=edit, orders=cur.fetchall())

    @app.post('/purchase-orders')
    def purchase_save(req: Save, request: Request, _: bool = Depends(api.verify_api_key)):
        with api.get_transaction() as cur:
            return save_order(api, cur, api._actor_identity(request), req)
