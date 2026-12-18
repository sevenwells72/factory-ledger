"""One purchasing form, one ordinary expected receipt per finished product."""
from datetime import date
from decimal import Decimal, InvalidOperation
from uuid import UUID

from fastapi import Depends, HTTPException, Request
from psycopg2.extras import Json
from pydantic import BaseModel, Field

import receive_matching
import permissions
import resolution
import supplier_joins

ROUTES = {('GET', '/purchase-orders'), ('POST', '/purchase-orders')}


class Item(BaseModel):
    model_config = {'str_max_length': 256}
    product: int | None = None
    name: str = ''
    quantity: str = Field('',max_length=60)
    unit: str = ''
    oats: str = ''


class Form(BaseModel):
    model_config = {'str_max_length': 256}
    supplier: int | None = None
    name: str = ''
    number: str = Field('',max_length=100)
    expected: str = ''
    buyer: str = ''
    channel: str = ''
    note: str = Field('',max_length=2000)
    items: list[Item] = Field(default_factory=list,max_length=100)


class Save(BaseModel):
    id: UUID
    revision: int = Field(ge=0)
    form: Form
    finish: bool = False
    discard_reason: str | None = Field(None,max_length=1000)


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


def in_use(api,cur,sid,number):
    prior=api._dedupe_existing_receipts(cur,sid,number)
    if not prior:
        return False
    ids=[r['id'] for r in prior]
    cur.execute("SELECT status FROM expected_receipts WHERE id=ANY(%s) ORDER BY id FOR UPDATE",(ids,))
    if any(r['status']!='cancelled' for r in cur.fetchall()):
        return True
    cur.execute(f"""SELECT 1 FROM expected_receipts er JOIN transactions t
                    ON {receive_matching.received_filter(cur)}
                    WHERE er.id=ANY(%s) LIMIT 1""",(ids,))
    return bool(cur.fetchone())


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
    if form.number.strip() and in_use(api,cur,sid,form.number.strip()):
        fail('That supplier already has this PO. Check expected deliveries first.',
             'Ese proveedor ya tiene este pedido. Revisa las entregas previstas primero.', 409)
    import kosher_oats
    import yashan_season
    yashan_season.lock_for_posting(cur)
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
        if controlled and kosher_oats.automatic_yoshon(cur, item.product):
            item.oats = 'yoshon'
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
                                               form.number, None, actor['name'])
        if item.oats:
            cur.execute('UPDATE expected_receipts SET oats_kind=%s WHERE id=%s', (item.oats, er['id']))
        ids.append(er['id'])
    return ids


def save_order(api, cur, actor, req):
    access(cur, actor, True)
    key = str(req.id)
    cur.execute('SELECT pg_advisory_xact_lock(hashtextextended(%s,122))', (key,))
    cur.execute('SELECT revision,finished_at,form FROM purchase_orders WHERE id=%s FOR UPDATE', (key,))
    old = cur.fetchone()
    if (old and (old['finished_at'] or 'discard_reason' in old['form'])) or (old['revision'] if old else 0) != req.revision:
        fail('Already saved or changed. Reopen the purchase list before trying again.',
             'Ya se guardó o cambió. Vuelve a abrir la lista de compras antes de intentar otra vez.', 409)
    if req.discard_reason is not None:
        if not old or req.finish or not req.discard_reason.strip():
            fail('Open a saved draft and type a reason to discard it.',
                 'Abre un borrador guardado y escribe el motivo para descartarlo.')
        cur.execute("""UPDATE purchase_orders SET form=form || jsonb_build_object('discard_reason',%s::text),
                     saved_by=%s,saved_at=clock_timestamp(),revision=revision+1 WHERE id=%s""",
                    (req.discard_reason.strip(),actor['id'],key))
        return dict(id=key,revision=req.revision+1,discarded=True)
    ids = finish_lines(api, cur, actor, req.form) if req.finish else []
    stored=req.form.model_dump()
    if ids:
        cur.execute("SELECT id,expected_qty FROM expected_receipts WHERE id=ANY(%s)",(ids,))
        weights={r['id']:str(r['expected_qty']) for r in cur.fetchall()}
        for item,er in zip(stored['items'],ids):
            item['original_weight']=weights[er]
    cur.execute("""INSERT INTO purchase_orders(id,revision,form,saved_by,finished_at)
        VALUES (%s,%s,%s,%s,CASE WHEN %s THEN clock_timestamp() END)
        ON CONFLICT (id) DO UPDATE SET form=excluded.form, revision=excluded.revision,
        saved_by=excluded.saved_by,saved_at=clock_timestamp(),finished_at=excluded.finished_at""",
                (key, req.revision + 1, Json(stored), actor['id'], req.finish))
    for index, er in enumerate(ids):
        cur.execute('INSERT INTO purchase_order_items VALUES (%s,%s,%s)', (key, index, er))
    return dict(id=key, revision=req.revision+1, expected=ids)


def current_rows(cur,orders,edit):
    by_id={o['id']:o for o in orders}
    for row in orders:
        if not edit:
            row['form'].pop('note',None)
        row['states']=[]
    cur.execute("""SELECT i.purchase_id::text,i.position,e.status,e.expected_qty,p.type,p.uom,p.case_size_lb,
                   p.pack_format,p.bags_per_case FROM purchase_order_items i
                   JOIN expected_receipts e ON e.id=i.expected_id JOIN products p ON p.id=e.product_id
                   WHERE i.purchase_id=ANY(%s::uuid[]) ORDER BY i.purchase_id,i.position""",(list(by_id),))
    for r in cur.fetchall():
        row=by_id[r['purchase_id']]
        row['states'].append(r['status'])
        item=row['form']['items'][r['position']]
        saved=item.pop('original_weight',None)
        try:
            # Older purchases predate the stored conversion.
            original=Decimal(saved) if saved else pounds(cur,Item(**item),r,r['position']+1)
        except HTTPException:
            original=None
        if original:
            count=Decimal(item['quantity'])*r['expected_qty']/original
            if item['unit'] in ('oz','lb') or count==int(count):
                item['quantity']=format(count.normalize(),'f')
                continue
        item.update(quantity=format(r['expected_qty'].normalize(),'f'),unit='lb')
    return orders


def register_routes(app, api):
    @app.get('/purchase-orders')
    def purchases(request: Request, offset: int = 0, _: bool = Depends(api.verify_api_key)):
        with api.get_transaction() as cur:
            edit = access(cur, api._actor_identity(request))
            cur.execute("""SELECT p.id::text,p.form,p.revision,p.saved_at,p.finished_at
                FROM purchase_orders p WHERE (%s OR p.finished_at IS NOT NULL) AND NOT (p.form ? 'discard_reason')
                ORDER BY p.saved_at DESC,p.id LIMIT 100 OFFSET %s""", (edit,max(offset,0)))
            return dict(edit=edit, orders=current_rows(cur,cur.fetchall(),edit))

    @app.post('/purchase-orders')
    def purchase_save(req: Save, request: Request, _: bool = Depends(api.verify_api_key)):
        with api.get_transaction() as cur:
            return save_order(api, cur, api._actor_identity(request), req)
