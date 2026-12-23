"""One purchasing form, one ordinary expected receipt per finished product."""
from datetime import date
from hashlib import sha256
import json
import re
from typing import Literal
from decimal import Decimal, InvalidOperation
from uuid import UUID

from fastapi import Depends, HTTPException, Request
from psycopg2.extras import Json
from pydantic import BaseModel, Field

import receive_matching
import permissions
import coconut_containers
import supplier_joins

ROUTES = {('GET', '/purchase-orders'), ('POST', '/purchase-orders')}


class Confirmation(BaseModel, extra='forbid'):
    product: int
    unit: str
    weight: str = Field(max_length=32)
    source: str = Field(max_length=60)


class Item(BaseModel):
    model_config = {'str_max_length': 256}
    product: int | None = None
    name: str = ''
    quantity: str = Field('',max_length=60)
    unit: str = ''
    oats: str = ''
    weight: str = Field('', max_length=32)
    confirmation: Confirmation | None = None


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


class Save(BaseModel, extra='forbid'):
    id: UUID
    revision: int = Field(ge=0)
    form: Form
    finish: bool = False
    discard_reason: str | None = Field(None,max_length=1000)


class Submission(BaseModel, extra='forbid'):
    # An older server requires top-level form/id; it cannot silently ignore a custom weight.
    purchase: Save


class Change(BaseModel, extra='forbid'):
    id: UUID
    version: str = Field(max_length=64)
    operation: Literal['edit', 'cancel']
    number: str = Field('', max_length=100)
    expected: str = Field('', max_length=10)
    quantities: dict[int, str] = Field(default_factory=dict, max_length=100)
    note: str = Field('', max_length=2000)


def fail(en, es, status=422):
    raise HTTPException(status, dict(error_code='PURCHASE_ORDER', message=en, message_es=es))


def access(cur, actor, write=False):
    cur.execute("SELECT display_name FROM person_choices WHERE actor_id=%s", (actor.get('id'),))
    people = cur.fetchall()
    name = people[0]['display_name'] if len(people) == 1 else None
    edit = name in permissions.ORDER_EDITORS
    if (actor.get('key_kind') != 'actor' or (not edit and (write or name != 'Arturo'))
            or (permissions.name_only(actor) and actor['name'] != name)):
        fail('Ask the office to manage this purchase order.', 'Pide a la oficina que gestione este pedido de compra.', 403)
    if write:
        permissions.require("create_expected_receipt", actor)
    cur.execute("SELECT 1 FROM migration_markers WHERE name='122_purchase_orders'")
    if not cur.fetchone():
        fail('Purchase orders are unavailable.', 'Los pedidos de compra no están disponibles.', 409)
    return edit


PACKS = ('cases', 'boxes', 'bags')


def units(product):
    if product['type'] in ('packaging', 'consumable') or product['uom'] == 'each':
        return ['each']
    return ['lb', 'oz', *PACKS]


def options(cur, product_id):
    cur.execute("""SELECT type,uom,case_size_lb,default_case_weight_lb,bags_per_case
                   FROM products WHERE id=%s AND active IS DISTINCT FROM false
                   AND NOT coalesce(is_service,false)""", (product_id,))
    product = cur.fetchone()
    if not product:
        fail('Choose an active product.', 'Elige un producto activo.')
    result = dict(units=units(product), suggestions={})
    if 'each' in result['units']:
        return result
    cur.execute("""SELECT t.case_size_lb AS weight, MAX(t.business_date) AS day
                   FROM ledger_current_transactions t JOIN ledger_current_transaction_lines l
                     ON l.transaction_id=t.id
                   WHERE t.type='receive' AND t.effective_status='posted' AND l.product_id=%s
                     AND t.case_size_lb>0 AND t.case_size_lb<>1
                   GROUP BY t.case_size_lb LIMIT 2""", (product_id,))
    history = cur.fetchall()
    if len(history) > 1:
        return result
    if history:
        weight, source = history[0]['weight'], 'delivery:' + str(history[0]['day'])
    else:
        weight = product['case_size_lb'] or product['default_case_weight_lb']
        source = 'product'
    if weight and weight > 0:
        for unit in PACKS:
            if unit != 'bags' or (product['bags_per_case'] or 1) <= 1:
                result['suggestions'][unit] = dict(weight=plain(weight), source=source)
    return result


def plain(value):
    return format(Decimal(value).normalize(), 'f')


def amount(quantity, unit, factor, pos, *, delivered=0):
    try:
        if len(quantity) > 60 or not re.fullmatch(r'(?:[0-9]+(?:\.[0-9]*)?|\.[0-9]+)', quantity.strip()):
            raise ValueError
        qty = Decimal(quantity)
        if delivered and factor and qty * factor < delivered:
            below(delivered, 'each' if unit == 'each' else 'lb')
        if (qty.is_finite() and 0 < qty < 10**10 and factor and 0 < factor < 10**10
                and (unit in ('lb', 'oz') or qty == int(qty))):
            total = qty * factor
            if Decimal('0.0001') <= total < 10**10 and total == total.quantize(Decimal('.0001')):
                return total
    except (InvalidOperation, ValueError):
        pass
    fail(f'Line {pos}: check the quantity and weight (up to four decimal places in lb).',
         f'Línea {pos}: revisa la cantidad y el peso (hasta cuatro decimales en lb).')


def pounds(cur, item, product, pos):
    if item.unit not in units(product):
        fail(f'Line {pos}: choose a valid unit.', f'Línea {pos}: elige una unidad válida.')
    factor = Decimal('0.0625') if item.unit == 'oz' else 1
    if item.unit in PACKS:
        proof = item.confirmation
        if (not proof or not item.weight or (proof.product, proof.unit, proof.weight) !=
                (item.product, item.unit, item.weight)):
            fail(f'Line {pos}: confirm the weight or enter another weight.',
                 f'Línea {pos}: confirma el peso o escribe otro.')
        if proof.source != 'typed':
            suggestion = options(cur, item.product)['suggestions'].get(item.unit)
            if suggestion != dict(weight=item.weight, source=proof.source):
                raise HTTPException(422, dict(
                    error_code='PURCHASE_WEIGHT_CHANGED', line=pos,
                    message=f'Line {pos}: the suggested weight or its source changed. Check the weight again.',
                    message_es=f'Línea {pos}: cambió el peso sugerido o su origen. Revisa el peso otra vez.'))
        try:
            if not re.fullmatch(r'(?:[0-9]+(?:\.[0-9]*)?|\.[0-9]+)', item.weight.strip()):
                raise InvalidOperation
            factor = Decimal(item.weight)
            if not factor.is_finite():
                factor = None
        except InvalidOperation:
            factor = None
    else:
        item.weight, item.confirmation = '', None
    return amount(item.quantity, item.unit, factor, pos)


def in_use(api,cur,sid,number,exclude=()):
    prior=api._dedupe_existing_receipts(cur,sid,number)
    # A non-cancelled duplicate always blocks. Refuse it before taking locks
    # on another open purchase (two people could be swapping PO numbers).
    if any(r['id'] not in exclude and r['status'] != 'cancelled' for r in prior):
        return True
    ids=[r['id'] for r in prior if r['id'] not in exclude]
    if not ids:
        return False
    cur.execute("SELECT status FROM expected_receipts WHERE id=ANY(%s) ORDER BY id FOR UPDATE",(ids,))
    if any(r['status']!='cancelled' for r in cur.fetchall()):
        return True
    cur.execute(f"""SELECT 1 FROM expected_receipts er JOIN transactions t
                    ON {receive_matching.received_filter(cur)}
                    JOIN ledger_current_transactions ct ON ct.id=t.id AND ct.effective_status='posted'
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
        fail('That supplier already has this PO. Check purchase orders first.',
             'Ese proveedor ya tiene este pedido. Revisa los pedidos de compra primero.', 409)
    import kosher_oats
    import yashan_season
    yashan_season.lock_for_posting(cur)
    grouped = {}
    components = {}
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
            if prior.unit in PACKS or item.unit in PACKS:
                # The combined oats row may be in pounds. Keep both original
                # pack confirmations even when the conversions differ.
                components.setdefault(key, [prior.model_dump()]).append(item.model_dump())
            weight += total
            if weight >= 10**10:
                fail('Check the combined quantity.', 'Revisa la cantidad total.')
            if prior.unit == item.unit and prior.weight == item.weight:
                prior.quantity = str(Decimal(prior.quantity) + Decimal(item.quantity))
            else:
                prior.quantity, prior.unit = format(weight, 'f'), 'lb'
                prior.weight, prior.confirmation = '', None
            item = prior
        grouped[key] = (item, weight)

    form.items = [item for item, _ in grouped.values()]
    for item, weight in grouped.values():
        er = api._create_expected_receipt_core(cur, item.product, sid, weight, expected,
                                               form.number, None, actor['name'])
        if item.oats:
            cur.execute('UPDATE expected_receipts SET oats_kind=%s WHERE id=%s', (item.oats, er['id']))
        ids.append(er['id'])
    return ids, components


def save_order(api, cur, actor, req):
    access(cur, actor, True)
    key = str(req.id)
    cur.execute('SELECT pg_advisory_xact_lock(hashtextextended(%s,122))', (key,))
    cur.execute('SELECT revision,finished_at,form FROM purchase_orders WHERE id=%s FOR UPDATE', (key,))
    old = cur.fetchone()
    if (old and (old['finished_at'] or 'discard_reason' in old['form'])) or (old['revision'] if old else 0) != req.revision:
        fail('Already saved or changed. Reopen the purchase orders list before trying again.',
             'Ya se guardó o cambió. Vuelve a abrir la lista de pedidos de compra antes de intentar otra vez.', 409)
    if req.discard_reason is not None:
        if not old or req.finish or not req.discard_reason.strip():
            fail('Open a saved draft and type a reason to discard it.',
                 'Abre un borrador guardado y escribe el motivo para descartarlo.')
        cur.execute("""UPDATE purchase_orders SET form=form || jsonb_build_object('discard_reason',%s::text),
                     saved_by=%s,saved_at=clock_timestamp(),revision=revision+1 WHERE id=%s""",
                    (req.discard_reason.strip(),actor['id'],key))
        return dict(id=key,revision=req.revision+1,discarded=True)
    ids, components = finish_lines(api, cur, actor, req.form) if req.finish else ([], {})
    stored=req.form.model_dump()
    if ids:
        cur.execute("SELECT id,expected_qty FROM expected_receipts WHERE id=ANY(%s)",(ids,))
        weights={r['id']:str(r['expected_qty']) for r in cur.fetchall()}
        for item,er in zip(stored['items'],ids):
            item['original_weight']=weights[er]
            key_parts = (item['product'], item['oats'])
            if key_parts in components:
                item['components'] = components[key_parts]
    cur.execute("""INSERT INTO purchase_orders(id,revision,form,saved_by,finished_at)
        VALUES (%s,%s,%s,%s,CASE WHEN %s THEN clock_timestamp() END)
        ON CONFLICT (id) DO UPDATE SET form=excluded.form, revision=excluded.revision,
        saved_by=excluded.saved_by,saved_at=clock_timestamp(),finished_at=excluded.finished_at""",
                (key, req.revision + 1, Json(stored), actor['id'], req.finish))
    for index, er in enumerate(ids):
        cur.execute('INSERT INTO purchase_order_items VALUES (%s,%s,%s)', (key, index, er))
    return dict(id=key, revision=req.revision+1, expected=ids)


def line_factor(item, row):
    unit = item['unit']
    if unit not in PACKS:
        return Decimal('0.0625') if unit == 'oz' else Decimal(1)
    if item.get('weight'):
        return Decimal(item['weight'])
    if item.get('original_weight'):
        return Decimal(item['original_weight']) / Decimal(item['quantity'])
    # Orders from before the original conversion was stored.
    weight = row['case_size_lb']
    if unit == 'bags' and weight and row['pack_format'] == 'bagged' and row['bags_per_case']:
        weight /= row['bags_per_case']
    return weight or row['expected_qty'] / Decimal(item['quantity'])


def current_rows(cur, orders, edit):
    by_id = {o['id']: o for o in orders}
    if not orders:
        return orders
    waiting = {}
    if coconut_containers.enabled(cur):
        cur.execute("""SELECT c.expected_id,c.reference FROM coconut_containers c
                       JOIN purchase_order_items i ON i.expected_id=c.expected_id
                       JOIN expected_receipts e ON e.id=i.expected_id
                       WHERE e.status='open' AND i.purchase_id=ANY(%s::uuid[]) AND """
                    + coconut_containers.WAITING + " ORDER BY c.id", (list(by_id),))
        for c in cur.fetchall():
            waiting.setdefault(c['expected_id'], []).append(c['reference'])
    for order in orders:
        if not edit:
            order['form'].pop('note', None)
            order['form'].pop('history', None)
        order['states'] = []
    cur.execute(f"""SELECT i.purchase_id::text,i.position,e.id,e.status,e.expected_qty,e.updated_at,
                       e.expected_date,e.reference_number,e.oats_kind,p.case_size_lb,p.pack_format,
                       p.bags_per_case,p.name,d.received,d.deliveries
                    FROM purchase_order_items i JOIN expected_receipts e ON e.id=i.expected_id
                    JOIN products p ON p.id=e.product_id
                    LEFT JOIN LATERAL (
                        SELECT coalesce(sum(l.quantity_lb),0) received, array_agg(t.id ORDER BY t.id) deliveries
                        FROM transactions t JOIN ledger_current_transactions ct
                          ON ct.id=t.id AND ct.effective_status='posted'
                        JOIN ledger_current_transaction_lines l ON l.transaction_id=t.id
                        WHERE {receive_matching.received_filter(cur, er='e.id')}
                    ) d ON true
                    WHERE i.purchase_id=ANY(%s::uuid[]) ORDER BY i.purchase_id,i.position""", (list(by_id),))
    for row in cur.fetchall():
        order = by_id[row['purchase_id']]
        order['states'].append(row['status'])
        item = order['form']['items'][row['position']]
        factor = line_factor(item, row)
        item.update(id=row['id'], name=row['name'], quantity=plain(row['expected_qty'] / factor),
                    factor=plain(factor), total=plain(row['expected_qty']), received=plain(row['received']),
                    expected=str(row['expected_date'] or ''), number=row['reference_number'] or '',
                    oats=row['oats_kind'] or '', status=row['status'], containers=waiting.get(row['id'], []),
                    updated=str(row['updated_at']), deliveries=row['deliveries'])
    for order in orders:
        if not order['finished_at']:
            continue
        form = order['form']
        items = form['items']
        live = next((i for i in items if i['status'] == 'open'), items[0])
        form.update(number=live['number'], expected=live['expected'])
        if 'open' in order['states']:
            order['status'] = 'partial' if any(Decimal(i['received']) for i in items) else 'open'
        else:
            order['status'] = 'cancelled' if set(order['states']) == {'cancelled'} else 'closed'
        order['version'] = sha256(json.dumps([order['revision'], items], sort_keys=True).encode()).hexdigest()
        for item in items:
            item.pop('updated')
            item.pop('deliveries')
    return orders


def below(delivered, unit='lb'):
    fail(f'Already delivered: {plain(delivered)} {unit}. Enter at least that amount.',
         f'Ya se entregaron {plain(delivered)} {unit}. Escribe al menos esa cantidad.')


def history(cur, key, actor, changes, note=''):
    cur.execute('SELECT display_name FROM person_choices WHERE actor_id=%s', (actor['id'],))
    name = cur.fetchone()['display_name']
    cur.execute("""UPDATE purchase_orders SET revision=revision+1,
                   form=jsonb_set(form,'{history}',coalesce(form->'history','[]'::jsonb) ||
                       jsonb_build_array(jsonb_build_object('actor',%s::text,'actor_id',%s::int,
                       'at',clock_timestamp(),'changes',%s::jsonb,'note',%s::text))) WHERE id=%s""",
                (name, actor['id'], Json(changes), note.strip(), key))


def change_order(api, cur, actor, req):
    access(cur, actor, True)
    key = str(req.id)
    # Lock the products first, in the same order as duplicate checks. Re-read
    # deliveries in a separate statement after waiting for a dock or late link.
    cur.execute("""SELECT e.id,e.supplier_id FROM expected_receipts e
                   JOIN purchase_order_items i ON i.expected_id=e.id
                   WHERE i.purchase_id=%s ORDER BY e.id FOR UPDATE OF e""", (key,))
    rows = cur.fetchall()
    cur.execute("""SELECT id::text,form,revision,finished_at FROM purchase_orders
                   WHERE id=%s AND finished_at IS NOT NULL FOR UPDATE""", (key,))
    order = cur.fetchone()
    if not order or not rows:
        fail('Purchase order not found.', 'No se encontró el pedido de compra.', 404)
    current_rows(cur, [order], True)
    if order['version'] != req.version or 'open' not in order['states']:
        raise HTTPException(409, dict(error_code='PURCHASE_CHANGED',
            message='The purchase order changed. Review the latest amounts.',
            message_es='El pedido de compra cambió. Revisa las cantidades actuales.'))
    items = order['form']['items']
    cancel = req.operation == 'cancel'
    number = req.number.strip()
    if not cancel:
        if not {'expected', 'number'}.issubset(req.model_fields_set):
            fail('Review the PO number and expected date.', 'Revisa el número de PO y la fecha prevista.')
        if set(req.quantities) != {i['id'] for i in items if i['status'] == 'open'}:
            fail('Check the open products.', 'Revisa los productos pendientes.')
        try:
            expected = date.fromisoformat(req.expected).isoformat() if req.expected else ''
        except ValueError:
            fail('Check the expected date.', 'Revisa la fecha prevista.')
        if number and any(i['number'] != number for i in items):
            sid = supplier_joins.current(cur, rows[0]['supplier_id'])
            api._lock_supplier_reference(cur, sid, number)
            if in_use(api, cur, sid, number, [i['id'] for i in items]):
                fail('This supplier already has that PO number.', 'Este proveedor ya tiene ese número de pedido.', 409)
    changes = []
    for pos, item in enumerate(items, 1):
        old = {k: item[k] for k in ('number', 'expected', 'quantity', 'total', 'status')}
        new = old.copy()
        if not cancel:
            new['number'] = number
        if item['status'] == 'open':
            delivered = Decimal(item['received'])
            if cancel:
                new['status'] = 'closed' if delivered else 'cancelled'
            else:
                qty = req.quantities[item['id']]
                # A legacy by-product edit may have set a weight between whole cases.
                # Keep that exact weight on a date or number change.
                if qty == item['quantity']:
                    total = Decimal(item['total'])
                    if total < delivered:
                        below(delivered, 'each' if item['unit'] == 'each' else 'lb')
                else:
                    total = amount(qty, item['unit'], Decimal(item['factor']), pos, delivered=delivered)
                new.update(expected=expected, total=plain(total), quantity=plain(qty))
                if total == delivered:
                    new['status'] = 'closed'
        if new == old:
            continue
        if item['status'] != 'open':
            cur.execute("""UPDATE expected_receipts SET reference_number=%s,updated_at=clock_timestamp()
                           WHERE id=%s""", (number or None, item['id']))
        else:
            cur.execute("""UPDATE expected_receipts SET reference_number=%s,expected_date=%s,expected_qty=%s,
                           status=%s,updated_at=clock_timestamp() WHERE id=%s""",
                        (new['number'] or None, new['expected'] or None, new['total'], new['status'], item['id']))
        changes.append(dict(id=item['id'], product=item['name'], oats=item['oats'],
                            unit=item['unit'], old=old, new=new))
    if not changes:
        fail('Nothing changed.', 'No hubo cambios.')
    history(cur, key, actor, changes, req.note)
    return dict(id=key, revision=order['revision']+1)


def register_routes(app, api):
    @app.get('/purchase-orders')
    def purchases(request: Request, offset: int = 0, order: UUID | None = None,
                  product: int | None = None, batch: int = 0, _: bool = Depends(api.verify_api_key)):
        with api.get_transaction() as cur:
            edit = access(cur, api._actor_identity(request))
            if product is not None:
                return options(cur, product)
            cur.execute("""SELECT p.id::text,p.form,p.revision,p.saved_at,p.finished_at
                FROM purchase_orders p WHERE (%s OR p.finished_at IS NOT NULL) AND NOT (p.form ? 'discard_reason')
                AND (%s::uuid IS NULL OR p.id=%s)
                ORDER BY p.saved_at DESC,p.id LIMIT 100 OFFSET %s""",
                        (edit, str(order) if order else None, str(order) if order else None, max(offset, 0)))
            result = dict(edit=edit, orders=current_rows(cur, cur.fetchall(), edit))
            if batch:
                result['batch'] = 1
            return result

    @app.post('/purchase-orders')
    def purchase_save(req: Save | Submission | Change, request: Request, _: bool = Depends(api.verify_api_key)):
        with api.get_transaction() as cur:
            actor = api._actor_identity(request)
            if isinstance(req, Change):
                return change_order(api, cur, actor, req)
            return save_order(api, cur, actor, req.purchase if isinstance(req, Submission) else req)
