"""Purchase requests (migration 114; procurement/receiving plan, the part left out of PRs 288 and 291).

Owner decisions:
* 2026-12-03: Arturo enters a request when something runs short; Luz and Michael are told at once
  for each new request. A request shows "ordered" once an order is placed and closes when the
  delivery comes. If the item already has an open request or an order on the way, FL warns and
  shows it, and the request can still be saved. Only Arturo, Luz and Michael see the open list.
* 2026-12-10: call them "purchase requests". Part delivery: the request closes at the first
  delivery; the order stays open for the rest. Miriam does not see the list.
* 2026-12-11: every notice is emailed right away, at any hour. While a request is still not
  ordered, the same people are reminded every weekday at 8 AM New York time
  (scripts/notice_reminders.py runs `reminders`).
* 2026-12-14: Arturo has no email; his notices are in his list only.
* 2026-12-16: Arturo enters a request (floor workers tell him, they do not enter it). Luz orders
  routine items; Michael orders major purchases such as coconut.

The list is the supply-request table of migration 043 (never used in production), widened by 114.
"Ordered" and "closed" are worked out from orders and deliveries every time the list is read:
  ordered = an order for the item placed at or after the request (cancelled orders do not count),
            or the order on the way that Luz or Michael linked it to;
  closed  = that order has a posted delivery entered in FL at or after the request (the server's
            clock, not the delivery time typed on the form).
So a voided delivery, an undone late link or a cancelled order put the request back by itself.

Off until migration 114's marker exists: the routes answer "not switched on yet" and the old
/supply-requests queue keeps working as before (supplies.py).
"""
import supplier_joins
import re
from datetime import datetime, time as day_time
from typing import Literal, Optional

from fastapi import Depends, HTTPException, Query, Request
from pydantic import BaseModel, Field, confloat

import permissions
import person_notices
import receive_matching

MARKER = '114_purchase_requests'
SEE = ('Arturo', 'Luz', 'Michael')          # the only names that see the list (2026-12-03, 2026-12-10)
ORDERERS = ('Luz', 'Michael')                # told of each request; link it to an order; cancel any
ENTERER = 'Arturo'                           # the only one who enters a request (2026-12-16)
ITEM_TYPES = ('ingredient', 'packaging', 'consumable')
LINK = 'purchase-requests.html'

ROUTES = frozenset({
    ('GET', '/purchase-requests'),
    ('GET', '/purchase-requests/check'),
    ('POST', '/purchase-requests'),
    ('POST', '/purchase-requests/{request_id}/link'),
    ('POST', '/purchase-requests/{request_id}/unlink'),
    ('POST', '/purchase-requests/{request_id}/cancel'),
})
WRITE_ROUTES = frozenset(r for r in ROUTES if r[0] == 'POST')


def active(cur):
    cur.execute('SELECT 1 FROM migration_markers WHERE name=%s', (MARKER,))
    return cur.fetchone() is not None


def _fail(status, code, en, es, **extra):
    raise HTTPException(status, {'error_code': code, 'message': en, 'message_es': es, **extra})


def clean(text, limit=1000):
    text = re.sub(r'\s+', ' ', (text or '').strip())
    return text[:limit] or None


# ---------------------------------------------------------------------------
# 1. Who may do what (server side; the page only shows what FL returns)
# ---------------------------------------------------------------------------
def who(cur, me):
    """'Arturo', 'Luz', 'Michael' or None. An owner identity that is not on a name button is Michael."""
    name = person_notices.name_of(cur, me.get('id'))
    if name:
        return name
    if permissions.role_of(me) in (permissions.OWNER, permissions.SELECTED_OWNER):
        return 'Michael'
    return None


def require_seer(cur, me):
    name = who(cur, me)
    if name not in SEE:
        _fail(403, 'PURCHASE_REQUESTS_ARTURO_LUZ_MICHAEL_ONLY',
              'Only Arturo, Luz and Michael see purchase requests.',
              'Solo Arturo, Luz y Michael ven las solicitudes de compra.')
    return name


# ---------------------------------------------------------------------------
# 2. Reading: status worked out from orders and deliveries
# ---------------------------------------------------------------------------
def _select(cur):
    """Every request with its order and that order's first delivery entered after the request.

    A hand-made link wins outright (if its order is cancelled, the request is not ordered).
    Otherwise, among the item's orders placed at or after the request (cancelled ones never
    count), the one with the earliest such delivery wins, else the earliest order."""
    delivered = receive_matching.received_filter(cur, t='t', er='x.id')
    return supplier_joins.project(cur, f'''
      SELECT sr.id, sr.product_id, sr.item_text, sr.qty, sr.note, sr.requested_by, sr.status AS row_status,
             sr.created_at, sr.done_at, sr.requested_by_actor_id, sr.order_id AS linked_order_id,
             sr.linked_at, sr.link_note, sr.cancelled_at, sr.cancel_reason,
             p.name AS product_name, p.uom, p.type AS product_type,
             ra.name AS requested_by_actor, la.name AS linked_by, ca.name AS cancelled_by,
             o.id AS order_id, o.how AS order_how, o.reference_number, o.expected_qty, o.expected_date,
             o.order_status, o.order_created_at, o.supplier_name,
             o.delivery_id AS delivery_transaction_id, o.delivery_receipt, o.delivered_at
      FROM supply_requests sr
      LEFT JOIN products p ON p.id = sr.product_id
      LEFT JOIN actors ra ON ra.id = sr.requested_by_actor_id
      LEFT JOIN actors la ON la.id = sr.linked_by_actor_id
      LEFT JOIN actors ca ON ca.id = sr.cancelled_by_actor_id
      LEFT JOIN LATERAL (
          SELECT er.id, x.how, er.reference_number, er.expected_qty, er.expected_date, er.status AS order_status,
                 er.created_at AS order_created_at, s.name AS supplier_name,
                 dd.id AS delivery_id, dd.receipt_number AS delivery_receipt, dd.occurred_at AS delivered_at
          FROM (SELECT sr.order_id AS id, 'linked' AS how WHERE sr.order_id IS NOT NULL
                UNION ALL
                SELECT e2.id, 'placed' FROM expected_receipts e2
                 WHERE sr.order_id IS NULL AND sr.product_id IS NOT NULL
                   AND e2.product_id = sr.product_id AND e2.created_at >= sr.created_at
               ) x
          JOIN expected_receipts er ON er.id = x.id AND er.status <> 'cancelled'
          LEFT JOIN suppliers s ON s.id=fl_supplier_id(er.supplier_id)
          LEFT JOIN LATERAL (
              SELECT t.id, t.receipt_number, t.occurred_at, t.created_at FROM transactions t
              JOIN ledger_current_transactions ct ON ct.id = t.id AND ct.effective_status = 'posted'
              WHERE t.type = 'receive' AND {delivered} AND t.created_at >= sr.created_at
              ORDER BY t.created_at, t.id LIMIT 1) dd ON true
          ORDER BY (dd.id IS NULL), dd.created_at, er.created_at, er.id LIMIT 1) o ON sr.status = 'open' ''')


def status_of(row):
    if row['row_status'] == 'cancelled':
        return 'cancelled'
    if row['row_status'] == 'done':                 # 043's older queue: marked done by hand
        return 'closed'
    if row['delivery_transaction_id'] is not None:
        return 'closed'
    if row['order_id'] is not None:
        return 'ordered'
    return 'not_ordered'


def _iso(value):
    return value.isoformat() if value is not None else None


def view(row):
    status = status_of(row)
    name = row['product_name'] if row['product_id'] is not None else row['item_text']
    out = {'id': row['id'], 'status': status, 'product_id': row['product_id'], 'item': name,
           'product_type': row['product_type'],
           'qty': float(row['qty']) if row['qty'] is not None else None,
           'unit': (row['uom'] or 'lb') if row['product_id'] is not None else None,
           'note': row['note'], 'requested_by': row['requested_by_actor'] or row['requested_by'],
           'requested_by_actor_id': row['requested_by_actor_id'], 'created_at': _iso(row['created_at']),
           'linked_order_id': row['linked_order_id'],          # kept even if that order was cancelled since
           'order': None, 'delivery': None, 'cancelled': None}
    if row['order_id'] is not None and status in ('ordered', 'closed'):
        out['order'] = {'id': row['order_id'], 'how': row['order_how'], 'reference_number': row['reference_number'],
                        'supplier_name': row['supplier_name'], 'expected_qty': float(row['expected_qty']),
                        'expected_date': _iso(row['expected_date']), 'status': row['order_status'],
                        'placed_at': _iso(row['order_created_at']),
                        'linked_by': row['linked_by'] if row['order_how'] == 'linked' else None,
                        'linked_at': _iso(row['linked_at']) if row['order_how'] == 'linked' else None,
                        'link_note': row['link_note'] if row['order_how'] == 'linked' else None}
    if row['delivery_transaction_id'] is not None and status == 'closed':
        out['delivery'] = {'transaction_id': row['delivery_transaction_id'], 'receipt_number': row['delivery_receipt'],
                           'delivered_at': _iso(row['delivered_at'])}
    if status == 'closed' and row['row_status'] == 'done':
        out['delivery'] = {'transaction_id': None, 'receipt_number': None, 'delivered_at': _iso(row['done_at'])}
    if status == 'cancelled':
        out['cancelled'] = {'by': row['cancelled_by'], 'at': _iso(row['cancelled_at']), 'reason': row['cancel_reason']}
    return out


def fetch(cur, request_id, *, lock=False):
    if lock:
        cur.execute('SELECT id FROM supply_requests WHERE id=%s FOR UPDATE', (request_id,))
        if not cur.fetchone():
            return None
    cur.execute(_select(cur) + ' WHERE sr.id = %s', (request_id,))
    row = cur.fetchone()
    return view(row) if row else None


def listing(cur, show='open', limit=None, product_id=None):
    """Open = not ordered or ordered: every one, never cut. All = also the closed and cancelled
    ones, newest first (the page asks for at most `limit` of those)."""
    where, params = [], []
    if show == 'open':
        where.append("sr.status = 'open'")             # closed ones are dropped below, after working them out
    if product_id is not None:
        where.append('sr.product_id = %s'); params.append(product_id)
    cur.execute(_select(cur) + (' WHERE ' + ' AND '.join(where) if where else '')
                + ' ORDER BY sr.created_at DESC, sr.id DESC', params)
    items = [view(r) for r in cur.fetchall()]
    if show == 'open':
        items = [i for i in items if i['status'] in ('not_ordered', 'ordered')]
    return items[:limit] if limit else items


def existing(cur, product_id, exclude=None):
    """What a new request for this item would duplicate: open requests and orders on the way."""
    requests = [r for r in listing(cur, 'open', product_id=product_id) if r['id'] != exclude]
    return {'open_requests': requests, 'orders_on_the_way': on_the_way(cur, product_id)}


def link_choices(cur, product_id):
    """Orders Luz or Michael may link a request to: this item's open orders, and its orders closed
    in the last 90 days (a delivery may have closed one before anyone linked it). Never cancelled."""
    open_ = on_the_way(cur, product_id)
    supplier_joins.query(cur, '''SELECT er.id, er.reference_number, er.expected_qty, er.expected_date, er.created_at,
                          s.name AS supplier_name
                   FROM expected_receipts er LEFT JOIN suppliers s ON s.id=fl_supplier_id(er.supplier_id)
                   WHERE er.status = 'closed' AND er.product_id = %s
                     AND COALESCE(er.updated_at, er.created_at) >= now() - interval '90 days'
                   ORDER BY COALESCE(er.updated_at, er.created_at) DESC, er.id DESC''', (product_id,))
    closed = [{'id': r['id'], 'reference_number': r['reference_number'], 'supplier_name': r['supplier_name'],
               'expected_qty': float(r['expected_qty']), 'expected_date': _iso(r['expected_date']),
               'placed_at': _iso(r['created_at']), 'closed': True} for r in cur.fetchall()]
    return open_ + closed


def on_the_way(cur, product_id):
    """Open orders for this item, any supplier, with what is still expected."""
    delivered = receive_matching.received_filter(cur)
    supplier_joins.query(cur, f'''SELECT er.id, er.reference_number, er.expected_qty, er.expected_date, er.created_at,
                           s.name AS supplier_name,
                           COALESCE((SELECT SUM(tl.quantity_lb) FROM transactions t
                                     JOIN ledger_current_transactions ct ON ct.id=t.id AND ct.effective_status='posted'
                                     JOIN ledger_current_transaction_lines tl ON tl.transaction_id=t.id
                                     WHERE {delivered}),0) AS received_qty
                    FROM expected_receipts er LEFT JOIN suppliers s ON s.id=fl_supplier_id(er.supplier_id)
                    WHERE er.status = 'open' AND er.product_id = %s
                    ORDER BY er.expected_date NULLS LAST, er.id''', (product_id,))
    out = []
    for r in cur.fetchall():
        expected, received = float(r['expected_qty']), float(r['received_qty'] or 0)
        out.append({'id': r['id'], 'reference_number': r['reference_number'], 'supplier_name': r['supplier_name'],
                    'expected_qty': expected, 'received_qty': received, 'remaining': max(expected - received, 0.0),
                    'expected_date': _iso(r['expected_date']), 'placed_at': _iso(r['created_at'])})
    return out


def products(cur):
    cur.execute('''SELECT id, name, type, uom FROM products WHERE COALESCE(active, true) AND type = ANY(%s)
                   ORDER BY lower(name), id''', (list(ITEM_TYPES),))
    return [{'id': r['id'], 'name': r['name'], 'type': r['type'], 'unit': r['uom'] or 'lb'} for r in cur.fetchall()]


# ---------------------------------------------------------------------------
# 3. Writing
# ---------------------------------------------------------------------------
def _amount(item):
    return f" ({item['qty']:g} {item['unit']})" if item['qty'] is not None else ''


def _duplicates_text(found, es=False):
    parts = []
    if found['open_requests']:
        parts.append(('Ya hay ' if es else 'Already open: ') + ', '.join(
            (f"solicitud #{r['id']}" if es else f"request #{r['id']}") + f" ({r['requested_by'] or '?'})"
            for r in found['open_requests']))
    if found['orders_on_the_way']:
        parts.append(('En camino: ' if es else 'On the way: ') + ', '.join(
            ('PO ' + o['reference_number'] if o['reference_number'] else f"#{o['id']}")
            + (f" ({o['supplier_name']})" if o['supplier_name'] else '') for o in found['orders_on_the_way']))
    return ' '.join(p + '.' for p in parts)


def create(api, cur, me, req):
    name = who(cur, me)
    if name != ENTERER:
        _fail(403, 'ARTURO_ENTERS_PURCHASE_REQUESTS',
              'Arturo enters purchase requests. Tell him what is running short.',
              'Arturo registra las solicitudes de compra. Avísale qué se está acabando.')
    key = clean(req.client_request_id, 100)
    if key:
        # Two sends of the same form at once: the second waits here, then replays the first.
        cur.execute("SELECT pg_advisory_xact_lock(hashtext('purchase_request_key'), hashtext(%s))", (key,))
        cur.execute('SELECT id, product_id FROM supply_requests WHERE client_request_id=%s', (key,))
        again = cur.fetchone()
        if again:      # the same form sent twice (double tap, retry): one request, one notice
            if again['product_id'] != req.product_id:
                _fail(409, 'REQUEST_KEY_REUSED', 'That form was already used for another item. Reload the page.',
                      'Ese formulario ya se usó para otro artículo. Recarga la página.')
            return {'request': fetch(cur, again['id']), 'replayed': True, 'notified': []}
    cur.execute('SELECT id, name, type, active FROM products WHERE id=%s', (req.product_id,))
    product = cur.fetchone()
    if not product or product['active'] is False or product['type'] not in ITEM_TYPES:
        _fail(422, 'PURCHASE_ITEM_NOT_FOUND', 'Choose an active ingredient, packaging or supply item from the list.',
              'Elige de la lista un ingrediente, empaque o suministro activo.')
    # Lock this item's open requests so two requests saved at once both see each other.
    cur.execute("SELECT pg_advisory_xact_lock(hashtext('purchase_request'), %s)", (req.product_id,))
    found = existing(cur, req.product_id)
    if (found['open_requests'] or found['orders_on_the_way']) and not req.acknowledged_existing:
        _fail(409, 'PURCHASE_REQUEST_EXISTS',
              'This item already has an open request or an order on the way. Look at it first; '
              'you can still add yours. Nothing was saved.',
              'Este artículo ya tiene una solicitud abierta o un pedido en camino. Míralo primero; '
              'aún puedes agregar la tuya. No se guardó nada.', existing=found)
    cur.execute('''INSERT INTO supply_requests(product_id, qty, note, requested_by, requested_by_actor_id, client_request_id)
                   VALUES (%s,%s,%s,%s,%s,%s) RETURNING id''',
                (req.product_id, req.qty, clean(req.note), me.get('name') or name, me['id'], key))
    request_id = cur.fetchone()['id']
    item = fetch(cur, request_id)
    extra, extra_es = _duplicates_text(found), _duplicates_text(found, es=True)
    note = f" Note: {item['note']}" if item['note'] else ''
    nota = f" Nota: {item['note']}" if item['note'] else ''
    ids = person_notices.notify(
        api, cur, to=list(ORDERERS), kind='purchase_request', source_key=f'purchase_request:{request_id}',
        subject=f"Purchase request: {item['item']}",
        body=(f"Arturo asked to buy {item['item']}{_amount(item)}.{note}"
              + (f'\n\n{extra}' if extra else '') + '\n\nIt shows "ordered" once its order is entered in Factory Ledger.'),
        subject_es=f"Solicitud de compra: {item['item']}",
        body_es=(f"Arturo pidió comprar {item['item']}{_amount(item)}.{nota}"
                 + (f'\n\n{extra_es}' if extra_es else '')
                 + '\n\nAparece como "pedido" cuando su pedido se registra en Factory Ledger.'),
        link=f'{LINK}?id={request_id}')
    return {'request': item, 'replayed': False, 'notified': list(ORDERERS) if ids else [],
            'existing': found}


def _open_for_change(cur, request_id):
    item = fetch(cur, request_id, lock=True)
    if not item:
        _fail(404, 'PURCHASE_REQUEST_NOT_FOUND', 'FL cannot find that purchase request. Refresh the list and check the request number.',
              'FL no encuentra esa solicitud de compra. Actualiza la lista y revisa el número.')
    if item['status'] in ('closed', 'cancelled'):
        _fail(409, 'PURCHASE_REQUEST_FINISHED', f"This request is already {item['status']}.",
              'Esta solicitud ya está ' + ('cerrada.' if item['status'] == 'closed' else 'cancelada.'))
    return item


def link(cur, me, request_id, order_id, note):
    if who(cur, me) not in ORDERERS:
        _fail(403, 'LUZ_OR_MICHAEL_ONLY', 'Only Luz or Michael link a request to an order.',
              'Solo Luz o Michael vinculan una solicitud a un pedido.')
    item = _open_for_change(cur, request_id)
    cur.execute('SELECT id, product_id, status FROM expected_receipts WHERE id=%s FOR SHARE', (order_id,))
    order = cur.fetchone()
    if not order or order['status'] == 'cancelled':
        # A closed order still counts: its delivery may have come in before anyone linked it.
        _fail(409, 'ORDER_CANCELLED', 'That order was cancelled or does not exist.',
              'Ese pedido se canceló o no existe.')
    if order['product_id'] != item['product_id']:
        _fail(422, 'ORDER_PRODUCT_MISMATCH', 'The order is for a different item. Select an order for the requested product.', 'El pedido es de otro artículo. Elige un pedido del producto solicitado.')
    cur.execute('''UPDATE supply_requests SET order_id=%s, linked_by_actor_id=%s, linked_at=clock_timestamp(), link_note=%s
                   WHERE id=%s''', (order_id, me['id'], clean(note), request_id))
    return fetch(cur, request_id)


def unlink(cur, me, request_id, note):
    if who(cur, me) not in ORDERERS:
        _fail(403, 'LUZ_OR_MICHAEL_ONLY', 'Only Luz or Michael undo a link.', 'Solo Luz o Michael deshacen un vínculo.')
    note = clean(note)
    if not note or len(note) < 5:
        _fail(422, 'UNLINK_REASON_REQUIRED', 'Type why the link was wrong (at least 5 characters).',
              'Escribe por qué el vínculo estaba mal (al menos 5 caracteres).')
    item = fetch(cur, request_id, lock=True)    # also once the linked order's delivery closed it
    if not item:
        _fail(404, 'PURCHASE_REQUEST_NOT_FOUND', 'FL cannot find that purchase request. Refresh the list and check the request number.',
              'FL no encuentra esa solicitud de compra. Actualiza la lista y revisa el número.')
    if item['status'] == 'cancelled':
        _fail(409, 'PURCHASE_REQUEST_FINISHED', 'This request is already cancelled.', 'Esta solicitud ya está cancelada.')
    cur.execute('SELECT order_id FROM supply_requests WHERE id=%s', (request_id,))
    if cur.fetchone()['order_id'] is None:
        _fail(409, 'NOT_LINKED', 'This request has no manual link to undo. Check its order details in Purchase requests.',
              'Esta solicitud no tiene un vínculo manual que deshacer. Revisa los datos del pedido en Solicitudes de compra.')
    cur.execute('''UPDATE supply_requests SET order_id=NULL, linked_by_actor_id=NULL, linked_at=NULL, link_note=NULL,
                          note = left(concat_ws(E'\\n', note, %s), 4000)
                   WHERE id=%s''', (f"Link to order #{item['order']['id'] if item['order'] else '?'} undone: {note}",
                                    request_id))
    return fetch(cur, request_id)


def cancel(cur, me, request_id, reason):
    name = who(cur, me)
    reason = clean(reason)
    if not reason or len(reason) < 5:
        _fail(422, 'CANCEL_REASON_REQUIRED', 'Type why the request is cancelled (at least 5 characters).',
              'Escribe por qué se cancela la solicitud (al menos 5 caracteres).')
    item = _open_for_change(cur, request_id)
    if name in ORDERERS:
        pass
    elif name == ENTERER and item['requested_by_actor_id'] == me['id'] and item['status'] == 'not_ordered':
        pass
    else:
        _fail(403, 'CANCEL_NOT_ALLOWED',
              'Luz or Michael cancel a request; Arturo cancels his own only while it is not ordered.',
              'Luz o Michael cancelan una solicitud; Arturo cancela la suya solo mientras no esté pedida.')
    cur.execute('''UPDATE supply_requests SET status='cancelled', cancelled_at=clock_timestamp(),
                          cancelled_by_actor_id=%s, cancel_reason=%s WHERE id=%s''', (me['id'], reason, request_id))
    return fetch(cur, request_id)


# ---------------------------------------------------------------------------
# 4. The 8 AM weekday reminder (scripts/notice_reminders.py)
# ---------------------------------------------------------------------------
def reminders(cur, today):
    """Every request still not ordered that was entered before today (plant time): one reminder
    each to Luz and Michael, the people told of it when it was entered. Keyed by request and date,
    so a second run the same morning adds nothing."""
    if not active(cur):
        return []
    start = datetime.combine(today, day_time(0, 0), tzinfo=permissions.PLANT_TIMEZONE)
    out = []
    for item in reversed(listing(cur, 'open')):
        if item['status'] != 'not_ordered' or datetime.fromisoformat(item['created_at']) >= start:
            continue
        since = datetime.fromisoformat(item['created_at']).astimezone(permissions.PLANT_TIMEZONE)
        day = since.strftime('%b %-d')
        way = on_the_way(cur, item['product_id']) if item['product_id'] is not None else []
        refs = ', '.join(('PO ' + o['reference_number']) if o['reference_number'] else f"#{o['id']}" for o in way)
        out.append({'to': list(ORDERERS), 'kind': 'purchase_request_reminder',
                    'source_key': f'purchase_request_reminder:{item["id"]}',
                    'subject': f"Still not ordered: {item['item']}",
                    'subject_es': f"Aún sin pedir: {item['item']}",
                    'body': (f"{item['requested_by'] or 'Arturo'} asked for {item['item']}{_amount(item)} on {day}. "
                             'No order placed after the request is in Factory Ledger yet'
                             + (f' (already on the way from before: {refs}; link it if it covers this)' if refs else '')
                             + '. This reminder repeats every weekday morning until the request shows "ordered".'),
                    'body_es': (f"{item['requested_by'] or 'Arturo'} pidió {item['item']}{_amount(item)} el {day}. "
                                'Todavía no hay en Factory Ledger un pedido hecho después de la solicitud'
                                + (f' (ya en camino de antes: {refs}; vincúlalo si la cubre)' if refs else '')
                                + '. Este recordatorio se repite cada mañana de lunes a viernes hasta que la '
                                'solicitud aparezca como "pedido".'),
                    'link': f'{LINK}?id={item["id"]}'})
    return out


# ---------------------------------------------------------------------------
# 5. Routes
# ---------------------------------------------------------------------------
class CreateRequest(BaseModel):
    product_id: int = Field(..., gt=0)
    qty: Optional[confloat(gt=0, lt=10_000_000)] = None
    note: Optional[str] = Field(None, max_length=1000)
    acknowledged_existing: bool = False
    client_request_id: Optional[str] = Field(None, min_length=8, max_length=100)
    client_source: Optional[str] = Field(None, max_length=40)


class LinkRequest(BaseModel):
    order_id: int = Field(..., gt=0)
    note: Optional[str] = Field(None, max_length=1000)


class ReasonRequest(BaseModel):
    note: str = Field(..., max_length=1000)


def _me(api, request):
    me = api._actor_identity(request)
    if me.get('id') is None:
        _fail(403, 'ACTOR_REQUIRED', 'Choose your name first.', 'Primero elige tu nombre.')
    return me


def _off():
    return {'available': False, 'message': 'Purchase requests are not switched on yet.',
            'message_es': 'Las solicitudes de compra aún no están activadas.'}


def register_routes(app, api):
    # Left out of the published API description on purpose: no GPT or connector may offer them.
    @app.get('/purchase-requests', include_in_schema=False)
    def list_purchase_requests(request: Request, show: Literal['open', 'all'] = 'open',
                               _: bool = Depends(api.verify_api_key)):
        me = _me(api, request)
        with api.get_transaction() as cur:
            if not active(cur):
                return dict(_off(), requests=[])
            name = require_seer(cur, me)
            items = listing(cur, show, limit=300 if show == 'all' else None)
            for item in items:
                if item['status'] == 'not_ordered' and item['product_id'] is not None and name in ORDERERS:
                    item['orders_on_the_way'] = link_choices(cur, item['product_id'])
            return {'available': True, 'me': name, 'show': show, 'requests': items,
                    'can_enter': name == ENTERER, 'can_order': name in ORDERERS,
                    'products': products(cur) if name == ENTERER else []}

    @app.get('/purchase-requests/check', include_in_schema=False)
    def check_purchase_request(request: Request, product_id: int = Query(..., gt=0),
                               _: bool = Depends(api.verify_api_key)):
        me = _me(api, request)
        with api.get_transaction() as cur:
            if not active(cur):
                return dict(_off(), open_requests=[], orders_on_the_way=[])
            require_seer(cur, me)
            return dict({'available': True}, **existing(cur, product_id))

    def _write(request, fn, audit=True):
        me = _me(api, request)
        with api.get_transaction() as cur:
            if not active(cur):
                _fail(409, 'PURCHASE_REQUESTS_UNAVAILABLE', 'Purchase requests are unavailable. Keep the item details and contact the office.',
                      'Las solicitudes de compra no están disponibles. Conserva los datos del artículo y avisa a la oficina.')
            require_seer(cur, me)
            result = fn(cur, me)
            item = result.get('request') if 'request' in result else result
            if audit and not result.get('replayed'):
                api._record_actor_write(cur, request, 'supply_requests', item['id'])
            return result

    @app.post('/purchase-requests', status_code=201, include_in_schema=False)
    def create_purchase_request(req: CreateRequest, request: Request, _: bool = Depends(api.verify_api_key)):
        return _write(request, lambda cur, me: create(api, cur, me, req))

    @app.post('/purchase-requests/{request_id}/link', include_in_schema=False)
    def link_purchase_request(request_id: int, req: LinkRequest, request: Request,
                              _: bool = Depends(api.verify_api_key)):
        return _write(request, lambda cur, me: {'request': link(cur, me, request_id, req.order_id, req.note)})

    @app.post('/purchase-requests/{request_id}/unlink', include_in_schema=False)
    def unlink_purchase_request(request_id: int, req: ReasonRequest, request: Request,
                                _: bool = Depends(api.verify_api_key)):
        return _write(request, lambda cur, me: {'request': unlink(cur, me, request_id, req.note)})

    @app.post('/purchase-requests/{request_id}/cancel', include_in_schema=False)
    def cancel_purchase_request(request_id: int, req: ReasonRequest, request: Request,
                                _: bool = Depends(api.verify_api_key)):
        return _write(request, lambda cur, me: {'request': cancel(cur, me, request_id, req.note)})
