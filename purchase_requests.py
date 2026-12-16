"""Purchase requests (migration 114): Arturo asks for something to be ordered.

Owner decisions (2026-12-03 to 2026-12-15), procurement plan; the part left out of
pull requests 288 (notices) and 291 (receive screen):
  - They are called "purchase requests". Floor workers tell Arturo; Arturo enters
    the request in FL (Michael, the owner, may too).
  - Luz orders routine items; Michael orders major purchases such as coconut.
    Each request names who orders it: Michael for a coconut item, Luz otherwise,
    unless Arturo picks the other one.
  - A notice goes to that person right away, at any hour (email and their FL list;
    Arturo has no email, his notices stay in his list).
  - When the item already has an open request or an order on the way, FL warns and
    shows them; Arturo can still add the request (he confirms, and FL keeps what
    it showed him).
  - Luz or Michael mark a request "ordered" with the FL order it was placed on (or,
    for an order not in FL, a typed note). It shows closed at the first delivery
    for that order received after it was ordered; the order stays open for the rest.
  - While a request is not ordered, a reminder goes to the same person every
    weekday at 8 AM New York time (`reminder_rule`, scripts/notice_reminders.py).
  - Only Arturo, Luz and Michael see the list. The server refuses everyone else,
    Miriam and shared keys included.

The table is the old Supplies `supply_requests` (migration 043), extended by 114.
Before 114's marker every route here answers "not switched on yet" and the old
Supplies routes (supplies.py) work as before; with it the old routes follow the
same rules (`old_routes_*`). No route here writes a ledger row.
"""
import json
from datetime import datetime, time
from typing import Literal, Optional

from fastapi import Depends, HTTPException, Request
from pydantic import BaseModel, Field

import permissions
import person_notices
import receive_matching

MARKER = '114_purchase_requests'
MIN_NOTE = 5
VIEWERS = ('Arturo', 'Luz', 'Michael')
ENTERERS = ('Arturo', 'Michael')
ORDERERS = ('Luz', 'Michael')
MAJOR_WORDS = ('coconut',)          # "major purchases such as coconut": Michael orders these by default
PAGE = 'purchase-requests.html'

ROUTES = frozenset({
    ('GET', '/purchase-requests'),
    ('POST', '/purchase-requests'),
    ('POST', '/purchase-requests/{request_id}/ordered'),
    ('POST', '/purchase-requests/{request_id}/cancel'),
})


def active(cur):
    cur.execute('SELECT 1 FROM migration_markers WHERE name=%s', (MARKER,))
    return cur.fetchone() is not None


def _fail(status, code, en, es, **extra):
    raise HTTPException(status, {'error_code': code, 'message': en, 'message_es': es, **extra})


def clean(text):
    return ' '.join(str(text or '').split()) or None


def _off():
    return {'available': False, 'message': 'Purchase requests are not switched on yet.',
            'message_es': 'Las solicitudes de compra aún no están activadas.'}


# ---------------------------------------------------------------------------
# 1. Who may do what (server side; the screen only mirrors it)
# ---------------------------------------------------------------------------
def person(api, cur, request):
    """The name button behind this request, or None (Miriam, a shared key, nobody)."""
    identity = api._actor_identity(request)
    return person_notices.name_of(cur, identity.get('id')), identity


def require_viewer(api, cur, request):
    name, identity = person(api, cur, request)
    if name not in VIEWERS:
        _fail(403, 'PURCHASE_REQUESTS_NAMED_ONLY', 'Only Arturo, Luz and Michael see purchase requests.',
              'Solo Arturo, Luz y Michael ven las solicitudes de compra.')
    return name, identity


# ---------------------------------------------------------------------------
# 2. Reading the list
# ---------------------------------------------------------------------------
SELECT_SQL = """
    SELECT sr.*, p.name AS product_name, p.uom,
           ra.name AS requested_by_name, oa.name AS ordered_by_name, ca.name AS cancelled_by_name,
           er.reference_number AS order_reference, er.status AS order_status, er.expected_date AS order_expected_date
    FROM supply_requests sr
    LEFT JOIN products p ON p.id = sr.product_id
    LEFT JOIN actors ra ON ra.id = sr.requested_by_actor_id
    LEFT JOIN actors oa ON oa.id = sr.ordered_by_actor_id
    LEFT JOIN actors ca ON ca.id = sr.cancelled_by_actor_id
    LEFT JOIN expected_receipts er ON er.id = sr.expected_receipt_id
"""


def first_delivery(cur, row):
    """The first live delivery for the request's order received after it was ordered (voided
    deliveries and undone late links do not count), or None."""
    if row['status'] != 'ordered' or row['expected_receipt_id'] is None:
        return None
    cur.execute(f'''SELECT t.id, t.receipt_number, t.created_at FROM transactions t
                    JOIN ledger_current_transactions ct ON ct.id = t.id AND ct.effective_status = 'posted'
                    WHERE t.type = 'receive' AND t.created_at >= %(at)s
                      AND {receive_matching.received_filter(cur, er='%(er)s')}
                    ORDER BY t.created_at, t.id LIMIT 1''', {'at': row['ordered_at'], 'er': row['expected_receipt_id']})
    return cur.fetchone()


def _iso(value):
    return value.isoformat() if value is not None else None


def serialize(cur, row):
    delivery = first_delivery(cur, row)
    state = 'closed' if delivery else row['status']
    return {
        'id': row['id'], 'product_id': row['product_id'], 'item_text': row['item_text'],
        'display_name': row['product_name'] if row['product_id'] is not None else row['item_text'],
        'unit': (row.get('uom') or 'lb') if row['product_id'] is not None else None,
        'qty': float(row['qty']) if row['qty'] is not None else None, 'note': row['note'],
        'requested_by': row.get('requested_by_name') or row['requested_by'],
        'orderer': row.get('orderer'), 'status': row['status'], 'state': state,
        'created_at': _iso(row['created_at']),
        'ordered_at': _iso(row.get('ordered_at')), 'ordered_by': row.get('ordered_by_name'),
        'ordered_note': row.get('ordered_note'),
        'order': ({'id': row['expected_receipt_id'], 'reference': row.get('order_reference'),
                   'status': row.get('order_status'), 'expected_date': _iso(row.get('order_expected_date'))}
                  if row.get('expected_receipt_id') else None),
        'closed_at': _iso(delivery['created_at']) if delivery else None,
        'closed_by_receipt': delivery['receipt_number'] if delivery else None,
        'cancelled_at': _iso(row.get('cancelled_at')), 'cancelled_by': row.get('cancelled_by_name'),
        'cancel_reason': row.get('cancel_reason'),
        'duplicate_ack': row.get('duplicate_ack'),
    }


def fetch(cur, request_id, lock=False):
    cur.execute(SELECT_SQL + ' WHERE sr.id = %s' + (' FOR UPDATE OF sr' if lock else ''), (request_id,))
    return cur.fetchone()


def listing(cur, show='current'):
    """'current': not ordered, or ordered and not yet delivered. 'all': everything, newest first."""
    cur.execute(SELECT_SQL + " WHERE (%s = 'all' OR sr.status IN ('open', 'ordered'))"
                " ORDER BY sr.created_at DESC, sr.id DESC LIMIT 500", (show,))
    items = [serialize(cur, r) for r in cur.fetchall()]
    if show != 'all':
        items = [i for i in items if i['state'] in ('open', 'ordered')]
    return items


# ---------------------------------------------------------------------------
# 3. Entering a request
# ---------------------------------------------------------------------------
class CreateRequest(BaseModel):
    product_id: Optional[int] = Field(None, gt=0)
    item_text: Optional[str] = Field(None, max_length=200)
    qty: Optional[float] = Field(None, gt=0, allow_inf_nan=False)
    note: Optional[str] = Field(None, max_length=2000)
    orderer: Optional[Literal['Luz', 'Michael']] = None
    confirm_duplicate: bool = False

    class Config:
        extra = 'forbid'


def default_orderer(product_name):
    """Michael for major purchases such as coconut, Luz for routine items."""
    text = (product_name or '').lower()
    return 'Michael' if any(word in text for word in MAJOR_WORDS) else 'Luz'


def already_on_the_way(cur, product_id, item_text):
    """What FL shows before a second request for the same item: open or ordered requests
    (not yet delivered) and orders on the way (open expected receipts)."""
    if product_id is not None:
        cur.execute(SELECT_SQL + " WHERE sr.product_id = %s AND sr.status IN ('open', 'ordered')"
                    " ORDER BY sr.created_at, sr.id", (product_id,))
    else:
        cur.execute(SELECT_SQL + " WHERE sr.product_id IS NULL AND lower(sr.item_text) = lower(%s)"
                    " AND sr.status IN ('open', 'ordered') ORDER BY sr.created_at, sr.id", (item_text,))
    requests = [r for r in (serialize(cur, row) for row in cur.fetchall()) if r['state'] in ('open', 'ordered')]
    orders = already_on_the_way_orders(cur, product_id) if product_id is not None else []
    return requests, orders


def already_on_the_way_orders(cur, product_id):
    """Open expected receipts (orders on the way) of this item, with what has arrived so far."""
    cur.execute(f'''SELECT er.id, er.reference_number, er.expected_date, er.expected_qty, s.name AS supplier,
                               COALESCE((SELECT SUM(tl.quantity_lb) FROM transactions t
                                         JOIN ledger_current_transactions ct ON ct.id=t.id AND ct.effective_status='posted'
                                         JOIN ledger_current_transaction_lines tl ON tl.transaction_id=t.id
                                         WHERE {receive_matching.received_filter(cur)}), 0) AS received_qty
                        FROM expected_receipts er LEFT JOIN suppliers s ON s.id = er.supplier_id
                        WHERE er.product_id = %s AND er.status = 'open' ORDER BY er.expected_date NULLS LAST, er.id''',
                    (product_id,))
    return [{'id': o['id'], 'reference': o['reference_number'], 'supplier': o['supplier'],
             'expected_date': _iso(o['expected_date']),
             'expected_qty': float(o['expected_qty']) if o['expected_qty'] is not None else None,
             'received_qty': float(o['received_qty'] or 0)} for o in cur.fetchall()]


BUYABLE_TYPES = ('ingredient', 'packaging', 'consumable')


def products(cur):
    """Items Arturo can pick when he enters a request; anything else is typed as 'Not listed'."""
    cur.execute("SELECT id, name, uom, type FROM products WHERE COALESCE(active, true)"
                " AND type IN %s ORDER BY lower(name), id", (BUYABLE_TYPES,))
    return [{'id': r['id'], 'name': r['name'], 'unit': r['uom'] or 'lb', 'type': r['type']} for r in cur.fetchall()]


def create(api, cur, name, identity, body):
    if name not in ENTERERS:
        _fail(403, 'ARTURO_ENTERS_PURCHASE_REQUESTS', 'Arturo enters purchase requests. Tell him what is needed.',
              'Arturo registra las solicitudes de compra. Dile lo que se necesita.')
    item_text = clean(body.item_text)
    if (body.product_id is None) == (item_text is None):
        _fail(422, 'PURCHASE_REQUEST_ITEM_REQUIRED', 'Pick one item from the list, or type an item that is not listed.',
              'Elige un artículo de la lista, o escribe uno que no está en la lista.')
    product_name = None
    if body.product_id is not None:
        cur.execute('SELECT id, name, active FROM products WHERE id = %s', (body.product_id,))
        product = cur.fetchone()
        if not product or product['active'] is False:
            _fail(404, 'PRODUCT_NOT_FOUND', 'That item is not in the list.', 'Ese artículo no está en la lista.')
        product_name = product['name']
    orderer = body.orderer or default_orderer(product_name or item_text)
    # Two requests for the same item entered at the same moment must both see each other.
    cur.execute('SELECT pg_advisory_xact_lock(hashtext(%s))',
                (f'purchase_request:{body.product_id}' if body.product_id else f'purchase_request:{item_text.lower()}',))
    requests, orders = already_on_the_way(cur, body.product_id, item_text)
    if (requests or orders) and not body.confirm_duplicate:
        _fail(409, 'PURCHASE_REQUEST_ALREADY_ON_THE_WAY',
              'This item already has an open request or an order on the way (shown below). Add yours anyway?',
              'Este artículo ya tiene una solicitud abierta o un pedido en camino (abajo). ¿Agregar la tuya de todos modos?',
              requests=requests, orders=orders)
    ack = json.dumps({'requests': [r['id'] for r in requests], 'orders': [o['id'] for o in orders]}) \
        if (requests or orders) else None
    cur.execute('''INSERT INTO supply_requests (product_id, item_text, qty, note, requested_by, requested_by_actor_id,
                                                orderer, duplicate_ack)
                   VALUES (%s, %s, %s, %s, %s, %s, %s, %s) RETURNING id''',
                (body.product_id, item_text, body.qty, clean(body.note), name, identity['id'], orderer, ack))
    new_id = cur.fetchone()['id']
    row = fetch(cur, new_id)
    item = serialize(cur, row)
    what = item['display_name']
    qty = f"{item['qty']:g} {item['unit'] or ''}".strip() if item['qty'] is not None else 'quantity not given'
    note = f"\nNote: {item['note']}" if item['note'] else ''
    seen = ('\nFL showed an open request or an order on the way for this item; '
            f'{name} added this one anyway.') if ack else ''
    seen_es = ('\nFL mostró una solicitud abierta o un pedido en camino para este artículo; '
               f'{name} agregó esta de todos modos.') if ack else ''
    person_notices.notify(
        api, cur, to=[orderer], kind='purchase_request', source_key=f'purchase_request:{new_id}',
        subject=f'Purchase request: {what}',
        body=f'{name} asked for {what} ({qty}). You order it: please place the order and mark the request '
             f'ordered in FL.{note}{seen}',
        subject_es=f'Solicitud de compra: {what}',
        body_es=f'{name} pidió {what} ({qty}). Tú lo pides: haz el pedido y marca la solicitud como pedida en FL.'
                f'{note}{seen_es}',
        link=f'{PAGE}#request-{new_id}')
    return {'purchase_request': item, 'message': f'Purchase request #{new_id} sent to {orderer}.',
            'message_es': f'Solicitud de compra #{new_id} enviada a {orderer}.'}


# ---------------------------------------------------------------------------
# 4. Ordered, cancelled
# ---------------------------------------------------------------------------
class OrderedRequest(BaseModel):
    expected_receipt_id: Optional[int] = Field(None, gt=0)
    note: Optional[str] = Field(None, max_length=2000)

    class Config:
        extra = 'forbid'


class CancelRequest(BaseModel):
    reason: str = Field(..., max_length=2000)

    class Config:
        extra = 'forbid'


def _require_orderer(name):
    if name not in ORDERERS:
        _fail(403, 'LUZ_OR_MICHAEL_ONLY', 'Only Luz or Michael mark purchase requests ordered or cancel them.',
              'Solo Luz o Michael marcan solicitudes de compra como pedidas o las cancelan.')


def _locked(cur, request_id):
    row = fetch(cur, request_id, lock=True)
    if not row:
        _fail(404, 'PURCHASE_REQUEST_NOT_FOUND', 'That purchase request does not exist.',
              'Esa solicitud de compra no existe.')
    return row


def mark_ordered(cur, name, identity, request_id, body):
    _require_orderer(name)
    row = _locked(cur, request_id)
    if row['status'] != 'open':
        _fail(409, 'PURCHASE_REQUEST_NOT_OPEN', f'This request is already {row["status"]}. Nothing was changed.',
              f'Esta solicitud ya está {row["status"]}. No se cambió nada.', request_status=row['status'])
    note = clean(body.note)
    if body.expected_receipt_id is not None:
        cur.execute('SELECT id, product_id, status FROM expected_receipts WHERE id = %s FOR SHARE',
                    (body.expected_receipt_id,))
        order = cur.fetchone()
        if not order:
            _fail(404, 'EXPECTED_RECEIPT_NOT_FOUND', 'That order does not exist.', 'Ese pedido no existe.')
        if row['product_id'] is None or order['product_id'] != row['product_id']:
            _fail(422, 'ORDER_FOR_ANOTHER_ITEM', 'That order is for another item. Nothing was changed.',
                  'Ese pedido es de otro artículo. No se cambió nada.')
        if order['status'] != 'open':
            _fail(409, 'EXPECTED_RECEIPT_NOT_OPEN', 'That order is not open. Pick an open order. Nothing was changed.',
                  'Ese pedido no está abierto. Elige un pedido abierto. No se cambió nada.')
    elif not note or len(note) < MIN_NOTE:
        _fail(422, 'ORDER_OR_NOTE_REQUIRED',
              f'Pick the order in FL, or type where it was ordered (at least {MIN_NOTE} characters). Nothing was changed.',
              f'Elige el pedido en FL, o escribe dónde se pidió (al menos {MIN_NOTE} caracteres). No se cambió nada.')
    cur.execute('''UPDATE supply_requests SET status = 'ordered', ordered_at = clock_timestamp(),
                          ordered_by_actor_id = %s, expected_receipt_id = %s, ordered_note = %s
                   WHERE id = %s''', (identity['id'], body.expected_receipt_id, note, request_id))
    return {'purchase_request': serialize(cur, fetch(cur, request_id)),
            'message': f'Purchase request #{request_id} marked ordered.',
            'message_es': f'Solicitud de compra #{request_id} marcada como pedida.'}


def cancel(cur, name, identity, request_id, body):
    _require_orderer(name)
    row = _locked(cur, request_id)
    if row['status'] not in ('open', 'ordered') or first_delivery(cur, row):
        _fail(409, 'PURCHASE_REQUEST_NOT_OPEN', 'This request is already closed. Nothing was changed.',
              'Esta solicitud ya está cerrada. No se cambió nada.', request_status=row['status'])
    reason = clean(body.reason)
    if not reason or len(reason) < MIN_NOTE:
        _fail(422, 'CANCEL_REASON_REQUIRED', f'Type why it is cancelled (at least {MIN_NOTE} characters).',
              f'Escribe por qué se cancela (al menos {MIN_NOTE} caracteres).')
    cur.execute('''UPDATE supply_requests SET status = 'cancelled', cancelled_at = clock_timestamp(),
                          cancelled_by_actor_id = %s, cancel_reason = %s WHERE id = %s''',
                (identity['id'], reason, request_id))
    return {'purchase_request': serialize(cur, fetch(cur, request_id)),
            'message': f'Purchase request #{request_id} cancelled.',
            'message_es': f'Solicitud de compra #{request_id} cancelada.'}


# ---------------------------------------------------------------------------
# 5. 8 AM reminder (scripts/notice_reminders.py)
# ---------------------------------------------------------------------------
def reminder_rule(cur, today):
    """Every request still not ordered that was entered before today (New York): a reminder to
    the person who orders it. One per request per day (run_reminders adds the date)."""
    cur.execute("SELECT 1 FROM migration_markers WHERE name=%s", (MARKER,))
    if not cur.fetchone():
        return []
    start = datetime.combine(today, time(0), tzinfo=permissions.PLANT_TIMEZONE)
    cur.execute(SELECT_SQL + " WHERE sr.status = 'open' AND sr.orderer IS NOT NULL AND sr.created_at < %s"
                " ORDER BY sr.created_at, sr.id", (start,))
    out = []
    for row in cur.fetchall():
        item = serialize(cur, row)
        made = row['created_at'].astimezone(permissions.PLANT_TIMEZONE).strftime('%b %-d')
        out.append({'to': [row['orderer']], 'kind': 'purchase_request_reminder',
                    'source_key': f'purchase_request_reminder:{row["id"]}',
                    'subject': f'Reminder: purchase request not ordered yet: {item["display_name"]}',
                    'body': f'{item["requested_by"]} asked for {item["display_name"]} on {made}. It is not marked '
                            f'ordered yet. Please order it and mark it ordered in FL.',
                    'subject_es': f'Recordatorio: solicitud de compra aún no pedida: {item["display_name"]}',
                    'body_es': f'{item["requested_by"]} pidió {item["display_name"]} el {made}. Aún no está '
                               f'marcada como pedida. Pídela y márcala como pedida en FL.',
                    'link': f'{PAGE}#request-{row["id"]}'})
    return out


RULE = ('purchase_requests', reminder_rule)


# ---------------------------------------------------------------------------
# 6. The old Supplies routes once 114 is on (supplies.py calls these)
# ---------------------------------------------------------------------------
def old_routes_read(api, cur, request):
    """GET /supply-requests: once 114 is on, only Arturo, Luz and Michael get the rows (True);
    anyone else (Miriam, the home page's shared key) gets an empty list (False), never a row."""
    if not active(cur):
        return True
    name, _identity = person(api, cur, request)
    return name in VIEWERS


def old_routes_write(cur):
    """POST and PATCH /supply-requests: refused once 114 is on (the purchase request page does it)."""
    if active(cur):
        _fail(409, 'USE_PURCHASE_REQUESTS', 'Requests now go through the Purchase requests page. Nothing was changed.',
              'Las solicitudes ahora van por la página Solicitudes de compra. No se cambió nada.')


# ---------------------------------------------------------------------------
# 7. Routes
# ---------------------------------------------------------------------------
def register_routes(app, api):
    @app.get('/purchase-requests')
    def list_purchase_requests(request: Request, show: Literal['current', 'all'] = 'current',
                               _: bool = Depends(api.verify_api_key)):
        with api.get_transaction() as cur:
            if not active(cur):
                return dict(_off(), purchase_requests=[])
            name, _identity = require_viewer(api, cur, request)
            items = listing(cur, show)
            if name in ORDERERS:
                for item in items:
                    if item['state'] == 'open' and item['product_id'] is not None:
                        item['open_orders'] = already_on_the_way_orders(cur, item['product_id'])
            return {'available': True, 'purchase_requests': items, 'me': name,
                    'can_enter': name in ENTERERS, 'can_order': name in ORDERERS,
                    'products': products(cur) if name in ENTERERS else []}

    def _write(request, fn):
        with api.get_transaction() as cur:
            if not active(cur):
                _fail(409, 'PURCHASE_REQUESTS_UNAVAILABLE', 'Purchase requests are not switched on yet.',
                      'Las solicitudes de compra aún no están activadas.')
            name, identity = require_viewer(api, cur, request)
            result = fn(cur, name, identity)
            api._record_actor_write(cur, request, 'supply_requests', result['purchase_request']['id'])
            return result

    @app.post('/purchase-requests', status_code=201)
    def create_purchase_request(req: CreateRequest, request: Request, _: bool = Depends(api.verify_api_key)):
        return _write(request, lambda cur, name, identity: create(api, cur, name, identity, req))

    @app.post('/purchase-requests/{request_id}/ordered')
    def mark_purchase_request_ordered(request_id: int, req: OrderedRequest, request: Request,
                                      _: bool = Depends(api.verify_api_key)):
        return _write(request, lambda cur, name, identity: mark_ordered(cur, name, identity, request_id, req))

    @app.post('/purchase-requests/{request_id}/cancel')
    def cancel_purchase_request(request_id: int, req: CancelRequest, request: Request,
                                _: bool = Depends(api.verify_api_key)):
        return _write(request, lambda cur, name, identity: cancel(cur, name, identity, request_id, req))
