"""End-of-day check of the Ready orders (migration 117; card B71, audit A7-06.2-08).

Owner decision: each day Arturo sees the Ready orders and answers "still in the ready area" or
"Shipped". The check is kept on record.

* "Ready" is the floor's Ready to ship tick on an order that is open and still has something to
  ship. Service charges never wait on the floor; only posted shipments count as shipped.
* An answer is only a record. "Shipped" never ships or closes the order: the order stays on the
  list, with a link to its Ship form, until the shipment itself is in FL.
* Answers are only added. The last one of the day counts; the earlier ones stay on record.
* Arturo answers; Michael may too. A day is the New York day on the server's clock.

Off until migration 117's marker exists.
"""
from datetime import timedelta
from typing import Literal

from fastapi import Depends, HTTPException, Request
from pydantic import BaseModel, Field

import purchase_requests

MARKER = '117_ready_order_checks'
CHECKERS = ('Arturo', 'Michael')
HISTORY_DAYS = 14

ROUTES = frozenset({('GET', '/ready-check'), ('POST', '/ready-check/{order_id}')})

# Pounds of an order line that really left: posted shipments only, because voiding one does not
# lower `quantity_shipped_lb`. Lines from before shipments were linked only have that counter.
SHIPPED_SQL = '''(CASE WHEN EXISTS (SELECT 1 FROM sales_order_shipments x WHERE x.sales_order_line_id=l.id)
    THEN (SELECT COALESCE(SUM(ABS(tl.quantity_lb)),0) FROM sales_order_shipments x
          JOIN ledger_current_transactions ct ON ct.id=x.transaction_id AND ct.effective_status='posted' AND ct.type='ship'
          JOIN ledger_current_transaction_lines tl ON tl.transaction_id=x.transaction_id AND tl.product_id=l.product_id
          WHERE x.sales_order_line_id=l.id)
    ELSE COALESCE(l.quantity_shipped_lb,0) END)'''
READY_SQL = f'''SELECT so.id, so.order_number, c.name AS customer, so.customer_po, so.requested_ship_date, f.ready_at
    FROM sales_orders so JOIN customers c ON c.id=so.customer_id
    JOIN sales_order_flags f ON f.so_number=so.order_number AND f.ready
    WHERE so.state='open' AND EXISTS (
        SELECT 1 FROM sales_order_lines l JOIN products lp ON lp.id=l.product_id
        WHERE l.sales_order_id=so.id AND l.line_status <> 'cancelled' AND NOT COALESCE(lp.is_service,false)
          AND l.quantity_lb - {SHIPPED_SQL} > 0.0001)'''


def active(cur):
    cur.execute('SELECT 1 FROM migration_markers WHERE name=%s', (MARKER,))
    return cur.fetchone() is not None


def fail(status, code, en, es):
    raise HTTPException(status, {'error_code': code, 'message': en, 'message_es': es})


def require_checker(cur, me):
    if purchase_requests.who(cur, me) not in CHECKERS:
        fail(403, 'READY_CHECK_ARTURO_MICHAEL_ONLY', 'Only Arturo or Michael check the Ready orders.',
             'Solo Arturo o Michael revisan los pedidos listos.')


def answers(cur, since, until):
    """The last answer for each order on each day, newest day first."""
    cur.execute('''SELECT DISTINCT ON (k.checked_on, k.sales_order_id) k.sales_order_id, k.checked_on, k.answer, k.checked_at,
                          a.name AS checked_by, so.order_number, c.name AS customer
                   FROM ready_order_checks k JOIN actors a ON a.id=k.checked_by_actor_id
                   JOIN sales_orders so ON so.id=k.sales_order_id JOIN customers c ON c.id=so.customer_id
                   WHERE k.checked_on BETWEEN %s AND %s
                   ORDER BY k.checked_on DESC, k.sales_order_id, k.id DESC''', (since, until))
    return [dict(r) for r in cur.fetchall()]


def _view(a):
    return {'answer': a['answer'], 'checked_by': a['checked_by'], 'checked_at': a['checked_at'].isoformat()}


def listing(cur, today):
    said = answers(cur, today - timedelta(days=HISTORY_DAYS - 1), today)
    now = {a['sales_order_id']: a for a in said if a['checked_on'] == today}
    cur.execute(READY_SQL + ' ORDER BY so.requested_ship_date NULLS LAST, so.id')
    ready = cur.fetchall()
    import ready_from_pallets                 # (it imports pallet_entry, which imports this module)
    stale = ready_from_pallets.unconfirmed_short_ids(cur)       # issue 490: "Ready, short" with no standing confirmation
    ready = [r for r in ready if r['id'] not in stale]
    # The last answer of any day: an order called Shipped keeps its Ship link until the shipment is in FL.
    cur.execute('''SELECT DISTINCT ON (sales_order_id) sales_order_id, answer, checked_on FROM ready_order_checks
                   WHERE sales_order_id=ANY(%s) ORDER BY sales_order_id, id DESC''', ([r['id'] for r in ready],))
    shipped = {r['sales_order_id']: r['checked_on'].isoformat() for r in cur.fetchall() if r['answer'] == 'shipped'}
    orders = [{'id': r['id'], 'order_number': r['order_number'], 'customer': r['customer'], 'customer_po': r['customer_po'],
               'ship_date': r['requested_ship_date'].isoformat() if r['requested_ship_date'] else None,
               'late': bool(r['requested_ship_date'] and r['requested_ship_date'] < today),
               'ready_at': r['ready_at'].isoformat() if r['ready_at'] else None,
               'said_shipped_on': shipped.get(r['id']),
               'today': _view(now[r['id']]) if r['id'] in now else None} for r in ready]
    return {'available': True, 'day': today.isoformat(), 'orders': orders,
            'to_check': sum(1 for o in orders if not o['today']),
            'history': [{'day': a['checked_on'].isoformat(), 'order_id': a['sales_order_id'], 'order_number': a['order_number'],
                         'customer': a['customer'], **_view(a)} for a in said]}


class Answer(BaseModel):
    answer: Literal['in_ready_area', 'shipped']
    client_request_id: str = Field(..., min_length=8, max_length=100)


def register_routes(app, api):
    def page(cur, today):
        # `pallet_entry`: whether pallet entry (migration 125) is on. The page links each order to the Pallets
        # page only then. Asked through `api` (pallet_entry imports this module); false on any fault.
        return {**listing(cur, today), 'pallet_entry': api.pallet_entry.entry_on(cur)}

    # Left out of the published API description on purpose: no GPT or connector may offer them.
    @app.get('/ready-check', include_in_schema=False)
    def ready_check_list(request: Request, _: bool = Depends(api.verify_api_key)):
        me = purchase_requests._me(api, request)
        with api.get_transaction() as cur:
            require_checker(cur, me)
            if not active(cur):
                return {'available': False, 'orders': [], 'history': [], 'message': 'The Ready check is not switched on yet.',
                        'message_es': 'La revisión de pedidos listos aún no está activada.'}
            return page(cur, api.get_plant_now().date())

    @app.post('/ready-check/{order_id}', status_code=201, include_in_schema=False)
    def ready_check_answer(order_id: int, req: Answer, request: Request, _: bool = Depends(api.verify_api_key)):
        me = purchase_requests._me(api, request)
        with api.get_transaction() as cur:
            require_checker(cur, me)
            if not active(cur):
                fail(409, 'READY_CHECK_UNAVAILABLE', 'The Ready check is unavailable. Nothing was recorded. Keep your answer and contact the office.',
                     'La revisión de pedidos listos no está disponible. No se registró nada. Guarda tu respuesta y avisa a la oficina.')
            # One answer at a time for an order; the same tap sent twice is one answer.
            cur.execute('SELECT id FROM sales_orders WHERE id=%s FOR UPDATE', (order_id,))
            if not cur.fetchone():
                fail(404, 'ORDER_NOT_FOUND', 'FL cannot find this order. Refresh the Ready list and check the order number.', 'FL no encuentra este pedido. Actualiza la lista de pedidos listos y revisa el número.')
            cur.execute('SELECT sales_order_id, answer, checked_by_actor_id FROM ready_order_checks WHERE client_request_id=%s',
                        (req.client_request_id,))
            before = cur.fetchone()
            if before:
                if (before['sales_order_id'], before['answer'], before['checked_by_actor_id']) != (order_id, req.answer, me['id']):
                    fail(409, 'REQUEST_ID_USED', 'This answer was already sent for something else. Refresh the page.',
                         'Esta respuesta ya se envió para otra cosa. Actualiza la página.')
                return {'replayed': True, **page(cur, api.get_plant_now().date())}
            cur.execute(READY_SQL + ' AND so.id=%s', (order_id,))
            import ready_from_pallets
            if not cur.fetchone() or ready_from_pallets.unconfirmed_short(cur, order_id):
                fail(409, 'ORDER_NOT_READY', 'This order is not waiting as Ready any more. Refresh the list. Nothing was recorded.',
                     'Este pedido ya no está en espera como Listo. Actualiza la lista. No se registró nada.')
            today = api.get_plant_now().date()
            cur.execute('''INSERT INTO ready_order_checks(sales_order_id, checked_on, answer, checked_by_actor_id, client_request_id)
                           VALUES (%s,%s,%s,%s,%s) ON CONFLICT (client_request_id) DO NOTHING RETURNING id''',
                        (order_id, today, req.answer, me['id'], req.client_request_id))
            saved = cur.fetchone()
            if not saved:
                fail(409, 'REQUEST_ID_USED', 'This answer was already sent for something else. Refresh the page.',
                     'Esta respuesta ya se envió para otra cosa. Actualiza la página.')
            api._record_actor_write(cur, request, 'ready_order_checks', saved['id'])
            return {'replayed': False, **page(cur, today)}
