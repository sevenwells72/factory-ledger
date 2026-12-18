"""Notices about sales orders (build queue 1: B72 and the first part of B66; no database change).

Michael, 2026-12-16 (build queue, number 1):
* Luz is told on every recorded Shipped, with what really went out, for invoicing.
* Luz is told when an order is ticked Ready to ship.
* Arturo is told when a Ready order is changed or cancelled.
* Luz is reminded about an order still Ready after 3 working days. The rule runs with the
  other daily reminders (scripts/notice_reminders.py), weekdays at 8 AM New York (Railway job `notice-reminders`).

Card B66, the last part (audit lines A6-05.3-04 and A8-05.3-01): Luz is told when an open order
cannot be filled in full by its date wanted, so that she decides (`short_by_date_reminders`, the
same weekday job; no database change).

Every notice goes through `person_notices.notify`, so it is recorded with the save, never gets
in the way of it, and is off until migration 109's marker exists. `watch` compares the order
before and after a save instead of trusting what the request asked for; order tickets and the
direct order routes both use it. Prices are never written in a notice.

"Ready" here is the floor's Ready to ship tick (`sales_order_flags.ready`) on an order that is
open and still has something to ship. Many old orders keep the tick after shipping: they are
not Ready any more.
"""
from contextlib import contextmanager
from datetime import timedelta
from decimal import Decimal, ROUND_HALF_UP
import hashlib
import json
import logging
import re
from urllib.parse import quote
import uuid

import permissions
import person_notices
import stock_check

logger = logging.getLogger(__name__)
READY_REMINDER_WORKING_DAYS = 3
MAX_LISTED = 25
# Short by its date: a shortage picture Luz was told about for an order is not told again for this
# many days. After that the same picture may be sent once more, so a shortage that lasts is not forgotten.
SHORT_REPEAT_DAYS = 14
SHORT_BODY_LIMIT = 8000             # the notices table's limit for a text (migration 109)
SHORT_TOLD = 'order_short_told'     # person_notices.HIDDEN_KINDS: a record, not a notice to read

# Pounds of an order line that really left: posted shipments only, because voiding one does not
# lower `quantity_shipped_lb`. Lines from before shipments were linked only have that counter.
SHIPPED_SQL = '''(CASE WHEN EXISTS (SELECT 1 FROM sales_order_shipments x WHERE x.sales_order_line_id=l.id)
    THEN (SELECT COALESCE(SUM(ABS(tl.quantity_lb)),0) FROM sales_order_shipments x
          JOIN ledger_current_transactions ct ON ct.id=x.transaction_id AND ct.effective_status='posted' AND ct.type='ship'
          JOIN ledger_current_transaction_lines tl ON tl.transaction_id=x.transaction_id AND tl.product_id=l.product_id
          WHERE x.sales_order_line_id=l.id)
    ELSE COALESCE(l.quantity_shipped_lb,0) END)'''
# A line that still has something to ship. Service charges (pallets, freight) never wait on the floor.
WAITING_SQL = f'''EXISTS (SELECT 1 FROM sales_order_lines l JOIN products lp ON lp.id=l.product_id
                          WHERE l.sales_order_id=so.id AND l.line_status <> 'cancelled'
                            AND NOT COALESCE(lp.is_service,false)
                            AND l.quantity_lb - {SHIPPED_SQL} > 0.0001)'''

_STATUS_WORDS = {
    'open': ('open', 'abierto'), 'closed': ('closed', 'cerrado'), 'new': ('new', 'nuevo'),
    'confirmed': ('confirmed', 'confirmado'), 'in_production': ('in production', 'en producción'),
    'ready': ('ready', 'listo'), 'partial_ship': ('partly shipped', 'enviado en parte'),
    'shipped': ('shipped', 'enviado'), 'invoiced': ('invoiced', 'facturado'), 'cancelled': ('cancelled', 'cancelado'),
    'pending': ('pending', 'pendiente'), 'partial': ('partly shipped', 'enviado en parte'),
    'fulfilled': ('fulfilled', 'completado'),
}


def status_words(status, line=False):
    """(English, Spanish) for the state or status of an order, or of one of its lines, inside a sentence."""
    en, es = _STATUS_WORDS.get(status, (str(status).replace('_', ' '),) * 2)
    return en, re.sub(r'ado\b', 'ada', es) if line else es



def _number(value):
    return f'{float(value or 0):,.2f}'.rstrip('0').rstrip('.')


def _amount(pounds, case_lb):
    """('1,250 lb (50 cases)', '1,250 lb (50 cajas)'); cases only when they come out whole."""
    en = es = f'{_number(pounds)} lb'
    if case_lb and Decimal(str(case_lb)) > 0:
        cases = Decimal(str(pounds or 0)) / Decimal(str(case_lb))
        if cases > 0 and abs(cases - round(cases)) < Decimal('0.001'):
            n = int(round(cases))
            en += f" ({n:,} {'case' if n == 1 else 'cases'})"
            es += f" ({n:,} {'caja' if n == 1 else 'cajas'})"
    return en, es


def _line_text(line):
    if line['is_service'] or line['ordered_unit'] == 'each':
        quantity = _number(line['ordered_quantity'] if line['ordered_quantity'] is not None else line['quantity_lb'])
        return quantity, quantity
    return _amount(line['quantity_lb'], line['case_size_lb'])


def _label(order):
    po = f", PO {order['customer_po']}" if order.get('customer_po') else ''
    return f"{order['order_number']} ({order['customer']}{po})"


def order_link(order_id):
    """The order's own page (dashboard.js opens `searchRecord`)."""
    return 'index.html?searchRecord=' + quote(json.dumps({'type': 'order', 'id': order_id}, separators=(',', ':')))


def snapshot(cur, order_id):
    """The order as the floor sees it, or None. Read in the caller's transaction."""
    cur.execute(f'''SELECT so.id, so.order_number, so.state, so.state_reason, c.name AS customer, so.customer_po,
                           so.requested_ship_date, so.notes, so.notes_es,
                           COALESCE(f.ready,false) AS ready, f.ready_at, {WAITING_SQL} AS waiting
                    FROM sales_orders so JOIN customers c ON c.id=so.customer_id
                    LEFT JOIN sales_order_flags f ON f.so_number=so.order_number
                    WHERE so.id=%s''', (order_id,))
    row = cur.fetchone()
    if not row:
        return None
    order = dict(row)
    cur.execute('''SELECT l.id, p.name, l.quantity_lb, l.ordered_quantity, l.ordered_unit,
                          l.unit_price, l.line_status, COALESCE(l.ordered_case_weight_lb,p.case_size_lb) AS case_size_lb, COALESCE(p.is_service,false) AS is_service
                   FROM sales_order_lines l JOIN products p ON p.id=l.product_id
                   WHERE l.sales_order_id=%s ORDER BY l.id''', (order['id'],))
    order['lines'] = {r['id']: dict(r) for r in cur.fetchall()}
    return order


def is_ready(order):
    return bool(order and order['ready'] and order['state'] == 'open' and order['waiting'])


def changes(before, after):
    """What is different for the person who pulls or loads the order: [(English, Spanish), ...]."""
    out = []
    if before['customer'] != after['customer']:
        out.append((f"Customer: {before['customer']} → {after['customer']}",
                    f"Cliente: {before['customer']} → {after['customer']}"))
    if before['requested_ship_date'] != after['requested_ship_date']:
        old, new = before['requested_ship_date'], after['requested_ship_date']
        out.append((f"Date wanted: {old or 'none'} → {new or 'none'}",
                    f"Fecha pedida: {old or 'ninguna'} → {new or 'ninguna'}"))
    if (before['customer_po'] or '') != (after['customer_po'] or ''):
        out.append((f"PO: {before['customer_po'] or 'none'} → {after['customer_po'] or 'none'}",
                    f"PO: {before['customer_po'] or 'ninguno'} → {after['customer_po'] or 'ninguno'}"))
    if (before['notes'] or '', before['notes_es'] or '') != (after['notes'] or '', after['notes_es'] or ''):
        out.append(('The order notes changed.', 'Cambiaron las notas del pedido.'))
    for line_id, new in after['lines'].items():
        old = before['lines'].get(line_id)
        en, es = _line_text(new)
        if old is None:
            out.append((f"Added: {new['name']}, {en}", f"Agregado: {new['name']}, {es}"))
        elif old['line_status'] != 'cancelled' and new['line_status'] == 'cancelled':
            en, es = _line_text(old)
            out.append((f"Cancelled: {new['name']}, {en}", f"Cancelado: {new['name']}, {es}"))
        elif _line_text(old) != (en, es):
            was_en, was_es = _line_text(old)
            out.append((f"{new['name']}: {was_en} → {en}", f"{new['name']}: {was_es} → {es}"))
        elif old['unit_price'] != new['unit_price']:
            out.append((f"{new['name']}: the price changed, the quantity did not",
                        f"{new['name']}: cambió el precio, la cantidad no"))
    return out


def _who(request, api):
    return api.actor_name(request) or 'Factory Ledger'


def _notify_difference(api, cur, request, before, after, key):
    who, label = _who(request, api), _label(after)
    link = order_link(after['id'])
    # A fresh tick has a new moment: taken off by someone else and ticked again by this save counts.
    if is_ready(after) and after['ready_at'] != (before['ready_at'] if before['ready'] else None):
        lines = [(line['name'], *_line_text(line)) for line in after['lines'].values()
                 if line['line_status'] != 'cancelled']
        wanted = after['requested_ship_date']
        person_notices.notify(
            api, cur, to=['Luz'], kind='order_ready', source_key=f"order_ready:{after['id']}:{after['ready_at'].isoformat()}",
            subject=f"Ready to ship: {after['customer']}, {after['order_number']}",
            subject_es=f"Listo para enviar: {after['customer']}, {after['order_number']}",
            body=(f"{who} marked order {label} Ready to ship. Date wanted: {wanted or 'none'}.\n"
                  + '\n'.join(f'- {name}: {en}' for name, en, _ in lines)),
            body_es=(f"{who} marcó el pedido {label} como listo para enviar. Fecha pedida: {wanted or 'ninguna'}.\n"
                     + '\n'.join(f'- {name}: {es}' for name, _, es in lines)),
            link=link)      # keyed by the moment of the tick: two saves at once tell her once
    # The tick as it is after the save: the save holds the order row by then, so a tick saved a moment
    # before this one counts too. Off now: it was not Ready, or this save took the tick off.
    if not after['ready'] or before['state'] != 'open' or not (before['waiting'] or after['waiting']):
        return
    if after['state'] == 'cancelled':
        person_notices.notify(
            api, cur, to=['Arturo'], kind='ready_order_cancelled', source_key=f"ready_order_cancelled:{after['id']}:{key}",
            subject=f"Cancelled, do not load: {after['customer']}, {after['order_number']}",
            subject_es=f"Cancelado, no lo cargues: {after['customer']}, {after['order_number']}",
            body=f"{who} cancelled order {label}. It was marked Ready to ship. Do not load it.",
            body_es=f"{who} canceló el pedido {label}. Estaba marcado listo para enviar. No lo cargues.",
            link=link)
        return
    if after['state'] == 'closed':
        person_notices.notify(
            api, cur, to=['Arturo'], kind='ready_order_closed', source_key=f"ready_order_closed:{after['id']}:{key}",
            subject=f"Closed with product still to ship: {after['customer']}, {after['order_number']}",
            subject_es=f"Cerrado con producto sin enviar: {after['customer']}, {after['order_number']}",
            body=(f"{who} closed order {label}. It was marked Ready to ship and part of it was not recorded as shipped. "
                  'Ask before loading it.'),
            body_es=(f"{who} cerró el pedido {label}. Estaba marcado listo para enviar y una parte no está registrada "
                     'como enviada. Pregunta antes de cargarlo.'),
            link=link)
        return
    changed = changes(before, after)
    if changed:
        person_notices.notify(
            api, cur, to=['Arturo'], kind='ready_order_changed', source_key=f"ready_order_changed:{after['id']}:{key}",
            subject=f"Changed after Ready: {after['customer']}, {after['order_number']}",
            subject_es=f"Cambió después de estar listo: {after['customer']}, {after['order_number']}",
            body=(f"{who} changed order {label}, which is marked Ready to ship. Check the pallets before loading.\n"
                  + '\n'.join(f'- {en}' for en, _ in changed)),
            body_es=(f"{who} cambió el pedido {label}, que está marcado listo para enviar. Revisa las tarimas antes de cargar.\n"
                     + '\n'.join(f'- {es}' for _, es in changed)),
            link=link)


def _safely(cur, what, work):
    """Run `work` in a savepoint: a notice that cannot be prepared never stops the save."""
    try:
        cur.execute('SAVEPOINT order_notice_sp')
    except Exception:
        logger.exception('ORDER_NOTICE_FAILED %s (save preserved)', what)
        return None
    try:
        result = work()
        cur.execute('RELEASE SAVEPOINT order_notice_sp')
        return result
    except Exception:
        logger.exception('ORDER_NOTICE_FAILED %s (save preserved)', what)
        try:
            cur.execute('ROLLBACK TO SAVEPOINT order_notice_sp')
            cur.execute('RELEASE SAVEPOINT order_notice_sp')
        except Exception:
            logger.exception('ORDER_NOTICE_FAILED could not restore the savepoint (%s)', what)
        return None


@contextmanager
def watch(api, cur, request, *, order_id=None, order_number=None, ticket_id=None, saves=True):
    """Compare the order before and after the save inside this block and tell Luz or Arturo.

    Only around a real save: `saves=False` (a preview) tells nobody, also when someone else saves
    the order meanwhile. An error in the block passes through and no notice is made."""
    if not saves:
        yield
        return
    def read():
        if not person_notices.active(cur):
            return None
        # No lock here: the save takes its own locks in its own order (a cancel as duplicate locks two
        # orders). What another save changed in between is caught by reading the order again after.
        cur.execute(f"SELECT id FROM sales_orders WHERE {'id' if order_id is not None else 'order_number'}=%s",
                    (order_id if order_id is not None else order_number,))
        row = cur.fetchone()
        return snapshot(cur, row['id']) if row else None

    before = _safely(cur, 'before', read)
    yield
    if before is None:
        return
    key = f'ticket-{ticket_id}' if ticket_id is not None else uuid.uuid4().hex

    def compare():
        after = snapshot(cur, before['id'])
        if after:
            _notify_difference(api, cur, request, before, after, key)
    _safely(cur, f"after {before['order_number']}", compare)


def shipped(api, cur, *, shipment_id, receipt, who, service_line_ids=()):
    """Tell Luz what one recorded shipment really took out, for invoicing, with the
    service charges (pallets, freight) finished by the same save."""
    def work():
        if not person_notices.active(cur):
            return []
        cur.execute('''SELECT s.id, s.shipped_at, s.bol_reference, c.name AS customer, so.id AS order_id,
                              so.order_number, so.customer_po
                       FROM shipments s JOIN customers c ON c.id=s.customer_id
                       LEFT JOIN sales_orders so ON so.id=s.sales_order_id WHERE s.id=%s''', (shipment_id,))
        head = cur.fetchone()
        cur.execute('''SELECT p.name, COALESCE(sol.ordered_case_weight_lb,p.case_size_lb) AS case_size_lb, SUM(sl.quantity_lb) AS shipped_lb,
                              sl.sales_order_line_id AS line_id, sol.quantity_lb AS ordered_lb
                       FROM shipment_lines sl JOIN products p ON p.id=sl.product_id
                       LEFT JOIN sales_order_lines sol ON sol.id=sl.sales_order_line_id
                       WHERE sl.shipment_id=%s GROUP BY 1,2,4,5 HAVING SUM(sl.quantity_lb) > 0
                       ORDER BY 4 NULLS LAST,1''', (shipment_id,))
        went = cur.fetchall()
        left = []
        if head['order_id'] is not None:
            cur.execute(f'''SELECT p.name, COALESCE(l.ordered_case_weight_lb,p.case_size_lb) AS case_size_lb,
                                  l.quantity_lb - {SHIPPED_SQL} AS left_lb
                           FROM sales_order_lines l JOIN products p ON p.id=l.product_id
                           WHERE l.sales_order_id=%s AND l.line_status <> 'cancelled' AND NOT COALESCE(p.is_service,false)
                             AND l.quantity_lb - {SHIPPED_SQL} > 0.0001 ORDER BY l.id''',
                        (head['order_id'],))
            left = cur.fetchall()
        day = head['shipped_at'].astimezone(permissions.PLANT_TIMEZONE).date()
        name = head['order_number'] or 'no order'
        po = f", PO {head['customer_po']}" if head['customer_po'] else ''
        en = [f"Shipped to {head['customer']} on {day}, " + (f"order {head['order_number']}{po}" if head['order_number'] else 'without an order')
              + (f'. Receipt {receipt}' if receipt else '') + f'. Recorded by {who}.', '', 'What went out:']
        es = [f"Enviado a {head['customer']} el {day}, " + (f"pedido {head['order_number']}{po}" if head['order_number'] else 'sin pedido')
              + (f'. Recibo {receipt}' if receipt else '') + f'. Registrado por {who}.', '', 'Lo que salió:']
        for row in went:
            a, b = _amount(row['shipped_lb'], row['case_size_lb'])
            note_en = note_es = ''
            if row['ordered_lb'] is not None and abs(float(row['ordered_lb']) - float(row['shipped_lb'])) > 0.005:
                o, p = _amount(row['ordered_lb'], row['case_size_lb'])
                note_en, note_es = f' (ordered {o})', f' (pedido {p})'
            en.append(f"- {row['name']}: {a}{note_en}")
            es.append(f"- {row['name']}: {b}{note_es}")
        if service_line_ids:
            cur.execute('''SELECT p.name, COALESCE(l.ordered_quantity, l.quantity_lb) AS quantity
                           FROM sales_order_lines l JOIN products p ON p.id=l.product_id
                           WHERE l.id=ANY(%s) ORDER BY l.id''', (list(service_line_ids),))
            for row in cur.fetchall():
                en.append(f"- {row['name']}: {_number(row['quantity'])}")
                es.append(f"- {row['name']}: {_number(row['quantity'])}")
        if left:
            en += ['', 'Still to ship on this order:']
            es += ['', 'Falta por enviar de este pedido:']
            for row in left:
                a, b = _amount(row['left_lb'], row['case_size_lb'])
                en.append(f"- {row['name']}: {a}")
                es.append(f"- {row['name']}: {b}")
        elif head['order_id'] is not None:
            en += ['', 'Nothing is left to ship on this order.']
            es += ['', 'No falta nada por enviar de este pedido.']
        return person_notices.notify(
            api, cur, to=['Luz'], kind='order_shipped', source_key=f'order_shipped:{shipment_id}',
            subject=f"Shipped: {head['customer']}, {name}",
            subject_es=f"Enviado: {head['customer']}, {head['order_number'] or 'sin pedido'}",
            body='\n'.join(en), body_es='\n'.join(es), link=f'receipt.html?number={receipt}' if receipt else None)
    return _safely(cur, f'shipped {shipment_id}', work) or []


def shipped_order(api, cur, result, *, receipt, who):
    """`shipped` from a ship answer: the shipment and the service lines it finished."""
    return shipped(api, cur, shipment_id=result['shipment_id'], receipt=receipt, who=who,
                   service_line_ids=[r['line_id'] for r in result.get('lines_shipped') or [] if r.get('is_service')])


def ready_reminders(cur, today):
    """Daily rule (scripts/notice_reminders.py): one notice to Luz with every order still Ready
    after 3 working days. Same clock as the other FL deadlines: Monday to Friday, the day of the
    tick does not count, and the third day runs to its end, so a Monday tick shows on Friday."""
    from exceptions_enforcement import business_deadline
    cur.execute(f'''SELECT so.order_number, c.name AS customer, so.customer_po, so.requested_ship_date, f.ready_at
                    FROM sales_orders so JOIN customers c ON c.id=so.customer_id
                    JOIN sales_order_flags f ON f.so_number=so.order_number
                    WHERE f.ready AND f.ready_at IS NOT NULL AND so.state='open' AND {WAITING_SQL}
                    ORDER BY f.ready_at, so.id''')
    late = [r for r in cur.fetchall()
            if business_deadline(r['ready_at'], READY_REMINDER_WORKING_DAYS).date() < today]
    if not late:
        return []
    en, es = [], []
    for row in late[:MAX_LISTED]:
        since, wanted = row['ready_at'].astimezone(permissions.PLANT_TIMEZONE).date(), row['requested_ship_date']
        en.append(f"- {_label(row)}: Ready since {since}, date wanted {wanted or 'none'}")
        es.append(f"- {_label(row)}: listo desde {since}, fecha pedida {wanted or 'ninguna'}")
    if len(late) > MAX_LISTED:
        en.append(f'- and {len(late) - MAX_LISTED} more')
        es.append(f'- y {len(late) - MAX_LISTED} más')
    n = len(late)
    return [{'to': ['Luz'], 'kind': 'ready_waiting', 'source_key': 'ready-waiting',
             'subject': f"{n} {'order has' if n == 1 else 'orders have'} been Ready for more than 3 working days",
             'subject_es': f"{n} {'pedido lleva' if n == 1 else 'pedidos llevan'} más de 3 días hábiles listo{'' if n == 1 else 's'}",
             'body': 'These orders are marked Ready to ship and nothing more was recorded:\n' + '\n'.join(en),
             'body_es': 'Estos pedidos están marcados listos para enviar y no se registró nada más:\n' + '\n'.join(es),
             'link': 'index.html?section=orders'}]


def _whole_lb(value, least=0):
    """Whole pounds as the orders screen writes them (dashboard/so-list.js `pounds`): a half pound
    rounds up. `least=1` is the screen's rule for a shortage only ("Short 1 lb" for 0.4 lb)."""
    pounds = max(Decimal(str(least)), Decimal(str(value or 0)))
    return f"{int(pounds.quantize(Decimal('1'), rounding=ROUND_HALF_UP)):,} lb"


def _delivery_text(delivery):
    """(English, Spanish) for the next expected delivery `stock_check` found, or ('', '')."""
    if not delivery:
        return '', ''
    lb, when = _number(delivery['expected_lb']), delivery['expected_date']
    source = ', '.join(x for x in (delivery.get('supplier'), delivery.get('reference_number')) if x)
    source = f' ({source})' if source else ''
    return (f". Next delivery expected: {lb} lb{source}, {when or 'no date yet'}",
            f". Próxima entrega esperada: {lb} lb{source}, {when or 'aún sin fecha'}")


def short_picture(wanted, products):
    """A short mark for "what is short": the date wanted and which products are short, not the pounds."""
    text = f"{wanted}|" + ','.join(str(pid) for pid in sorted({p['product_id'] for p in products}))
    return hashlib.sha256(text.encode()).hexdigest()[:10]


def short_by_date_reminders(api, cur, today):
    """Daily rule (scripts/notice_reminders.py): one notice to Luz for each open order with a date
    wanted that cannot be filled in full by that date, so that she decides.

    The answer is `stock_check`'s (the "Short N lb" beside the order): stock counted once, Ready
    orders first, then by date wanted, held batches left out. Orders ticked Ready are left out
    (their pallet is built; Luz already has the Ready notice), and so are orders without a date.
    A date in the past counts: the order is late and short.

    One notice per order and picture: the picture is the date wanted and which products are short.
    A changed amount tells her nothing new. A product newly short, or another date still short,
    tells her again, at most once a day. A picture she was told about for this order in the last
    SHORT_REPEAT_DAYS days is not told again, whatever happened in between (A short, then B, then A
    again: two notices); after that a shortage still there is told once more. 

    The first run ever (Luz has no notice of these kinds yet) is one combined notice instead:
    `_first_short_notices`. With nothing short it writes nothing and the next run is still the first. `api`: main."""
    if not person_notices.active(cur):
        return []
    short = stock_check.short_orders(api, cur)
    if not short:
        return []
    cur.execute("""SELECT so.id, so.order_number, c.name AS customer, so.customer_po, so.requested_ship_date
                   FROM sales_orders so JOIN customers c ON c.id=so.customer_id
                   LEFT JOIN sales_order_flags f ON f.so_number=so.order_number
                   WHERE so.id=ANY(%s) AND so.state='open' AND so.requested_ship_date IS NOT NULL
                     AND NOT COALESCE(f.ready,false)
                   ORDER BY so.requested_ship_date, so.id""", (sorted(short),))
    orders = cur.fetchall()
    since = (today - timedelta(days=SHORT_REPEAT_DAYS)).isoformat()
    cur.execute("""SELECT kind, source_key FROM notices
                   WHERE kind IN ('order_short_by_date', 'order_short_by_date_first', %s) AND recipient_name='Luz'""",
                (SHORT_TOLD,))
    # Every key ends with the plant date the job wrote. A record "told in the combined notice" counts
    # only when the combined notice of that day exists: records without their email tell nothing.
    keys = [(row['kind'], row['source_key'].split(':')) for row in cur.fetchall()]
    combined = {parts[-1] for kind, parts in keys if kind == 'order_short_by_date_first'}
    earlier = [parts for kind, parts in keys if kind != SHORT_TOLD or parts[-1] in combined]
    told = {(parts[1], parts[2]) for parts in earlier if len(parts) == 4 and parts[-1] > since}
    found = []
    for order in orders:
        products, wanted = short[order['id']], order['requested_ship_date']
        picture = short_picture(wanted, products)
        if (str(order['id']), picture) in told:
            continue
        en, es = [], []
        for item in products:
            to_ship, lacking = _whole_lb(item['to_ship_lb']), _whole_lb(item['short_lb'], least=1)
            next_en, next_es = _delivery_text(item['next_delivery'])
            en.append(f"- {item['product']}: {to_ship} to ship, short {lacking}{next_en}")
            es.append(f"- {item['product']}: {to_ship} por enviar, faltan {lacking}{next_es}")
        found.append({'order': order, 'label': _label(order), 'wanted': wanted, 'picture': picture, 'en': en, 'es': es})
    if not earlier:         # Luz never had a notice of these kinds: the first run
        return _first_short_notices(found)
    return [{'to': ['Luz'], 'kind': 'order_short_by_date',
             'source_key': f"order_short_by_date:{item['order']['id']}:{item['picture']}",
             'subject': f"Short for its date: {item['order']['customer']}, {item['order']['order_number']}",
             'subject_es': f"No alcanza para su fecha: {item['order']['customer']}, {item['order']['order_number']}",
             'body': (f"Order {item['label']} cannot be filled in full by {item['wanted']}.\n" + '\n'.join(item['en'])
                      + '\nDecide: wait, ship short, or change the date.'),
             'body_es': (f"El pedido {item['label']} no se puede completar para el {item['wanted']}.\n" + '\n'.join(item['es'])
                         + '\nDecide: esperar, enviar incompleto o cambiar la fecha.'),
             'link': order_link(item['order']['id'])} for item in found]


def _first_short_notices(found):
    """The first run after release (owner, 2026-12-17, issue 410): ONE combined notice with every
    short order, in the order of the date wanted, instead of one notice each, however many there are.

    It counts as "told" for every order in it: beside the notice, the same run writes one record per
    order in the notices table (kind `order_short_told`, key `order_short_told:<order id>:<picture>`
    plus the date), which the next runs read like a single notice of that day, so each order's
    SHORT_REPEAT_DAYS start then. Those records are never emailed and never shown in Luz's list
    or unread count (`person_notices.HIDDEN_KINDS`). No database change.

    The text holds 8,000 characters: as many orders as fit are written in full, the date wanted
    first, and the notice ends with how many more there are. All of them count as told. An order
    with more than MAX_LISTED short products lists that many and says how many more."""
    if not found:
        return []
    en_text, es_text = 'These orders cannot be filled in full by their date:', 'Estos pedidos no se pueden completar para su fecha:'
    foot_en, foot_es = 'Decide for each: wait, ship short, or change the date.', 'Decide para cada uno: esperar, enviar incompleto o cambiar la fecha.'

    def rest(n):
        return ((f"\n\nand {n} more {'order' if n == 1 else 'orders'}: see the orders list",
                 f"\n\ny {n} {'pedido' if n == 1 else 'pedidos'} más: mira la lista de pedidos") if n else ('', ''))
    room = SHORT_BODY_LIMIT - 2 - len(foot_es) - len(rest(len(found))[1])       # the longest ending
    for listed, item in enumerate(found):
        more = len(item['en']) - MAX_LISTED
        en = [f"{item['label']}, date wanted {item['wanted']}", *item['en'][:MAX_LISTED]]
        es = [f"{item['label']}, fecha pedida {item['wanted']}", *item['es'][:MAX_LISTED]]
        if more > 0:
            en.append(f"- and {more} more {'product' if more == 1 else 'products'}: see the orders list")
            es.append(f"- y {more} {'producto' if more == 1 else 'productos'} más: mira la lista de pedidos")
        en, es = '\n\n' + '\n'.join(en), '\n\n' + '\n'.join(es)
        if max(len(en_text) + len(en), len(es_text) + len(es)) > room:
            break
        en_text, es_text = en_text + en, es_text + es
    else:
        listed = len(found)
    more_en, more_es = rest(len(found) - listed)
    n = len(found)
    out = [{'to': ['Luz'], 'kind': 'order_short_by_date_first', 'source_key': 'order_short_by_date_first',
            'subject': f'Orders that cannot be filled by their date: {n}',
            'subject_es': f'Pedidos que no se pueden completar para su fecha: {n}',
            'body': f'{en_text}{more_en}\n\n{foot_en}', 'body_es': f'{es_text}{more_es}\n\n{foot_es}',
            'link': 'index.html?section=orders'}]
    for item in found:      # records, not notices: see the docstring
        out.append({'to': ['Luz'], 'kind': SHORT_TOLD, 'source_key': f"{SHORT_TOLD}:{item['order']['id']}:{item['picture']}",
                    'subject': f"In the combined notice: {item['order']['order_number']}",
                    'body': f"Order {item['label']} was in the combined notice about orders that cannot be filled by their date.",
                    'link': order_link(item['order']['id']), 'email': False})
    return out
