"""Ready comes from the pallets (migration 130; card B11).

Owner decision: an order is Ready to ship when Arturo's pallet entry matches what the order still
has to ship, or when he confirmed that it is going out short. It is no longer a tick box.

* Every caller runs `sync` in a savepoint (`quietly`, or the one in `order_notices.watch`): a
  fault in the rule is logged and the save beside it stands.
* `sync` is the only place that decides. It runs in the same save as every pallet entry, removal
  and "going out short", every order save that `order_notices.watch` wraps, every recorded
  shipment and every voided or restored shipment entry.
* The pallets match: Ready, `ready_source='pallets'`. Short and confirmed for exactly this
  comparison: Ready, `ready_source='pallets_short'`. Anything else: a Ready that came from the
  pallets is taken off.
* A Ready tick from before (`ready_source` empty) is never changed here: the old ticks stay
  (owner). A person may still take such a tick off by hand; nobody can tick Ready by hand.
* Only open orders. A closed or cancelled order keeps what it had; it is checked again by the
  save that reopens it.

Off until the markers of 125 (pallet entry) and 130 both exist. While off, the tick works as before.
"""
import logging

from fastapi import HTTPException

import pallet_entry

logger = logging.getLogger(__name__)

MARKER = '130_ready_from_pallets'
SOURCES = ('pallets', 'pallets_short')


def active(cur):
    cur.execute('SELECT count(*) AS n FROM migration_markers WHERE name IN (%s,%s)', (pallet_entry.MARKER, MARKER))
    return cur.fetchone()['n'] == 2


def _fail(code, en, es):
    raise HTTPException(409, {'error_code': code, 'message': en, 'message_es': es})


def wanted(cur, order_id):
    """What the pallets say now: ('pallets' | 'pallets_short' | None, who confirmed going out short)."""
    _, _, _, status, snapshot, _ = pallet_entry.compare(cur, order_id)
    if status == 'matches':
        return 'pallets', None
    confirmed = pallet_entry._confirmed(cur, order_id, status, snapshot) if status == 'short' else None
    return ('pallets_short', confirmed['by']) if confirmed else (None, None)


def sync(cur, order_id, who, api=None, cause=None):
    """Set or take off the Ready that comes from the pallets, in the caller's transaction.
    Returns 'on', 'off' or None (nothing changed, or the rule is off).

    When it takes Ready off, Luz is told once (`order_notices.not_ready`; owner, 2026-12-17, issue 387).
    `cause` says what kind of save ran it: 'pallets', 'order', 'shipment' or 'shipment_change'."""
    if order_id is None or not active(cur):
        return None
    cur.execute('SELECT order_number, state FROM sales_orders WHERE id=%s', (order_id,))
    order = cur.fetchone()
    if not order or order['state'] != 'open':
        return None
    cur.execute('SELECT ready, ready_source, ready_at FROM sales_order_flags WHERE so_number=%s FOR UPDATE', (order['order_number'],))
    flag = cur.fetchone()
    ready = bool(flag and flag['ready'])
    source = flag['ready_source'] if ready else None
    if ready and source is None:
        return None                                   # a tick from before: it stays
    want, confirmer = wanted(cur, order_id)
    if want == source:
        return None
    if want:
        # Going out short is Ready because of the person who confirmed it, whoever's save brought that
        # comparison back (an order edited away and back): `ready_by` names the confirmer, never the saver.
        who = confirmer or who
        # A fresh Ready has a new moment (Luz is told once for each); a change between "matches" and
        # "going out short" while Ready keeps the moment.
        cur.execute('''INSERT INTO sales_order_flags (so_number, ready, ready_at, ready_by, ready_source, updated_at)
                       VALUES (%s, true, clock_timestamp(), %s, %s, NOW())
                       ON CONFLICT (so_number) DO UPDATE SET
                           ready_at = CASE WHEN sales_order_flags.ready THEN COALESCE(sales_order_flags.ready_at, clock_timestamp()) ELSE clock_timestamp() END,
                           ready = true, ready_by = EXCLUDED.ready_by, ready_source = EXCLUDED.ready_source, updated_at = NOW()''',
                    (order['order_number'], who, want))
        return None if ready else 'on'
    cur.execute('''UPDATE sales_order_flags SET ready=false, ready_at=NULL, ready_by=%s, ready_source=NULL, updated_at=NOW()
                   WHERE so_number=%s''', (who, order['order_number']))
    # In its own savepoint: a notice that cannot be prepared never puts the Ready back on.
    import order_notices                      # order_notices imports this module
    quietly(cur, f'no longer Ready notice, order {order_id}',
            lambda: order_notices.not_ready(api, cur, order_id, who, flag['ready_at'], cause, source))
    return 'off'


def quietly(cur, what, work):
    """In a savepoint, so a fault in the rule is logged and never stops the save it runs beside
    (a shipment, a void or a restore, a pallet entry, taking an old tick off)."""
    try:
        cur.execute('SAVEPOINT ready_from_pallets_sp')
    except Exception:
        logger.exception('READY_FROM_PALLETS_FAILED %s (save preserved)', what)
        return None
    try:
        result = work()
        cur.execute('RELEASE SAVEPOINT ready_from_pallets_sp')
        return result
    except Exception:
        logger.exception('READY_FROM_PALLETS_FAILED %s (save preserved)', what)
        try:
            cur.execute('ROLLBACK TO SAVEPOINT ready_from_pallets_sp')
            cur.execute('RELEASE SAVEPOINT ready_from_pallets_sp')
        except Exception:
            logger.exception('READY_FROM_PALLETS_FAILED could not restore the savepoint (%s)', what)
        return None


def after_shipment_change(api, cur, order_id, who):
    """After a voided or restored shipment entry: its pallets count again, or left again.
    These saves are not inside `order_notices.watch`, so Luz's notice for a fresh Ready is sent here."""
    import order_notices                      # order_notices imports this module
    return quietly(cur, f'order {order_id}', lambda: order_notices.sync_ready(api, cur, order_id, who, 'shipment_change'))


def after_shipment(api, cur, shipment_id, who):
    """After a recorded shipment: what left no longer counts as on the pallets."""
    import order_notices

    def work():
        if shipment_id is None or not active(cur):
            return None
        cur.execute('SELECT sales_order_id FROM shipments WHERE id=%s', (shipment_id,))
        row = cur.fetchone()
        return order_notices.sync_ready(api, cur, row['sales_order_id'], who, 'shipment') if row else None
    return quietly(cur, f'shipment {shipment_id}', work)


def hand_tick(cur, so_number, ready):
    """The tick box (`POST /sales-orders/{so_number}/ready` and the mark_order_ready ticket).

    Returns None while the rule is off. While it is on: refuses a new tick and refuses taking off a
    Ready that came from the pallets; otherwise returns 'untick' (an old tick is taken off) or
    'note' (Ready stays as it is; only the note may change)."""
    if not active(cur):
        return None
    cur.execute('SELECT ready, ready_source FROM sales_order_flags WHERE so_number=%s', (so_number,))
    flag = cur.fetchone()
    is_ready = bool(flag and flag['ready'])
    if bool(ready) == is_ready:
        return 'note'
    if ready:
        _fail('READY_FROM_PALLETS',
              'Ready is set from the pallets now. Open Pallets for this order and enter what is on each pallet. Nothing was changed.',
              'Ahora Listo se marca desde las tarimas. Abre Tarimas en este pedido y registra lo que hay en cada tarima. No se cambió nada.')
    if flag['ready_source'] is not None:
        _fail('READY_SET_BY_PALLETS',
              'This order is Ready because of its pallets. To take Ready off, open Pallets for this order and correct the pallets. Nothing was changed.',
              'Este pedido está Listo por sus tarimas. Para quitar Listo, abre Tarimas en este pedido y corrige las tarimas. No se cambió nada.')
    return 'untick'


def source_of(cur, so_number):
    """(rule on?, the order's ready_source)."""
    if not active(cur):
        return False, None
    cur.execute('SELECT ready_source FROM sales_order_flags WHERE so_number=%s AND ready', (so_number,))
    row = cur.fetchone()
    return True, row['ready_source'] if row else None


def unconfirmed_short_ids(cur, order_ids=None):
    """The open orders (all, or those of `order_ids`) whose Ready mark says "going out short" while no
    confirmation stands for their pallets now: a set of order ids.

    `sync` is the only place that sets the mark and it runs in every pallet save, order save and shipment
    save. The mark can still be left behind by a change that runs no `sync`:
      * a mark from before the rule of 2026-12-20 (issue 490: a confirmation ends when a pallet line is
        entered after it);
      * a product edit (`main.py`, the product update route): another case weight, or a product turned into
        a service charge, changes the confirmed comparison of every order that has it;
      * a `sync` that failed in its savepoint (logged; the save beside it stands);
      * pallets or orders changed while the rule (130) was switched off, then switched on again.
    Every reader that ACTS on Ready asks here (or `unconfirmed_short`) and treats such an order as short and
    not confirmed, that is not Ready: the pages and the one status, the papers prompt, the pickup email, the
    Ready check (list and answer), the "Ready, waiting" reminder, the short-by-date notice and the stock
    count behind "Short N lb" (`main._load_sales_order_readiness`: Ready orders are counted first). The mark
    itself is corrected by the next save of the order, and Luz is told then ("no longer Ready").

    Reads only. One query finds the orders marked "Ready, short" (usually none or a few); only those are
    compared with their pallets. Empty while the rule is off and on any fault (in a savepoint), so no page,
    notice or job fails because of it."""
    def work():
        if not active(cur):
            return set()
        cur.execute("""SELECT so.id FROM sales_orders so JOIN sales_order_flags f ON f.so_number = so.order_number
                       WHERE so.state = 'open' AND f.ready AND f.ready_source = 'pallets_short'
                         AND (%s::int[] IS NULL OR so.id = ANY(%s)) ORDER BY so.id""",
                    (None if order_ids is None else list(order_ids),) * 2)
        return {row['id'] for row in cur.fetchall() if wanted(cur, row['id'])[0] is None}
    return quietly(cur, 'reading which Ready short marks still stand', work) or set()


def unconfirmed_short(cur, order_id):
    """`unconfirmed_short_ids` for one order: True when its "Ready, short" mark has no standing confirmation."""
    return order_id in unconfirmed_short_ids(cur, [order_id])


def _amount(value, unit):
    n = pallet_entry._num(value)
    one = n == '1'
    if unit == 'cases':
        return f"{n} {'case' if one else 'cases'}", f"{n} {'caja' if one else 'cajas'}"
    return f'{n} lb', f'{n} lb'


def missing(cur, order_id):
    """For the "going out short" notice: [(product, English amount, Spanish amount)] and the confirmation
    that covers this comparison ({'by', 'at', 'note'}: who confirmed it and when), or {}."""
    rows, _, _, status, snapshot, _ = pallet_entry.compare(cur, order_id)
    confirmed = pallet_entry._confirmed(cur, order_id, status, snapshot)
    short = [(p['name'], *_amount(-p['difference'], p['unit']))
             for p in sorted(rows, key=lambda p: (p['name'], p['product_id'])) if p['difference'] < -pallet_entry.EPS]
    return short, confirmed or {}
