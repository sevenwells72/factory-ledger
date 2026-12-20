"""One status for a sales order (card B27).

An order has many stored and derived things that look like a status: `state` (open, closed,
cancelled) with its reason, the older `status` column, the pounds shipped, the Ready mark and
where it came from, and the office's answer to "Ready, short". Each page used to word them
itself. This module turns them into ONE status with ONE table of words, English and Spanish.
Every answer that shows an order carries `order_status: {code, en, es}` and the pages print
those words; they keep no table of their own.

Nothing is stored and nothing is written here. `state` and the older `status` column are written
exactly as before, and every rule that reads them (who may ship, close, cancel, reopen, tick
Ready, the demand and scheduling filters) is unchanged. The status only says what a person reads.

The first rule that fits wins:

  1  cancelled             state is cancelled
  2  shipped_short         closed with the reason "short closed"
  3  shipped_not_recorded  closed with the reason "shipped, not recorded"
  4  shipped               closed for any other reason, or open with every line shipped in full
  5  ready_short_waiting   open, Ready from the pallets going out short, waiting for the office
  6  ready_short_approved  open, Ready from the pallets going out short, "ship as it is" chosen
  7  ready_short           open, Ready from the pallets going out short (the office rule is off, or
                           the shortage was corrected at the door and waits for nobody)
  8  ready                 open and Ready (pallets that match, or a tick made by hand)
  9  partly_shipped        open, some pounds shipped, something left
 10  open                  everything else

So an open order that is fully shipped reads Shipped everywhere although nobody closed it; a Ready
order that is partly shipped reads Ready (the pounds shipped are shown beside it as a fact); an
open order whose lines are all cancelled, with nothing shipped, reads Open.
Without the Pallets database changes (125, 130, 131) rules 5 to 7 cannot fit: `ready_source` is
never 'pallets_short' then.

Overdue, health and the stock word ("Enough stock", "Short 300 lb") are separate marks beside
the status, not statuses.
"""

# code: (English, Spanish), in the order of the rules.
WORDS = {
    'cancelled': ('Cancelled', 'Cancelado'),
    'shipped_short': ('Shipped short (closed)', 'Enviado incompleto (cerrado)'),
    'shipped_not_recorded': ('Shipped, not recorded', 'Enviado, no registrado'),
    'shipped': ('Shipped', 'Enviado'),
    'ready_short_waiting': ('Ready short: waiting for the office', 'Listo, incompleto: en espera de la oficina'),
    'ready_short_approved': ('Ready short: ship as it is', 'Listo, incompleto: enviar como está'),
    'ready_short': ('Ready short', 'Listo, incompleto'),
    'ready': ('Ready', 'Listo'),
    'partly_shipped': ('Partly shipped', 'Enviado en parte'),
    'open': ('Open', 'Abierto'),
}
CODES = tuple(WORDS)
SHORT = 'pallets_short'
# Still work to do on the order: these count as open on the screens (calendar dots, the open tabs).
LIVE = frozenset({'ready_short_waiting', 'ready_short_approved', 'ready_short', 'ready', 'partly_shipped', 'open'})


def code_of(order):
    """The status code of one order. `order`: a mapping with `state`, `state_reason`, `fulfillment`
    ('unshipped' | 'partial' | 'shipped', from posted ledger pounds), `ready`, `ready_source`,
    `short_waiting` and `short_approval`; a key that is missing counts as empty."""
    state = order.get('state') or 'open'
    if state == 'cancelled':
        return 'cancelled'
    if state == 'closed':
        reason = order.get('state_reason')
        return 'shipped_short' if reason == 'short_closed' else 'shipped_not_recorded' if reason == 'shipped_not_recorded' else 'shipped'
    fulfillment = order.get('fulfillment')
    if fulfillment == 'shipped':
        return 'shipped'
    if order.get('ready'):
        if order.get('ready_source') == SHORT:
            return ('ready_short_waiting' if order.get('short_waiting')
                    else 'ready_short_approved' if order.get('short_approval') else 'ready_short')
        return 'ready'
    return 'partly_shipped' if fulfillment == 'partial' else 'open'


def words(code):
    en, es = WORDS[code]
    return {'code': code, 'en': en, 'es': es}


def of(order):
    """{'code', 'en', 'es'}: what every page prints for this order."""
    return words(code_of(order))


def in_sentence(state, reason=None):
    """(English, Spanish) in lower case for a sentence about an order that is not open any more
    ("Order SO-1 is shipped short (closed)."), from the stored state and its reason alone.
    An open order reads "open" here whatever has shipped: these sentences are about what the stored
    state allows. A closed order whose reason is not at hand reads "closed"."""
    if state == 'closed' and not reason:
        return 'closed', 'cerrado'
    en, es = WORDS[code_of({'state': state, 'state_reason': reason})]
    return en.lower(), es.lower()


def stored_words(cur, order_id, state):
    """`in_sentence` for an order by its id; reads the reason only for a closed order."""
    reason = None
    if state == 'closed' and cur is not None and order_id is not None:
        cur.execute('SELECT state_reason FROM sales_orders WHERE id=%s', (order_id,))
        row = cur.fetchone()
        reason = row['state_reason'] if row else None
    return in_sentence(state, reason)


def read(api, cur, order_id, short=None):
    """The status of one order by its id, for an answer that does not build the whole order (the
    Pallets page, the duplicate panel). Read-only: unlike the orders list it writes no notice.
    None when the order does not exist.
    `api`: the main module, as `register_routes(app, api)` hands it over (for the pounds shipped).
    `short`: {'short_waiting', 'short_approval'} when the caller has already read the office's answer
    to "Ready short" for this very answer (the Pallets page reads it once); it is then not read again."""
    import pallet_entry
    import ready_from_pallets
    import ready_short
    cur.execute('''SELECT so.id, so.state, so.state_reason, COALESCE(sof.ready, false) AS ready,
                          to_jsonb(sof)->>'ready_source' AS ready_source
                   FROM sales_orders so LEFT JOIN sales_order_flags sof ON sof.so_number=so.order_number
                   WHERE so.id=%s''', (order_id,))
    row = cur.fetchone()
    if not row:
        return None
    # Only the pounds shipped are read from this (`derive_fulfillment`); they do not depend on which order is
    # counted first. The Pallets page has read the confirmation for this answer (`short`): not read again.
    readiness, _ = api._load_sales_order_readiness(cur, [row], **({} if short is None else {'not_ready': []}))
    order = dict(row, fulfillment=api.derive_fulfillment(readiness[row['id']]))
    if not (order['ready'] and ready_from_pallets.active(cur)):
        order['ready_source'] = None        # as the orders list reads it: only a Ready mark has a source, only with 130
    # Issue 490: a "Ready short" mark whose confirmation no longer stands is not Ready. The Pallets page has
    # read the confirmation for this very answer and says so itself (`unconfirmed`); it is not read again.
    if order['ready_source'] == SHORT and (short.get('unconfirmed') if short is not None
                                           else ready_from_pallets.unconfirmed_short(cur, order_id)):
        order.update(ready=False, ready_source=None)
    if short is not None:
        order.update(short_waiting=short.get('short_waiting'), short_approval=short.get('short_approval'))
    elif order['state'] == 'open' and order['ready_source'] == SHORT and ready_short.active(cur):
        _, _, _, status, snapshot, _ = pallet_entry.compare(cur, order_id)
        confirmation, approval = ready_short._state(cur, order_id, status, snapshot)
        # A shortage corrected at the door (`ready_short.at_door`) waits for nobody: plain "Ready short".
        order.update(short_waiting=ready_short._case(cur, order_id, confirmation, approval)[0], short_approval=approval)
    return of(order)
