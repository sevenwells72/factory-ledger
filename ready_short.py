""""Ready, short": the office chooses "ship as it is" (migration 131; card B65).

After card B11 an order whose pallets are short, and whose shortage Arturo or Michael confirmed,
is Ready with `ready_source='pallets_short'`, and Luz is told what is missing. This module adds:

* Luz's (or Michael's) decision: "ship as it is", one row in `order_short_approvals`. It answers one
  "going out short" confirmation, and a confirmation belongs to one exact comparison of the pallets
  with the order (`pallet_entry`). When the pallets or the order change, that confirmation no longer
  covers them, so the approval no longer applies; a new confirmation needs a new approval. Nothing is
  ever edited or deleted.
* The print lock: while such an order waits for the office, its packing slip is refused
  (`main.py::generate_packing_slip` asks `print_rule`). Only printing is locked. Recording the
  shipment stays possible: the floor is never blocked by a missing office click. The signed slip
  link of a shipment already recorded is not locked either, while that shipment still stands; while
  the order waits, that link prints only what left on its own shipment. The
  print holds the order row (shared) from the check to the last read, so both are one state.
* The notice to Arturo when the office has chosen: print the papers now. It is written in the same save
  as the choice (both or neither), keyed by the approval, and a later look at the order writes it if it
  is missing, holding the order row while it checks that the approval is still the current one. Its
  words come from the numbers stored with the approved confirmation.

"Waiting" means: the order is open, its Ready is `pallets_short`, the confirmation still covers the
comparison of this moment, no approval answers that confirmation, and the shortage was not corrected at
the door.

Corrected at the door (owner's decision of 2026-12-18, issue 419): when the papers of the load were already
printed and a pallet is then taken out, Arturo corrects the pallet entry, confirms "going out short",
reprints and ships at once; the truck never waits for the office. The office step applies only to an order
known to be short before its papers are printed. `at_door` is the one place that decides which case a
confirmation is; `_case` reads the whole state, and the print rule, the pages, the notices and (through
`print_locked`) the reprint check of card B69 all ask it. In the door case nothing is locked, no choice is
needed or offered, and Luz and Michael get one notice afterwards (`order_short_at_door`); a notice that
could not be written is made later from the saved confirmation (`recover_door_notices`).

Off until the markers of 125 (pallet entry), 130 (Ready from the pallets) and 131 all exist. While
off, everything behaves as before: no lock, no button, no extra words.
"""
import json
import logging
from decimal import Decimal
from typing import Optional

from fastapi import Depends, Request
from pydantic import BaseModel, Field

import order_notices
import order_status
import pallet_entry
import person_notices
import purchase_requests
import ready_from_pallets
import ship_tickets

logger = logging.getLogger(__name__)

MARKER = '131_ready_short_approvals'
APPROVERS = ('Luz', 'Michael')
SHORT = 'pallets_short'
LOCKED_EN = ("This order goes out short and the office has not chosen 'ship as it is' yet. "
             'Nothing can be printed until then.')
LOCKED_ES = ("Este pedido sale incompleto y la oficina aún no ha elegido 'enviar como está'. "
             'No se puede imprimir nada hasta entonces.')


def active(cur):
    cur.execute('SELECT count(*) AS n FROM migration_markers WHERE name IN (%s,%s,%s)',
                (pallet_entry.MARKER, ready_from_pallets.MARKER, MARKER))
    return cur.fetchone()['n'] == 3


def _approval(cur, confirmation_id):
    """The approval that answers this confirmation, with its row id; or None."""
    cur.execute(f'''SELECT v.id, v.note, v.approved_at, {pallet_entry._name('a')} AS name FROM order_short_approvals v
                    JOIN actors a ON a.id=v.approved_by_actor_id WHERE v.confirmation_id=%s''', (confirmation_id,))
    row = cur.fetchone()
    return {'id': row['id'], 'by': row['name'], 'at': row['approved_at'].isoformat(), 'note': row['note']} if row else None


def _shown(approval):
    """The approval as the pages get it: who, when and the note."""
    return {k: approval[k] for k in ('by', 'at', 'note')} if approval else None


def _state(cur, order_id, status, snapshot):
    """(the confirmation that covers this comparison or None, the approval that answers it or None)."""
    confirmation = pallet_entry._confirmation(cur, order_id, status, snapshot)
    return confirmation, (_approval(cur, confirmation['id']) if confirmation else None)


PAPERS_MARKER = '133_shipping_papers'        # bill_of_lading.MARKER (that module imports this one)
DOOR_EN = 'Going out short, corrected at the door. No office step is needed.'
DOOR_ES = 'Sale incompleto, corregido en la puerta. No hace falta ningún paso de la oficina.'


COVERED = ('complete', 'approved', 'door')    # what a printed paper must have covered to count (`load_fact`)


def _per_product(products):
    """{product id: (unit, ordered, on the pallets)} of a stored comparison."""
    return {p['product_id']: (p['unit'], Decimal(str(p['ordered'])), Decimal(str(p['on_pallets']))) for p in products or []}


def load_fact(cur, order_id, status, snapshot):
    """What the print record of a paper keeps of the load it lists (`order_paper_prints.load`), so a later
    "going out short" can be told apart: a correction at the door, or a shortage known before printing. Kept
    for a bill of lading and (owner, 2026-12-18, issue 429) for the packing slip of the order's load now.

    {'covered': ..., 'products': [{'product_id', 'unit', 'ordered', 'on_pallets'}]} from the very comparison
    the paper was printed from. `covered`: 'complete' (the pallets matched the order), 'approved' (short, and
    the office's "ship as it is" answered the confirmation that stood), 'door' (short, corrected at the door
    by this rule) or None (anything else: short and not confirmed, waiting for the office, over). None, and
    the print is no evidence of anything, when this cannot be read."""
    def work():
        covered = 'complete' if status == 'matches' else None
        if status == 'short' and active(cur):
            confirmation, approval = _state(cur, order_id, status, snapshot)
            covered = 'approved' if approval else 'door' if _case(cur, order_id, confirmation, approval)[1] else None
        return {'covered': covered, 'products': [{k: p[k] for k in ('product_id', 'unit', 'ordered', 'on_pallets')}
                                                 for p in snapshot['products']]}
    return order_notices._safely(cur, f'load of a printed paper, order {order_id}', work)


def _went_down(printed, confirmed):
    """The load that was confirmed short is the printed load made smaller, for the same or a smaller order:
    no product has more on the pallets or more on the order than at the print, at least one has less on the
    pallets, and every product is counted in the same unit. Anything else is not a correction at the door."""
    before, now = _per_product(printed), _per_product(confirmed)
    less = False
    for product, (unit, ordered, on_pallets) in now.items():
        was = before.get(product)
        if was is None:
            if on_pallets > pallet_entry.EPS or ordered > pallet_entry.EPS:
                return False                      # a product the printed load did not have: the order or the load grew
            continue
        if was[0] != unit or ordered > was[1] + pallet_entry.EPS or on_pallets > was[2] + pallet_entry.EPS:
            return False
        less = less or on_pallets < was[2] - pallet_entry.EPS
    # A product of the printed load that the confirmed comparison no longer lists is off the pallets altogether.
    return less or any(product not in now and was[2] > pallet_entry.EPS for product, was in before.items())


def at_door(cur, order_id, confirmation_id):
    """The one rule (owner, 2026-12-18): was this "going out short" confirmed at the door, after the papers of
    the load were printed? True only when a paper of this order is on record, a bill of lading or (owner,
    2026-12-18, issue 429: "A packing slip printed after the order became Ready counts as 'the papers were
    printed', the same as a bill of lading") a packing slip, that

    * was printed before the confirmation, with no shipment of the order that stands recorded in between (a
      paper from before a shipment was the paper of the load that left);
    * is known to have covered a load that was ready to go (`load_fact`, kept with the print): the pallets
      matched the order, or the office had chosen "ship as it is" for the shortage confirmed then, or that
      shortage was itself a correction at the door; and
    * listed more than what was confirmed: the confirmed load is that printed load made smaller, for the same
      or a smaller order (`_went_down`).

    So a paper printed for a load that was already short and not approved never counts, however the pallet
    lines are entered again afterwards, and an order made larger after printing is the office's to decide.
    A packing slip counts by the same three conditions and no others: "after the order became Ready" is its
    `covered` fact, so a slip printed while the order was not Ready (short and not confirmed, over, no
    pallets) never counts, whenever the order became Ready afterwards. Only a recorded slip carries the fact:
    a named person's print of the open order's load now; never a signed link, and never the slip of one
    earlier shipment. A print record without the fact (a record from before it was kept) is no evidence. Without migration 133 the answer is always False: card B65 as it was. When in doubt, and on any
    fault reading the records, the answer is False: the office step as before, never an error on a page or a
    print. Everything here is read from saved records (the confirmation, the print records, the shipments),
    so the answer for a confirmation stays the same after the order has shipped and closed."""
    def work():
        cur.execute('SELECT 1 FROM migration_markers WHERE name=%s', (PAPERS_MARKER,))
        if not cur.fetchone():
            return False
        cur.execute('SELECT confirmed_at, differences FROM order_pallet_confirmations WHERE id=%s AND sales_order_id=%s',
                    (confirmation_id, order_id))
        confirmed = cur.fetchone()
        if not confirmed:
            return False
        was = confirmed['differences'] if not isinstance(confirmed['differences'], str) else json.loads(confirmed['differences'])
        cur.execute("""SELECT r.load FROM order_paper_prints r
                       WHERE r.sales_order_id = %s AND r.document IN ('bill_of_lading', 'packing_slip') AND r.printed_at < %s
                         AND r.load ->> 'covered' = ANY(%s)
                         AND NOT EXISTS (SELECT 1 FROM shipments s JOIN shipment_lines sl ON sl.shipment_id = s.id
                                         JOIN ledger_current_transactions t ON t.id = sl.transaction_id AND t.effective_status = 'posted'
                                         WHERE s.sales_order_id = r.sales_order_id AND s.created_at >= r.printed_at AND s.created_at < %s)
                       ORDER BY r.printed_at DESC, r.id DESC""", (order_id, confirmed['confirmed_at'], list(COVERED), confirmed['confirmed_at']))
        for row in cur.fetchall():
            load = row['load'] if not isinstance(row['load'], str) else json.loads(row['load'])
            if _went_down(load.get('products'), was.get('products')):
                return True
        return False
    return bool(order_notices._safely(cur, f'door case of order {order_id}', work))


def _case(cur, order_id, confirmation, approval):
    """(waiting for the office, corrected at the door) for the confirmation that covers the comparison now.
    An approval answers it: neither. No approval: the door case when `at_door` says so, else waiting."""
    if not confirmation or approval:
        return False, False
    door = at_door(cur, order_id, confirmation['id'])
    return not door, door


def of_order(cur, order_id, order_state, ready_source, later=None):
    """For an order FL already knows to be Ready short (the rule is on): {'short_waiting', 'short_approval',
    'short_at_door'}. `short_at_door`: corrected at the door, no office step (`at_door`).

    A missing notice to Arturo for the approval is written on this look. `later`: a list; the orders list
    passes one, so the notices of all its orders are made afterwards with the order rows taken in id
    order (`recover_notices`)."""
    if order_state != 'open' or ready_source != SHORT:
        return {'short_waiting': False, 'short_approval': None, 'short_at_door': False}
    _, _, _, status, snapshot, _ = pallet_entry.compare(cur, order_id)
    confirmation, approval = _state(cur, order_id, status, snapshot)
    if approval:
        if later is None:
            recover_notices(cur, [(order_id, approval['id'])])
        else:
            later.append((order_id, approval['id']))
    waiting, door = _case(cur, order_id, confirmation, approval)
    return {'short_waiting': waiting, 'short_approval': _shown(approval), 'short_at_door': door}


def for_page(cur, order, me, confirmation, ready_source):
    """What the Pallets page needs. `confirmation` is the one record `pallet_entry.view` read for this
    answer: the details shown, the id sent back and the approval looked up here all belong to it.
    `short_approver`: the person looking is one of the two who choose (Luz or Michael).
    `short_confirmation_id`: the "going out short" the page shows; a choice must name it.
    `short_arturo_told`: Arturo's notice for this choice is on record.
    `short_at_door`: corrected at the door (`at_door`): nothing waits, and no choice is offered."""
    off = {'ready_short_approval': False, 'short_waiting': False, 'short_approval': None, 'short_confirmation_id': None,
           'short_arturo_told': False, 'short_approver': False, 'can_approve_short': False, 'short_at_door': False}
    if not active(cur):
        return off
    approver = purchase_requests.who(cur, me) in APPROVERS
    if order['state'] != 'open' or ready_source != SHORT:
        return {**off, 'ready_short_approval': True, 'short_approver': approver}
    approval = _approval(cur, confirmation['id']) if confirmation else None
    waiting, door = _case(cur, order['id'], confirmation, approval)
    return {'ready_short_approval': True, 'short_waiting': waiting, 'short_approval': _shown(approval), 'short_at_door': door,
            'short_confirmation_id': confirmation['id'] if confirmation else None,
            'short_arturo_told': bool(approval) and recover_notices(cur, [(order['id'], approval['id'])]),
            'short_approver': approver, 'can_approve_short': waiting and approver}


def hold_for_print(cur, order_id):
    """Hold the order row, shared, for the whole print: the check below and everything the slip prints
    then describe one state of the order. Pallet saves and "ship as it is" take this row FOR UPDATE and
    order saves and shipments FOR NO KEY UPDATE (`main._lock_sales_order`), so each of them waits for the
    print or the print waits for it. The print takes no other lock, so it cannot be part of a deadlock.
    Nothing is taken while the rule is off."""
    if not active(cur):
        return False
    cur.execute('SELECT id FROM sales_orders WHERE id=%s FOR SHARE', (order_id,))
    return cur.fetchone() is not None


def _standing_shipment(cur, order_id, receipt):
    """The id of the signed link's shipment when it is one of this order and still stands (not voided), else None."""
    named = ship_tickets._SHIPMENT_RECEIPT.fullmatch(receipt or '')
    if named:
        cur.execute('SELECT id FROM shipments WHERE id=%s AND sales_order_id=%s', (int(named.group(1)), order_id))
    else:
        cur.execute('''SELECT s.id FROM shipments s JOIN write_tickets t ON t.id=s.ticket_id
                       WHERE s.sales_order_id=%s AND t.receipt_number=%s AND t.status='committed' ''', (order_id, receipt))
    shipment = cur.fetchone()
    if not shipment:
        return None
    cur.execute('''SELECT 1 FROM shipment_lines sl
                   JOIN ledger_current_transactions t ON t.id=sl.transaction_id AND t.effective_status='posted'
                   WHERE sl.shipment_id=%s LIMIT 1''', (shipment['id'],))
    return shipment['id'] if cur.fetchone() else None


def print_rule(cur, order_id, signed_receipt=None):
    """What the packing slip may print: (locked, only_shipment).

    * (False, None): print as always (the rule is off, or the order does not wait for the office: also a
      shortage corrected at the door, `at_door`).
    * (True, None): an open "Ready, short" order waits for the office: nothing is printed.
    * (False, shipment id): the order waits, and the print was opened through the signed link of a
      shipment already recorded that still stands. That shipment left, so its slip prints, but only
      with what left on it: not the pallets still on the floor, not the "going out short" the office
      has not answered, not other shipments. A voided shipment's link waits like every other print."""
    if not active(cur):
        return False, None
    cur.execute('''SELECT so.state, f.ready_source FROM sales_orders so
                   JOIN sales_order_flags f ON f.so_number=so.order_number AND f.ready WHERE so.id=%s''', (order_id,))
    row = cur.fetchone()
    if not row or row['state'] != 'open' or row['ready_source'] != SHORT:
        return False, None
    _, _, _, status, snapshot, _ = pallet_entry.compare(cur, order_id)
    confirmation, approval = _state(cur, order_id, status, snapshot)
    if not _case(cur, order_id, confirmation, approval)[0]:
        return False, None
    shipment = _standing_shipment(cur, order_id, signed_receipt) if signed_receipt else None
    return (False, shipment) if shipment else (True, None)


def print_locked(cur, order_id, signed_receipt=None):
    """True while the packing slip of this order is not printed at all (see `print_rule`)."""
    return print_rule(cur, order_id, signed_receipt)[0]


def ready_notice(cur, order_id):
    """For Luz's "Ready, going out short" notice: (English sentence, Spanish sentence, link), or None while off."""
    if not active(cur):
        return None
    _, _, _, status, snapshot, _ = pallet_entry.compare(cur, order_id)
    confirmation, approval = _state(cur, order_id, status, snapshot)
    link = f'pallets.html?order={int(order_id)}'
    if _case(cur, order_id, confirmation, approval)[1]:
        return (DOOR_EN, DOOR_ES, link)       # (the door case has its own notice, `tell_door`; these words are a fallback)
    if approval:
        # The order was changed and changed back: the earlier choice answers this same confirmation. (Pallets
        # put back and taken off again need a new confirmation and a new choice: `pallet_entry._confirmation`.)
        return (f'"Ship as it is" was already chosen for these pallets by {approval["by"]}. The papers can be printed.',
                f'"Enviar como está" ya fue elegido para estas tarimas por {approval["by"]}. Los papeles se pueden imprimir.', link)
    return ('Nothing can be printed until you choose "Ship as it is" on the Pallets page of this order.',
            'No se puede imprimir nada hasta que elijas "Enviar como está" en la página de Tarimas de este pedido.', link)


class ShipAsIs(BaseModel):
    note: Optional[str] = Field(default=None, max_length=2000)
    version: str = Field(..., min_length=1, max_length=64)      # the comparison the person saw
    confirmation_id: int                                        # and the "going out short" the person saw
    client_request_id: str = Field(..., min_length=8, max_length=100)


_API = None                                  # the application module, kept by register_routes for notices made on a look


def ended_choice(cur, order_id, ended_source):
    """For Luz's "No longer Ready" notice: (English, Spanish) when the Ready that ended was going out short
    and the office had chosen "ship as it is" for it; else None. The confirmation of a Ready, short is
    always the order's last one, and a new confirmation would have made the order Ready again."""
    if ended_source != SHORT or not active(cur):
        return None
    cur.execute('SELECT id FROM order_pallet_confirmations WHERE sales_order_id=%s ORDER BY id DESC LIMIT 1', (order_id,))
    last = cur.fetchone()
    approval = _approval(cur, last['id']) if last else None
    if not approval:
        return None
    return (f"{approval['by']} had chosen 'ship as it is' for the shortage that was confirmed. That choice no longer applies: "
            'a new confirmation needs a new choice.',
            f"{approval['by']} había elegido 'enviar como está' para la salida incompleta que estaba confirmada. Esa elección ya no vale: "
            'una nueva confirmación necesita una nueva elección.')


def short_lines(cur, was):
    """What was missing in a stored comparison (`order_pallet_confirmations.differences`), for a notice:
    [(product, English amount, Spanish amount)], by product name. The numbers stored with the confirmation,
    never a fresh comparison."""
    short = [p for p in (was or {}).get('products', []) if Decimal(str(p['difference'])) < -pallet_entry.EPS]
    cur.execute('SELECT id, name FROM products WHERE id = ANY(%s)', ([p['product_id'] for p in short],))
    names = {r['id']: r['name'] for r in cur.fetchall()}
    lines = sorted((names.get(p['product_id'], f"product {p['product_id']}"), p['product_id'],
                    *ready_from_pallets._amount(-Decimal(str(p['difference'])), p['unit'])) for p in short)
    return [(name, en, es) for name, _, en, es in lines]


def _door_key(confirmation_id):
    return f'order_short_at_door:{confirmation_id}'


def _door_untold(cur, confirmation_id):
    """The people (Luz, Michael) who can get a notice and have none yet for this confirmation."""
    cur.execute("SELECT recipient_name FROM notices WHERE kind='order_short_at_door' AND source_key=%s", (_door_key(confirmation_id),))
    told = {r['recipient_name'] for r in cur.fetchall()}
    return [name for name in APPROVERS if name not in told and person_notices.recipient_actor(cur, name) is not None]


def _tell_door(api, cur, order_id, confirmation_id):
    """The notice afterwards of a shortage corrected at the door, to Luz and Michael. Everything in it is what
    was confirmed: who, when, the note and the shortage stored with the confirmation, never a fresh comparison,
    so it reads the same when it is written late, after the order has shipped and closed. Once for each
    confirmation and each person (keyed by the confirmation). Returns the people still without it."""
    cur.execute(f'''SELECT k.confirmed_at, k.note, k.differences, {pallet_entry._name('a')} AS name FROM order_pallet_confirmations k
                    JOIN actors a ON a.id=k.confirmed_by_actor_id WHERE k.id=%s AND k.sales_order_id=%s''', (confirmation_id, order_id))
    k = cur.fetchone()
    was = k['differences'] if not isinstance(k['differences'], str) else json.loads(k['differences'])
    lines = short_lines(cur, was)
    order = order_notices.snapshot(cur, order_id)
    label, place = order_notices._label(order), order['order_number']
    when = f"{k['confirmed_at'].astimezone(order_notices.permissions.PLANT_TIMEZONE):%Y-%m-%d %H:%M}"
    en = [f"Order {label} goes out short. {k['name']} confirmed it on {when}, after correcting the pallets at the door.",
          'The papers were already printed, so nothing waits for the office. Arturo reprints and ships. '
          'The part left behind becomes its own open order when the shipment is recorded.']
    es = [f"El pedido {label} sale incompleto. {k['name']} lo confirmó el {when}, después de corregir las tarimas en la puerta.",
          'Los papeles ya estaban impresos, así que nada espera a la oficina. Arturo imprime de nuevo y envía. '
          'La parte que se queda se convierte en su propio pedido abierto cuando se registra el envío.']
    if k['note']:
        en.append(f"Note: {k['note']}")
        es.append(f"Nota: {k['note']}")
    en += ['Missing on the pallets:'] + [f'- {name}: {a}' for name, a, _ in lines]
    es += ['Falta en las tarimas:'] + [f'- {name}: {b}' for name, _, b in lines]
    person_notices.notify(
        api, cur, to=list(APPROVERS), kind='order_short_at_door', source_key=_door_key(confirmation_id),
        subject=f'Order {place} goes out short: corrected at the door',
        subject_es=f'El pedido {place} sale incompleto: corregido en la puerta',
        body='\n'.join(en), body_es='\n'.join(es), link=order_notices.order_link(order_id))
    return _door_untold(cur, confirmation_id)


def tell_door(api, cur, order):
    """For the Ready notice of an order that is Ready short: True when this Ready is the door case. The caller
    then writes no "nothing can be printed until you choose" notice; the door notice is written here, and one
    that could not be written is logged and made later by `recover_door_notices` (the next read of the orders
    list, or the weekday job), also after the order has shipped and closed."""
    if not active(cur):
        return False
    _, _, _, status, snapshot, _ = pallet_entry.compare(cur, order['id'])
    confirmation, approval = _state(cur, order['id'], status, snapshot)
    if not _case(cur, order['id'], confirmation, approval)[1]:
        return False
    untold = order_notices._safely(cur, f"door notice of order {order['id']}", lambda: _tell_door(api, cur, order['id'], confirmation['id']))
    if untold or untold is None:
        logger.warning('DOOR_NOTICE_MISSING order=%s confirmation=%s: it is written on a later read or by the weekday job',
                       order['id'], confirmation['id'])
    return True


DOOR_RECOVERY_DAYS = 30


def recover_door_notices(api, cur):
    """Write the door notices that are missing, from the saved confirmations. A confirmation is taken when it
    is its order's last one, not older than DOOR_RECOVERY_DAYS, without an office approval, a door case by
    `at_door` (read from saved records only), and either still the confirmation of the order's comparison now
    or followed by a shipment of the order that stands, with no pallet line entered or taken out between the
    confirmation and that shipment (the order went out on it; it may be closed by now). A load that shipped
    after the pallets changed again did not go out on this confirmation (issue 490): its time and note are
    not sent.
    Nothing but notices is written: no confirmation, Ready mark or lock is touched, and never the "waiting"
    notice. Each in a savepoint; a read of the orders list never fails because of it. Returns how many
    confirmations got a notice."""
    def work():
        if not active(cur) or not person_notices.active(cur):
            return 0
        cur.execute("""SELECT k.id, k.sales_order_id FROM order_pallet_confirmations k
                       WHERE k.confirmed_at > now() - make_interval(days => %s)
                         AND k.id = (SELECT max(x.id) FROM order_pallet_confirmations x WHERE x.sales_order_id = k.sales_order_id)
                         AND NOT EXISTS (SELECT 1 FROM order_short_approvals v WHERE v.confirmation_id = k.id)
                         AND (SELECT count(*) FROM notices n WHERE n.kind = 'order_short_at_door'
                                AND n.source_key = 'order_short_at_door:' || k.id) < %s
                       ORDER BY k.sales_order_id""", (DOOR_RECOVERY_DAYS, len(APPROVERS)))
        made = 0
        for k in cur.fetchall():
            def one(k=k):
                if not _door_untold(cur, k['id']) or not at_door(cur, k['sales_order_id'], k['id']):
                    return False
                _, _, _, status, snapshot, _ = pallet_entry.compare(cur, k['sales_order_id'])
                current = pallet_entry._confirmation(cur, k['sales_order_id'], status, snapshot)
                if not (current and current['id'] == k['id']):
                    cur.execute("""SELECT 1 FROM shipments s JOIN shipment_lines sl ON sl.shipment_id = s.id
                                   JOIN ledger_current_transactions t ON t.id = sl.transaction_id AND t.effective_status = 'posted'
                                   JOIN order_pallet_confirmations c ON c.id = %s
                                   WHERE s.sales_order_id = %s AND s.created_at >= c.confirmed_at
                                     AND NOT EXISTS (SELECT 1 FROM order_pallet_entries e
                                                     WHERE e.sales_order_id = s.sales_order_id
                                                       AND e.entered_at > c.confirmed_at AND e.entered_at <= s.created_at)
                                     AND NOT EXISTS (SELECT 1 FROM order_pallet_removals r JOIN order_pallet_entries e ON e.id = r.entry_id
                                                     WHERE e.sales_order_id = s.sales_order_id
                                                       AND r.removed_at > c.confirmed_at AND r.removed_at <= s.created_at)
                                   LIMIT 1""", (k['id'], k['sales_order_id']))
                    if not cur.fetchone():
                        return False              # the pallets moved on and nothing left on this confirmation
                before = len(_door_untold(cur, k['id']))
                return len(_tell_door(api, cur, k['sales_order_id'], k['id'])) < before
            made += bool(order_notices._safely(cur, f"door notice of order {k['sales_order_id']}", one))
        return made
    return order_notices._safely(cur, 'door notices', work) or 0


def door_reminders(cur, today):
    """For the weekday job (`scripts/notice_reminders.py`): writes the missing door notices itself (they are
    keyed by their confirmation, not by the day) and hands the job nothing to add."""
    recover_door_notices(None, cur)
    import ship_short                         # ship_short imports this module
    ship_short.recover(None, cur)             # issue 496: "shipped before the office chose" notices still missing
    return []


def _notice_key(approval_id):
    return f'order_short_approved:{approval_id}'


def _can_tell(cur):
    """Arturo can get a notice: notices are on (migration 109) and he is one of the named people."""
    return person_notices.active(cur) and person_notices.recipient_actor(cur, 'Arturo') is not None


def _told(cur, approval_id):
    cur.execute("SELECT 1 FROM notices WHERE kind='order_short_approved' AND source_key=%s LIMIT 1", (_notice_key(approval_id),))
    return cur.fetchone() is not None


def _approved_shortage(cur, approval_id):
    """Who chose, the note, and what was missing in the comparison that was confirmed and approved:
    the numbers stored with the confirmation, never a fresh comparison. [(product, English, Spanish)]."""
    cur.execute(f'''SELECT v.note, {pallet_entry._name('a')} AS name, k.differences FROM order_short_approvals v
                    JOIN actors a ON a.id=v.approved_by_actor_id
                    JOIN order_pallet_confirmations k ON k.id=v.confirmation_id WHERE v.id=%s''', (approval_id,))
    row = cur.fetchone()
    was = row['differences'] if not isinstance(row['differences'], str) else json.loads(row['differences'])
    return row['name'], row['note'], short_lines(cur, was)


def _tell_arturo(api, cur, order_id, approval_id):
    """One notice for each approval, keyed by it: the office chose, print the papers now.
    Everything in it is what was approved: the person, the note and the shortage stored with the
    confirmation. The notice row is the queue; the email goes out afterwards, as for every notice."""
    order = order_notices.snapshot(cur, order_id)
    label, place = order_notices._label(order), f"{order['customer']}, {order['order_number']}"
    who, note, short = _approved_shortage(cur, approval_id)
    en = [f'{who} chose ship as it is for order {label}. Print the papers now.']
    es = [f'{who} eligió enviar como está el pedido {label}. Imprime los papeles ahora.']
    if note:
        en.append(f'Note: {note}')
        es.append(f'Nota: {note}')
    en += ['Missing on the pallets:'] + [f'- {name}: {a}' for name, a, _ in short]
    es += ['Falta en las tarimas:'] + [f'- {name}: {b}' for name, _, b in short]
    person_notices.notify(
        api, cur, to=['Arturo'], kind='order_short_approved', source_key=_notice_key(approval_id),
        subject=f'Ship as it is, print the papers: {place}', subject_es=f'Enviar como está, imprime los papeles: {place}',
        body='\n'.join(en), body_es='\n'.join(es), link=order_notices.order_link(order_id))


def _recover(cur, order_id, approval_id):
    """Write the missing notice of one approval, only if that approval is still the current answer.
    The order row is held (shared) from the recheck to the notice, so no pallet save, order save or
    shipment can change the order in between; nothing is locked when the notice is already there."""
    if _told(cur, approval_id):
        return True
    cur.execute('SELECT order_number, state FROM sales_orders WHERE id=%s FOR SHARE', (order_id,))
    order = cur.fetchone()
    if not order or order['state'] != 'open' or ready_from_pallets.source_of(cur, order['order_number'])[1] != SHORT:
        return False
    _, _, _, status, snapshot, _ = pallet_entry.compare(cur, order_id)
    _, approval = _state(cur, order_id, status, snapshot)
    if not approval or approval['id'] != approval_id:
        return False                          # the order moved on: "print the papers" is no longer true
    if not _told(cur, approval_id):
        _tell_arturo(_API, cur, order_id, approval_id)
    return _told(cur, approval_id)


def recover_notices(cur, found):
    """`found`: [(order id, approval id)] seen on a look. Makes sure Arturo's notice exists for each
    (once: keyed by the approval). Orders are taken in id order, so two looks never wait on each other.
    Each in a savepoint: a look at an order never fails because of a notice. Returns True when every
    notice is on record (for one order: whether Arturo was told)."""
    if not found:
        return True

    def all_of_them():
        if not _can_tell(cur):
            return False
        return all([bool(order_notices._safely(cur, f'ship as it is {order_id}', lambda o=order_id, a=approval_id: _recover(cur, o, a)))
                    for order_id, approval_id in sorted(set(found))])
    return bool(order_notices._safely(cur, 'ship as it is notices', all_of_them))


def register_routes(app, api):
    global _API
    _API = api
    fail = pallet_entry.fail

    # Left out of the published API description on purpose: no GPT or connector may offer it.
    @app.post('/sales/orders/{order_id}/pallets/ship-as-is', status_code=201, include_in_schema=False)
    def order_pallet_ship_as_is(order_id: int, req: ShipAsIs, request: Request, _: bool = Depends(api.verify_api_key)):
        note = (req.note or '').strip() or None
        with api.get_transaction() as cur, order_notices.watch(api, cur, request, order_id=order_id):
            me = purchase_requests._me(api, request)
            who = purchase_requests.who(cur, me)
            if who not in APPROVERS:
                fail(403, 'SHIP_AS_IS_LUZ_MICHAEL_ONLY', 'Only Luz or Michael choose "ship as it is". Nothing was recorded.',
                     'Solo Luz o Michael eligen "enviar como está". No se registró nada.')
            if not active(cur):
                fail(409, 'SHIP_AS_IS_UNAVAILABLE', '"Ship as it is" is not switched on yet. Nothing was recorded.',
                     '"Enviar como está" aún no está activado. No se registró nada.')
            # The order row is held, so one change at a time reaches an order (the pallet saves hold it too).
            cur.execute('SELECT id, order_number, state FROM sales_orders WHERE id=%s FOR UPDATE', (order_id,))
            order = cur.fetchone()
            if not order:
                fail(404, 'ORDER_NOT_FOUND', 'FL cannot find this order. Nothing was recorded. Go back to the orders list and open it again.',
                     'FL no encuentra este pedido. No se registró nada. Vuelve a la lista de pedidos y ábrelo otra vez.')
            # The same click sent twice is one choice.
            cur.execute('SELECT sales_order_id, note, approved_by_actor_id FROM order_short_approvals WHERE client_request_id=%s',
                        (req.client_request_id,))
            before = cur.fetchone()
            if before:
                if tuple(before.values()) != (order_id, note, me['id']):
                    pallet_entry._used()
                return {'replayed': True, **pallet_entry.view(cur, order_id, me)}
            pallet_entry._open(order)
            if note and len(note) > 500:
                fail(422, 'NOTE_TOO_LONG', 'The note is too long (500 characters at most). Nothing was recorded. Shorten it and choose again.',
                     'La nota es demasiado larga (500 caracteres como máximo). No se registró nada. Acórtala y elige otra vez.')
            _, _, _, status, snapshot, _ = pallet_entry.compare(cur, order_id)
            if req.version != pallet_entry._version(snapshot):
                fail(409, 'PALLETS_CHANGED', 'The pallets or the order changed since this page was opened. Nothing was recorded. Refresh the page, look at what is missing again, and choose only if it is still right.',
                     'Las tarimas o el pedido cambiaron desde que se abrió esta página. No se registró nada. Actualiza la página, revisa otra vez lo que falta y elige solo si sigue siendo correcto.')
            confirmation, approval = _state(cur, order_id, status, snapshot)
            if ready_from_pallets.source_of(cur, order['order_number'])[1] != SHORT or not confirmation:
                said = order_status.WORDS['ready_short']         # the words of the one order status (card B27)
                fail(409, 'ORDER_NOT_READY_SHORT', f'This order is not "{said[0]}": there is nothing to decide. Nothing was recorded. Refresh the page.',
                     f'Este pedido no está "{said[1]}": no hay nada que decidir. No se registró nada. Actualiza la página.')
            # The same numbers can be confirmed again later, by someone else or with another note: the choice
            # answers the very confirmation the page showed.
            if req.confirmation_id != confirmation['id']:
                fail(409, 'SHORT_CONFIRMATION_CHANGED', 'Going out short was confirmed again since this page was opened. Nothing was recorded. Refresh the page, read the new confirmation, and choose only if it is still right.',
                     'La salida incompleta se confirmó otra vez desde que se abrió esta página. No se registró nada. Actualiza la página, lee la nueva confirmación y elige solo si sigue siendo correcto.')
            if _case(cur, order_id, confirmation, approval)[1]:
                fail(409, 'SHIP_AS_IS_NOT_NEEDED', 'This order was corrected at the door after its papers were printed: no office step is needed. Nothing was recorded. Arturo reprints and ships.',
                     'Este pedido se corrigió en la puerta después de imprimir sus papeles: no hace falta ningún paso de la oficina. No se registró nada. Arturo imprime de nuevo y envía.')
            if approval:
                fail(409, 'SHIP_AS_IS_ALREADY_CHOSEN', f'"Ship as it is" was already chosen for these pallets by {approval["by"]}. Nothing new was recorded. Refresh the page.',
                     f'"Enviar como está" ya fue elegido para estas tarimas por {approval["by"]}. No se registró nada nuevo. Actualiza la página.')
            cur.execute('''INSERT INTO order_short_approvals(sales_order_id, confirmation_id, approved_by_actor_id, note, client_request_id)
                           VALUES (%s,%s,%s,%s,%s) ON CONFLICT (client_request_id) DO NOTHING RETURNING id''',
                        (order_id, confirmation['id'], me['id'], note, req.client_request_id))
            saved = cur.fetchone()
            if not saved:
                pallet_entry._used()
            api._record_actor_write(cur, request, 'order_short_approvals', saved['id'])
            # The choice and Arturo's notice are one save: both are on record, or neither. A notice that
            # cannot be written refuses the choice, so it can be sent again.
            if _can_tell(cur):
                try:
                    _tell_arturo(api, cur, order_id, saved['id'])
                    told = _told(cur, saved['id'])
                except Exception:
                    logger.exception('SHIP_AS_IS_NOTICE_FAILED order=%s (nothing recorded)', order_id)
                    told = False
                if not told:
                    fail(503, 'SHIP_AS_IS_NOTICE_FAILED', "FL could not write Arturo's notice, so nothing was recorded. Choose \"Ship as it is\" again.",
                         'FL no pudo escribir el aviso para Arturo, así que no se registró nada. Elige "Enviar como está" otra vez.')
            return {'replayed': False, **pallet_entry.view(cur, order_id, me)}
