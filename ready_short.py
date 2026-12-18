""""Ready, short": the office chooses "ship as it is" (migration 131; card B65).

After card B11 an order whose pallets are short, and whose shortage Arturo or Michael confirmed,
is Ready with `ready_source='pallets_short'`, and Luz is told what is missing. This module adds:

* Luz's (or Michael's) decision: "ship as it is", one row in `order_short_approvals`. It answers one
  "going out short" confirmation, and a confirmation belongs to one exact comparison of the pallets
  with the order (`pallet_entry`). When the pallets or the order change, that confirmation no longer
  covers them, so the approval no longer applies; a new confirmation needs a new approval. Nothing is
  ever edited or deleted.
* The print lock: while such an order waits for the office, its packing slip is refused
  (`main.py::generate_packing_slip` asks `print_locked`). Only printing is locked. Recording the
  shipment stays possible: the floor is never blocked by a missing office click. The signed slip
  link of a shipment already recorded is not locked either.
* The notice to Arturo when the office has chosen: print the papers now.

"Waiting" means: the order is open, its Ready is `pallets_short`, the confirmation still covers the
comparison of this moment, and no approval answers that confirmation.

Off until the markers of 125 (pallet entry), 130 (Ready from the pallets) and 131 all exist. While
off, everything behaves as before: no lock, no button, no extra words.
"""
from typing import Optional

from fastapi import Depends, Request
from pydantic import BaseModel, Field

import order_notices
import pallet_entry
import person_notices
import purchase_requests
import ready_from_pallets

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
    cur.execute(f'''SELECT v.id, v.note, v.approved_at, {pallet_entry._name('a')} AS name FROM order_short_approvals v
                    JOIN actors a ON a.id=v.approved_by_actor_id WHERE v.confirmation_id=%s''', (confirmation_id,))
    row = cur.fetchone()
    return {'by': row['name'], 'at': row['approved_at'].isoformat(), 'note': row['note']} if row else None


def _state(cur, order_id, status, snapshot):
    """(the confirmation that covers this comparison or None, the approval that answers it or None)."""
    confirmation = pallet_entry._confirmation(cur, order_id, status, snapshot)
    return confirmation, (_approval(cur, confirmation['id']) if confirmation else None)


def of_order(cur, order_id, order_state, ready_source):
    """For an order FL already knows to be Ready short (the rule is on): {'short_waiting', 'short_approval'}."""
    if order_state != 'open' or ready_source != SHORT:
        return {'short_waiting': False, 'short_approval': None}
    _, _, _, status, snapshot, _ = pallet_entry.compare(cur, order_id)
    confirmation, approval = _state(cur, order_id, status, snapshot)
    return {'short_waiting': bool(confirmation and not approval), 'short_approval': approval}


def for_page(cur, order, me, status, snapshot, ready_source):
    """What the Pallets page needs, from the comparison `pallet_entry.view` already made.
    `short_approver`: the person looking is one of the two who choose (Luz or Michael)."""
    off = {'ready_short_approval': False, 'short_waiting': False, 'short_approval': None,
           'short_approver': False, 'can_approve_short': False}
    if not active(cur):
        return off
    approver = purchase_requests.who(cur, me) in APPROVERS
    if order['state'] != 'open' or ready_source != SHORT:
        return {**off, 'ready_short_approval': True, 'short_approver': approver}
    confirmation, approval = _state(cur, order['id'], status, snapshot)
    waiting = bool(confirmation and not approval)
    return {'ready_short_approval': True, 'short_waiting': waiting, 'short_approval': approval,
            'short_approver': approver, 'can_approve_short': waiting and approver}


def print_locked(cur, order_id):
    """True while an open "Ready, short" order waits for the office: its packing slip is not printed."""
    if not active(cur):
        return False
    cur.execute('''SELECT so.state, f.ready_source FROM sales_orders so
                   JOIN sales_order_flags f ON f.so_number=so.order_number AND f.ready WHERE so.id=%s''', (order_id,))
    row = cur.fetchone()
    return bool(row) and of_order(cur, order_id, row['state'], row['ready_source'])['short_waiting']


def ready_notice(cur, order_id):
    """For Luz's "Ready, going out short" notice: (English sentence, Spanish sentence, link), or None while off."""
    if not active(cur):
        return None
    _, _, _, status, snapshot, _ = pallet_entry.compare(cur, order_id)
    _, approval = _state(cur, order_id, status, snapshot)
    link = f'pallets.html?order={int(order_id)}'
    if approval:
        # The order was changed and changed back: the earlier choice answers this same confirmation.
        return (f'"Ship as it is" was already chosen for these pallets by {approval["by"]}. The papers can be printed.',
                f'"Enviar como está" ya fue elegido para estas tarimas por {approval["by"]}. Los papeles se pueden imprimir.', link)
    return ('Nothing can be printed until you choose "Ship as it is" on the Pallets page of this order.',
            'No se puede imprimir nada hasta que elijas "Enviar como está" en la página de Tarimas de este pedido.', link)


class ShipAsIs(BaseModel):
    note: Optional[str] = Field(default=None, max_length=2000)
    version: str = Field(..., min_length=1, max_length=64)      # the comparison the person saw
    client_request_id: str = Field(..., min_length=8, max_length=100)


def _tell_arturo(api, cur, order_id, approval_id, who, note):
    """One notice for each approval: the office chose, print the papers now."""
    order = order_notices.snapshot(cur, order_id)
    if not order:
        return
    label, place = order_notices._label(order), f"{order['customer']}, {order['order_number']}"
    short, _ = ready_from_pallets.missing(cur, order_id)
    en = [f'{who} chose ship as it is for order {label}. Print the papers now.']
    es = [f'{who} eligió enviar como está el pedido {label}. Imprime los papeles ahora.']
    if note:
        en.append(f'Note: {note}')
        es.append(f'Nota: {note}')
    en += ['Missing on the pallets:'] + [f'- {name}: {a}' for name, a, _ in short]
    es += ['Falta en las tarimas:'] + [f'- {name}: {b}' for name, _, b in short]
    person_notices.notify(
        api, cur, to=['Arturo'], kind='order_short_approved', source_key=f'order_short_approved:{approval_id}',
        subject=f'Ship as it is, print the papers: {place}', subject_es=f'Enviar como está, imprime los papeles: {place}',
        body='\n'.join(en), body_es='\n'.join(es), link=order_notices.order_link(order_id))


def register_routes(app, api):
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
                fail(409, 'ORDER_NOT_READY_SHORT', 'This order is not "Ready, short": there is nothing to decide. Nothing was recorded. Refresh the page.',
                     'Este pedido no está "Listo, incompleto": no hay nada que decidir. No se registró nada. Actualiza la página.')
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
            # In a savepoint: a notice that cannot be prepared never undoes the choice.
            order_notices._safely(cur, f'ship as it is {order_id}',
                                  lambda: _tell_arturo(api, cur, order_id, saved['id'], who, note))
            return {'replayed': False, **pallet_entry.view(cur, order_id, me)}
