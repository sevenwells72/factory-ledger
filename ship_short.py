"""Ship and a short load (owner's decision of 2026-12-20, issue 496; no migration).

Two rules about recording a shipment of an order whose pallets hold less than the order:

1. Short and not confirmed: Ship is refused (`blocker`, `SHIP_SHORT_NOT_CONFIRMED`), on the draft and again
   at Record. Arturo confirms "going out short" on the Pallets page, one tap of his own, and ships; the
   truck waits for nobody. Asked only when the ticket ships what is on the pallets: a ticket that differs
   from the pallets is `pallet_entry.ship_check`'s (`SHIP_NOT_AS_PALLETS`), as before. Whether the load is
   short is `pallet_entry.compare`; whether a confirmation stands is `pallet_entry._confirmation` (the
   comparison that was confirmed, and no pallet line entered after it). On with the markers of 125 (pallet
   entry) and 130 (Ready from the pallets, where "going out short" counts); the office step (131) plays no
   part, because an office step answers a confirmation: a load nobody confirmed is never the office's.

2. Short, confirmed, and still waiting for the office's "Ship as it is" (`ready_short`: the papers were not
   printed before the shortage was known): Ship is NOT refused. The truck never waits for the office; FL
   flags rather than blocks. When the shipment is recorded, Luz and Michael get one notice that it shipped
   before the office chose (`waiting` is read before the shipment is posted, under the order lock;
   `shipped` writes the notice in the same save). Once for each shipment and each person, keyed by the
   shipment. A notice never stops the shipment: one that could not be written is logged and made later by
   `recover` (the next read of the orders list, or the weekday job) from what the ship ticket's answer
   kept (`FACT`) and the saved confirmation. On with the markers of 125, 130 and 131.

A shortage corrected at the door (`ready_short.at_door`) and one the office already answered are neither
case: they ship as before, with the notices they already have. On any fault reading the records (in a
savepoint) nothing is refused and nothing is told: the shipment goes on as before.
"""
import json
import logging

import order_notices
import pallet_entry
import person_notices
import ready_from_pallets
import ready_short

logger = logging.getLogger(__name__)

CODE = 'SHIP_SHORT_NOT_CONFIRMED'
REFUSED_EN = ('This order is going out short and that is not confirmed yet. Confirm it on the Pallets page, then ship. '
              'Nothing was recorded.')
REFUSED_ES = ('Este pedido sale incompleto y eso aún no está confirmado. Confírmalo en la página de Tarimas y luego envía. '
              'No se registró nada.')
KIND = 'order_shipped_before_choice'
FACT = 'shipped_before_office_choice'        # kept in the ship answer (and so in `write_tickets.response`)
RECOVERY_DAYS = 30


def blocker(cur, order_id, not_as_pallets=None):
    """Before a shipment of the order is prepared or recorded: None, or the blocker `SHIP_SHORT_NOT_CONFIRMED`.
    `not_as_pallets`: what `pallet_entry.ship_check` found for the same ticket; when the ticket is not what is
    on the pallets, that finding stands alone and nothing is asked here. Reads only, in a savepoint."""
    def work():
        if not_as_pallets or not ready_from_pallets.active(cur):
            return None
        _, _, _, status, snapshot, _ = pallet_entry.compare(cur, order_id)
        if status != 'short' or pallet_entry._confirmation(cur, order_id, status, snapshot):
            return None
        return {'code': CODE, 'message': REFUSED_EN, 'message_es': REFUSED_ES, 'link': order_notices.pallets_link(order_id)}
    return order_notices._safely(cur, f'SHIP_SHORT_CHECK_FAILED order {order_id}: the shipment goes on unchecked', work)


def waiting(cur, order_id):
    """Before the shipment is posted: the id of the "going out short" confirmation the office has not
    answered, when the order waits for "Ship as it is" at this moment; else None. "Waits" is exactly what
    locks the prints (`ready_short.print_locked`): open, Ready short, the confirmation stands, no choice
    answers it, not corrected at the door."""
    def work():
        if not ready_short.print_locked(cur, order_id):
            return None
        _, _, _, status, snapshot, _ = pallet_entry.compare(cur, order_id)
        confirmation = pallet_entry._confirmation(cur, order_id, status, snapshot)
        return confirmation['id'] if confirmation else None
    return order_notices._safely(cur, f'office step of order {order_id} before its shipment', work)


def _key(shipment_id):
    return f'{KIND}:{shipment_id}'


def _untold(cur, shipment_id):
    """The people (Luz, Michael) who can get a notice and have none yet for this shipment."""
    cur.execute('SELECT recipient_name FROM notices WHERE kind=%s AND source_key=%s', (KIND, _key(shipment_id)))
    told = {r['recipient_name'] for r in cur.fetchall()}
    return [name for name in ready_short.APPROVERS if name not in told and person_notices.recipient_actor(cur, name) is not None]


def _tell(api, cur, shipment_id, confirmation_id, who):
    """The notice to Luz and Michael. What was missing comes from the numbers stored with the confirmation
    (`ready_short.short_lines`), never a fresh comparison, so it reads the same when it is written late.
    Returns the people still without it."""
    cur.execute('''SELECT so.id, so.order_number FROM shipments s JOIN sales_orders so ON so.id=s.sales_order_id
                   JOIN order_pallet_confirmations k ON k.sales_order_id=so.id AND k.id=%s WHERE s.id=%s''',
                (confirmation_id, shipment_id))
    order = cur.fetchone()
    if not order:
        return _untold(cur, shipment_id)
    cur.execute('SELECT differences FROM order_pallet_confirmations WHERE id=%s', (confirmation_id,))
    was = cur.fetchone()['differences']
    short = ready_short.short_lines(cur, json.loads(was) if isinstance(was, str) else was)
    number = order['order_number']
    en = [f'{number} was shipped by {who} while it was still waiting for "Ship as it is". The load was short:']
    es = [f'{number} fue enviado por {who} mientras aún esperaba "Enviar como está". La carga salió incompleta:']
    en += [f'- {name}: {a}' for name, a, _ in short] + ['Nothing is blocked; check the shipment.']
    es += [f'- {name}: {b}' for name, _, b in short] + ['Nada está bloqueado; revisa el envío.']
    person_notices.notify(
        api, cur, to=list(ready_short.APPROVERS), kind=KIND, source_key=_key(shipment_id),
        subject=f'Shipped before the office chose: {number}', subject_es=f'Enviado antes de que la oficina eligiera: {number}',
        body='\n'.join(en), body_es='\n'.join(es), link=order_notices.order_link(order['id']))
    return _untold(cur, shipment_id)


def keep(result, confirmation_id, who):
    """The ship answer keeps the fact (`FACT`: the confirmation `waiting` answered before the posting, and who
    shipped), when there is one and a shipment was recorded. Returns the answer."""
    if confirmation_id and (result or {}).get('shipment_id'):
        result[FACT] = {'confirmation_id': confirmation_id, 'by': who}
    return result


def shipped(api, cur, confirmation_id, result, who):
    """After a ship ticket's shipment is recorded, in the same save: `keep`, then `tell`."""
    tell(api, cur, keep(result, confirmation_id, who))


def tell(api, cur, result):
    """After the shipment is recorded, in the same save: Luz and Michael are told when the ship answer keeps
    the fact. Nothing happens without it. Never raises and never undoes the shipment: a notice that could not
    be written is logged and made later by `recover`."""
    fact, shipment_id = (result or {}).get(FACT), (result or {}).get('shipment_id')
    if not fact or not shipment_id:
        return
    confirmation_id, who = fact['confirmation_id'], fact['by']
    untold = order_notices._safely(cur, f'shipped before the office chose, shipment {shipment_id}',
                                   lambda: _tell(api, cur, shipment_id, confirmation_id, who))
    if untold or untold is None:
        logger.warning('SHIPPED_BEFORE_CHOICE_NOTICE_MISSING shipment=%s confirmation=%s: it is written on a later read '
                       'or by the weekday job', shipment_id, confirmation_id)


def recover(api, cur):
    """Write the notices that are missing, for the shipments of the last RECOVERY_DAYS days whose answer kept
    the fact: the answer of the ship ticket (`write_tickets.response`) or, for a direct ship route, its retry
    receipt (`ship_order_commit_receipts.response_json`, migration 088). Only for a shipment that still stands:
    one that was voided since gets no late "was shipped" notice. Nothing but notices is written. Each in a
    savepoint; a read of the orders list never fails because of it. Returns how many shipments got a notice."""
    def work():
        if not ready_short.active(cur) or not person_notices.active(cur):
            return 0
        cur.execute("SELECT to_regclass('public.ship_order_commit_receipts') IS NOT NULL AS direct")
        direct = (' UNION ALL SELECT r.shipment_id, (r.response_json -> %s)::jsonb FROM ship_order_commit_receipts r'
                  if cur.fetchone()['direct'] else '')
        cur.execute(f'''SELECT DISTINCT ON (s.id) s.id, f.fact FROM shipments s
                       JOIN (SELECT sh.id AS shipment_id, (w.response -> %s)::jsonb AS fact FROM shipments sh
                             JOIN write_tickets w ON w.id = sh.ticket_id AND w.status = 'committed'{direct}) f ON f.shipment_id = s.id
                       WHERE s.created_at > now() - make_interval(days => %s) AND f.fact IS NOT NULL
                         AND EXISTS (SELECT 1 FROM shipment_lines sl JOIN ledger_current_transactions t
                                       ON t.id = sl.transaction_id AND t.effective_status = 'posted' WHERE sl.shipment_id = s.id)
                         AND (SELECT count(*) FROM notices n WHERE n.kind = %s AND n.source_key = %s || s.id) < %s
                       ORDER BY s.id''', (FACT, *([FACT] if direct else []), RECOVERY_DAYS, KIND, KIND + ':', len(ready_short.APPROVERS)))
        made = 0
        for row in cur.fetchall():
            fact = json.loads(row['fact']) if isinstance(row['fact'], str) else row['fact']

            def one(row=row, fact=fact):
                before = len(_untold(cur, row['id']))
                return bool(before) and len(_tell(api, cur, row['id'], int(fact['confirmation_id']), fact.get('by') or 'Factory Ledger')) < before
            made += bool(order_notices._safely(cur, f"shipped before the office chose, shipment {row['id']}", one))
        return made
    return order_notices._safely(cur, 'shipped before the office chose notices', work) or 0
