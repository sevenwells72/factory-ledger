"""Lot holds (migration 105; requirements card 02.5, build list B02/B23).

Owner decision (2026-12-03): a Sunshine or Setton batch made with oats that are
not Yoshon (extra-kosher) is SAVED as it happened, put ON HOLD, and Michael is
emailed at once. Before this, FL refused the batch unless someone typed an
override (migration 101). Refusing a batch that was physically made lost the
record; holding it keeps the record and stops the product from shipping.

What a hold does
  * The make (or pack) posts normally: stock, traceability and receipt as usual.
  * The output lot gets a `lot_holds` row (reason KOSHER_OATS_NOT_YASHAN), an
    open KOSHER_OATS_HOLD exception on Michael's review list, and one owner email
    (adjustment_alerts kind 'kosher_oats_hold').
  * A make or pack that consumes a held lot carries the hold to its own output
    lot (`root_hold_id` = the original hold), so packing a held batch gives a
    held finished lot, never a free one.
  * A held lot cannot ship: every ship and allocation path leaves it out of
    oldest-first picks (`kosher_tiers.sale_lots`), an explicit pick is refused
    with a plain message (`refuse`), and the database refuses a ship line on it
    as the backstop (trigger `lot_hold_ship_guard`).
  * Michael releases it by resolving the KOSHER_OATS_HOLD exception as
    'released' with a note. That releases the original hold and every hold
    carried from it. Rows are never deleted.

Where people see it: lot pickers and receipts (`mark`), every list that names a
lot (`flag`: Today's entries, dashboard search, the lot panel, Daily Entries,
Ledger History), the Ship lot choice (`held_lots`), and the hold's whole story,
release included, on receipts and the trace report (`history`, `receipt_holds`).

Putting a batch back on hold (migration 112; Michael, 2026-12-15)
  * After a hold was released, the owner may put the batch back on hold with a
    required note (`rehold`). That is a NEW hold (reason OWNER_REHOLD) on the
    batch lot and on every lot made or packed from it so far, whatever stock
    they still have; the released holds stay as they were. Michael gets a
    LOT_REHOLD item on his review list; resolving it as 'released' with a note
    releases the re-hold everywhere, as for the first hold.
  * Nothing already recorded changes. Stock already shipped stays shipped (the
    re-hold names those shipments so Michael can follow up with the customer).
    Packed stock still on hand is held and cannot ship. A make or pack from a
    re-held lot carries the hold forward, as with any hold.
  * Owner only (action `rehold_lot`), enforced on the server. Michael's name
    button is enough, for this and for the release; with migration 113 both
    need the choice of who is pressing (owner_press.py).

A third kind of hold (reason WRONG_LOT_CORRECTION, migration 119) is placed by
wrong_lot_holds.py after a wrong-lot correction, "certain" or only "possible". It is
kept, carried, shown and released here like the others; its own words are in `detail`.

Off until migration 105's marker exists: every function is a no-op and the
wrong-oats batch is refused as before. Re-holding is off until 112's marker
exists. The caller owns the transaction.
"""
from fastapi import HTTPException
import psycopg2
import psycopg2.errors
from psycopg2.extras import Json

import owner_press
import packing_day
import permissions

MARKER = '105_lot_holds'
REASON = 'KOSHER_OATS_NOT_YASHAN'
EXCEPTION_KIND = 'KOSHER_OATS_HOLD'
RELEASED = 'released'
WARNING_CODE = 'KOSHER_OATS_HOLD'
REHOLD_MARKER = '112_lot_rehold'
REHOLD_REASON = 'OWNER_REHOLD'
REHOLD_KIND = 'LOT_REHOLD'
CORRECTION_REASON = 'WRONG_LOT_CORRECTION'      # 119 (wrong_lot_holds.py)
CORRECTION_KIND = 'WRONG_LOT_HOLD'
HOLD_KINDS = (EXCEPTION_KIND, REHOLD_KIND, CORRECTION_KIND)      # review items that release holds
REHOLD_NOTE_MIN = 5


def active(cur):
    cur.execute('SELECT 1 FROM migration_markers WHERE name=%s', (MARKER,))
    return cur.fetchone() is not None


def rehold_active(cur):
    if not active(cur):
        return False
    cur.execute('SELECT 1 FROM migration_markers WHERE name=%s', (REHOLD_MARKER,))
    return cur.fetchone() is not None


def _why(holds):
    """Why these lots are held, in plain words (EN, ES)."""
    mine = [h for h in holds if h.get('reason_code') == CORRECTION_REASON and h.get('short')]
    others = [h for h in holds if h not in mine]
    if mine:
        words = [(h['short'], h['short_es']) for h in mine] + ([_why(others)] if others else [])
        words = list(dict.fromkeys(words))
        return '; '.join(w[0] for w in words), '; '.join(w[1] for w in words)
    if any(h.get('reason_code') == REHOLD_REASON for h in holds):
        return 'put back on hold by Michael', 'puesto de nuevo en retención por Michael'
    return 'made with oats that are not Yoshon', 'hecho con avena que no es Yoshon'


def open_holds(cur, lot_ids):
    """{lot_id: [open hold rows]} for these lots (empty before 105)."""
    ids = sorted({int(i) for i in lot_ids if i is not None})
    if not ids or not active(cur):
        return {}
    cur.execute('''SELECT h.id,h.lot_id,h.reason_code,COALESCE(h.root_hold_id,h.id) AS root_id,h.transaction_id,h.held_at,
                          root.detail->>'short' AS short, root.detail->>'short_es' AS short_es,
                          root.detail->>'certainty' AS certainty
                   FROM lot_holds h LEFT JOIN lot_holds root ON root.id=COALESCE(h.root_hold_id,h.id)
                   WHERE h.lot_id=ANY(%s) AND h.released_at IS NULL ORDER BY h.id''', (ids,))
    found = {}
    for row in cur.fetchall():
        found.setdefault(row['lot_id'], []).append(dict(row))
    return found


def flag(cur, rows, id_key='lot_id'):
    """Set on_hold=True on every row whose lot is on hold: ledger lines, search
    results, list rows. A row with no hold is left exactly as it was, so answers
    for everything else keep their earlier shape. Returns the rows.

    A hold from a wrong-lot correction (119) also says why, and whether it is only possible."""
    rows = [row for row in rows if isinstance(row, dict)]
    held = open_holds(cur, [row.get(id_key) for row in rows])
    for row in rows:
        if row.get(id_key) in held:
            _mark_row(row, held[row[id_key]])
    return rows


def _mark_row(row, holds):
    row['on_hold'] = True
    if any(h['reason_code'] == CORRECTION_REASON for h in holds):
        row['hold_why'], row['hold_why_es'] = _why(holds)
        # Only possible: nothing certain holds this lot.
        row['hold_possible'] = all(h['certainty'] == 'possible' for h in holds)


def flag_pairs(cur, pairs):
    """flag() for rows that do not carry their lot id: pairs of (lot_id, row). Only
    on_hold=True is ever added, so the id stays out of the answer and a row with no
    hold keeps its earlier shape."""
    pairs = [(lot_id, row) for lot_id, row in pairs]
    held = open_holds(cur, [lot_id for lot_id, _ in pairs])
    for lot_id, row in pairs:
        if lot_id in held:
            _mark_row(row, held[lot_id])


def mark(cur, lots, id_key='id'):
    """Flag held lots in place for screens: on_hold=True (and status 'on_hold' where a
    status is shown), so a held lot never looks Active. Returns the lots."""
    for lot in flag(cur, lots, id_key):
        if lot.get('on_hold') and 'status' in lot:
            lot['status'] = 'on_hold'
    return lots


_HISTORY = '''SELECT h.id AS hold_id, h.lot_id, l.lot_code, p.name AS product_name, h.reason_code,
                    h.root_hold_id IS NOT NULL AS carried, h.held_at, ha.name AS held_by,
                    h.released_at, ra.name AS released_by, h.release_note,
                    COALESCE(h.detail->>'note', root.detail->>'note') AS hold_note,   -- a later pack: the root's note
                    EXISTS (SELECT 1 FROM lot_holds live WHERE live.lot_id=h.lot_id
                            AND live.released_at IS NULL) AS on_hold,
                    -- 119: the words of the correction that put it there (a pack made later carries the root's)
                    COALESCE(h.detail->>'why', root.detail->>'why') AS why,
                    COALESCE(h.detail->>'why_es', root.detail->>'why_es') AS why_es,
                    COALESCE(h.detail->>'certainty', root.detail->>'certainty') AS certainty
             FROM lot_holds h JOIN lots l ON l.id = h.lot_id JOIN products p ON p.id = l.product_id
             LEFT JOIN actors ha ON ha.id = h.held_by_actor_id
             LEFT JOIN actors ra ON ra.id = h.released_by_actor_id
             LEFT JOIN lot_holds root ON root.id = h.root_hold_id'''


def history(cur, lot_ids):
    """Every hold ever placed on these lots, open and released, oldest first: lot,
    when and by whom it was held, and when, by whom and with what note it was
    released. Empty before 105. Receipts and the trace report print this, so a
    released hold is shown as released instead of disappearing."""
    ids = sorted({int(i) for i in lot_ids if i is not None})
    if not ids or not active(cur):
        return []
    cur.execute(_HISTORY + ' WHERE h.lot_id = ANY(%s) ORDER BY h.id', (ids,))
    return _told(cur, cur.fetchall())


def _told(cur, rows):
    """History rows for a screen: the 119 words only where a correction placed the hold."""
    rows = [{k: v for k, v in row.items() if v is not None or k not in ('why', 'why_es', 'certainty')} for row in rows]
    return owner_press.for_holds(cur, rows)


def _root(cur, exception):
    """The root hold a review item opened (None when there is none): the wrong-oats hold of
    a KOSHER_OATS_HOLD item, or the re-hold a LOT_REHOLD item names. A batch put back on hold
    has a second root on the same lot and transaction, so the reason tells them apart."""
    if exception.get('kind') in (REHOLD_KIND, CORRECTION_KIND):
        hold_id = (exception.get('detail') or {}).get('hold_id')
        return int(hold_id) if hold_id is not None else None
    cur.execute('SELECT id FROM lot_holds WHERE transaction_id=%s AND root_hold_id IS NULL AND lot_id=%s '
                'AND reason_code=%s', (exception['transaction_id'], exception['lot_id'], REASON))
    row = cur.fetchone()
    return row['id'] if row else None


def receipt_holds(cur, ticket, lot_ids):
    """The holds one receipt shows (empty before 105).

    A Make, Pack or any other receipt that names lots: every hold on those lots,
    so after a release the receipt says who released it, when, and the note.
    The receipt of the release itself: the hold that review item opened and every
    hold carried from it, with the typed release note."""
    if not active(cur):
        return []
    exception_id = (ticket.get('payload') or {}).get('exception_id') if ticket.get('action') == 'resolve_exception' else None
    if exception_id is not None:
        cur.execute('SELECT kind, transaction_id, lot_id, detail FROM exceptions WHERE id=%s AND kind=ANY(%s)',
                    (exception_id, list(HOLD_KINDS)))
        exception = cur.fetchone()
        root = _root(cur, exception) if exception else None
        if root is not None:
            cur.execute(_HISTORY + ' WHERE h.id = %s OR h.root_hold_id = %s ORDER BY h.id', (root, root))
            return _told(cur, cur.fetchall())
    if ticket.get('action') == 'adjust' and ticket.get('id') is not None:
        # 119: the receipt of a wrong-lot correction shows the holds it placed, on whatever lots.
        cur.execute(_HISTORY + ''' WHERE h.lot_id = ANY(%s) OR h.transaction_id IN (
                        SELECT id FROM transactions WHERE ticket_id=%s AND type='adjust') ORDER BY h.id''',
                    (sorted({int(i) for i in lot_ids if i is not None}), ticket['id']))
        return _told(cur, cur.fetchall())
    return history(cur, lot_ids)   # any other receipt, other review items included


def held_lots(api, cur, product_id):
    """Held lots of this product that still have stock: [{lot_id, lot_code, on_hand_lb}],
    oldest first; [] before 105. The Ship screen lists them as not shippable, so a
    held lot is never silently missing from the lot choice."""
    if not active(cur):
        return []
    cur.execute('''SELECT DISTINCT l.id, l.lot_code FROM lot_holds h JOIN lots l ON l.id = h.lot_id
                   WHERE h.released_at IS NULL AND l.product_id = %s ORDER BY l.id''', (product_id,))
    lots = []
    for row in cur.fetchall():
        on_hand = float(api.lot_on_hand(cur, row['id']) or 0)
        if on_hand > 0.005:
            lots.append({'lot_id': row['id'], 'lot_code': row['lot_code'], 'on_hand_lb': on_hand})
    for lot in flag(cur, lots):
        lot.pop('on_hold', None)        # every lot here is held; only the 119 words are news
    return lots


def held_stock(api, cur, product_id):
    """(lb on hand in held lots of this product, their lot codes); (0.0, []) before 105."""
    lots = held_lots(api, cur, product_id)
    return sum(lot['on_hand_lb'] for lot in lots), [lot['lot_code'] for lot in lots]


def exclude(cur, lots, id_key='lot_id'):
    """Drop held lots from a list of lot rows (ship/allocation oldest-first picks)."""
    lots = list(lots)
    held = open_holds(cur, [lot.get(id_key) for lot in lots])
    return [lot for lot in lots if lot.get(id_key) not in held] if held else lots


class BlockedShipment(HTTPException):
    def __init__(self, detail, holds):
        super().__init__(409, detail)
        self.roots = sorted({h['root_id'] for rows in holds.values() for h in rows})


def notify_blocked(api, exc):
    # The failed posting has rolled back. A separate transaction keeps the
    # notice, and a retry against the same hold cannot send a second email.
    import logging
    import person_notices
    try:
        with api.get_transaction() as cur:
            queue_blocked(api, cur, exc)
    except Exception:
        logging.exception('Could not notify Michael about blocked shipment')


def queue_blocked(api, cur, exc):
    import person_notices
    for root in exc.roots:
        person_notices.notify(api, cur, to=['Michael'], kind='held_ship_attempt',
            source_key=f'held_ship_attempt:{root}', subject='Shipment blocked by a batch hold',
            body=exc.detail['message'], subject_es='Envío bloqueado por una retención',
            body_es=exc.detail['message_es'], link='exceptions.html')


def refuse(cur, lot_ids):
    """409 LOT_ON_HOLD when any of these lots is on hold (an explicit ship pick)."""
    held = open_holds(cur, lot_ids)
    if not held:
        return
    cur.execute('SELECT l.id,l.lot_code,p.name FROM lots l JOIN products p ON p.id=l.product_id WHERE l.id=ANY(%s)',
                (sorted(held),))
    names = ', '.join(f"{r['name']} lot {r['lot_code']}" for r in cur.fetchall())
    en, es = _why([h for rows in held.values() for h in rows])
    raise BlockedShipment({
        'error_code': 'LOT_ON_HOLD', 'lot_ids': sorted(held),
        'message': f'{names} is on hold ({en}). It cannot ship until Michael '
                   'releases it. Nothing was recorded. Choose another lot.',
        'message_es': f'{names} está retenido ({es}). No se puede enviar hasta que '
                      'Michael lo libere. No se registró nada. Elige otro lote.'}, held)


CARRY_WARNING_CODE = 'PACKED_LOT_WILL_BE_HELD'


def carry_warning(cur, lot_ids):
    """The acknowledgement before packing from a held batch: the packed lot is held too."""
    held = open_holds(cur, lot_ids)
    if not held:
        return None
    cur.execute('SELECT lot_code FROM lots WHERE id=ANY(%s) ORDER BY id', (sorted(held),))
    codes = ', '.join(r['lot_code'] for r in cur.fetchall())
    en, es = _why([h for rows in held.values() for h in rows])
    return {'code': CARRY_WARNING_CODE, 'requires_ack': True, 'lot_ids': sorted(held),
            'message': f'Batch lot {codes} is ON HOLD ({en}). The packed lot will be '
                       'put ON HOLD too and cannot ship until Michael releases it.',
            'message_es': f'El lote de producción {codes} está RETENIDO ({es}). El lote '
                          'empacado también quedará RETENIDO y no se puede enviar hasta que Michael lo libere.'}


def draft_warning(violations):
    """The acknowledgement a worker sees before saving a batch that will be held."""
    if not violations:
        return None
    import kosher_oats
    en = ' '.join(kosher_oats.describe(v) for v in violations)
    es = ' '.join(kosher_oats.describe(v, 'es') for v in violations)
    return {'code': WARNING_CODE, 'requires_ack': True, 'violations': violations,
            'message': f'Wrong oats: {en} The batch will be saved and put ON HOLD. Michael is emailed at once. '
                       'It cannot ship until Michael releases it.',
            'message_es': f'Avena equivocada: {es} La tanda se guarda y queda RETENIDA. Se avisa a Michael por correo '
                          'de inmediato. No se puede enviar hasta que Michael la libere.'}


def _insert(cur, lot_id, transaction_id, actor_id, detail, root_hold_id=None, reason=REASON):
    cur.execute('''INSERT INTO lot_holds(lot_id,reason_code,root_hold_id,transaction_id,detail,held_by_actor_id)
                   VALUES (%s,%s,%s,%s,%s,%s)
                   ON CONFLICT (lot_id, COALESCE(root_hold_id, id)) DO NOTHING RETURNING id''',
                (lot_id, reason, root_hold_id, transaction_id, Json(detail), actor_id))
    row = cur.fetchone()
    return row['id'] if row else None


def after_post(api, cur, *, action, product, transaction_id, output_lot_id, request, ticket_id=None,
               receipt_number=None, exclude_product_ids=()):
    """Inside the posting transaction, after the lines are written and before the
    kosher override check. Places the wrong-oats hold on the output lot (with its
    exception and email), and carries any hold from a consumed lot. Returns the
    response block, or None when nothing is held."""
    if output_lot_id is None or not active(cur):
        return None
    import kosher_oats
    actor_id = api._entered_by_actor_id(request)
    violations = kosher_oats.hold_violations(
        kosher_oats.posted_violations(cur, product, transaction_id, exclude_product_ids=exclude_product_ids))
    placed = None
    if violations:
        placed = _place(api, cur, action=action, product=product, transaction_id=transaction_id,
                        output_lot_id=output_lot_id, violations=violations, actor_id=actor_id,
                        operator_id=api._operator_id(request), ticket_id=ticket_id, receipt_number=receipt_number)
    carried = _carry(cur, transaction_id, output_lot_id, actor_id)
    if not placed and not carried:
        return None
    return {'on_hold': True, 'lot_id': output_lot_id, 'hold': placed, 'carried_from': carried,
            'message': 'Saved and put ON HOLD: it cannot ship until Michael releases it.'
                       + (' Michael was emailed.' if placed and placed['owner_email'] == 'queued' else ''),
            'message_es': 'Guardado y RETENIDO: no se puede enviar hasta que Michael lo libere.'
                          + (' Se avisó a Michael por correo.' if placed and placed['owner_email'] == 'queued' else '')}


def _place(api, cur, *, action, product, transaction_id, output_lot_id, violations, actor_id, operator_id,
           ticket_id, receipt_number):
    pounds = round(sum(float(v.get('quantity_lb') or 0) for v in violations), 4)
    detail = {'action': action, 'violations': violations, 'held_lb': pounds, 'operator_id': operator_id}
    hold_id = _insert(cur, output_lot_id, transaction_id, actor_id, detail)
    cur.execute('SELECT created_at FROM transactions WHERE id=%s', (transaction_id,))
    opened_at = cur.fetchone()['created_at']
    cur.execute('''INSERT INTO exceptions(kind,status,severity,product_id,lot_id,transaction_id,receipt_number,
                       ticket_id,detail,owner_actor_id,opened_at)
                   VALUES (%s,'open','warn',%s,%s,%s,%s,%s,%s,%s,%s)
                   ON CONFLICT (transaction_id) WHERE kind='KOSHER_OATS_HOLD' DO NOTHING RETURNING id''',
                (EXCEPTION_KIND, product['id'], output_lot_id, transaction_id, receipt_number, ticket_id,
                 Json(dict(detail, hold_id=hold_id, product_name=product['name'], actor_id=actor_id,
                           message='Made with oats that are not Yoshon. On hold until released.',
                           message_es='Hecho con avena que no es Yoshon. Retenido hasta que se libere.')),
                 permissions.owner_actor_id(cur), opened_at))
    exception = cur.fetchone()
    import adjustment_alerts
    emailed = adjustment_alerts.queue_kosher_oats_hold(api, cur, transaction_id, action, pounds)
    return {'hold_id': hold_id, 'reason': REASON, 'violations': violations, 'held_lb': pounds,
            'exception_id': exception['id'] if exception else None,
            'owner_email': 'queued' if emailed else 'manual_check'}


def _carry(cur, transaction_id, output_lot_id, actor_id):
    """Holds on lots this transaction consumed follow to its output lot."""
    query = '''SELECT DISTINCT h.lot_id,COALESCE(h.root_hold_id,h.id) AS root_id,root.reason_code
                   FROM transaction_lines tl JOIN lot_holds h ON h.lot_id=tl.lot_id AND h.released_at IS NULL
                   JOIN lot_holds root ON root.id=COALESCE(h.root_hold_id,h.id) AND root.released_at IS NULL
                   WHERE tl.transaction_id=%s AND (tl.quantity_lb<0 OR ''' + packing_day.PARTIAL_LINE + ''') AND tl.lot_id<>%s
                   ORDER BY root_id,h.lot_id'''
    args = (transaction_id, output_lot_id)
    cur.execute(query, args)
    roots = sorted({row['root_id'] for row in cur.fetchall()})
    if not roots:
        return []
    _lock_roots(cur, roots)
    # A release may have committed while we waited. Read again under the root
    # locks; release cannot miss a child inserted before these locks are freed.
    cur.execute(query, args)
    carried = []
    for row in cur.fetchall():
        if _insert(cur, output_lot_id, transaction_id, actor_id, {'carried_from_lot_id': row['lot_id']},
                   root_hold_id=row['root_id'], reason=row['reason_code']):
            carried.append({'from_lot_id': row['lot_id'], 'root_hold_id': row['root_id']})
    return carried


def _lock_roots(cur, roots):
    cur.execute('SELECT id FROM lot_holds WHERE id=ANY(%s) ORDER BY id FOR UPDATE', (roots,))
    cur.fetchall()


def release(cur, exception, actor_id, note):
    """Release the hold an exception opened, and every hold carried from it."""
    root = _root(cur, exception)
    if root is None:
        return {'root_hold_id': None, 'released_lot_ids': []}
    _lock_roots(cur, [root])
    cur.execute('''UPDATE lot_holds SET released_at=clock_timestamp(),released_by_actor_id=%s,release_note=%s
                   WHERE (id=%s OR root_hold_id=%s) AND released_at IS NULL RETURNING lot_id''',
                (actor_id, note, root, root))
    return {'root_hold_id': root, 'released_lot_ids': sorted(r['lot_id'] for r in cur.fetchall())}


# ── Putting a released batch back on hold (migration 112) ─────────────────────────

def _rehold_fail(status, code, en, es, **extra):
    raise HTTPException(status, {'error_code': code, 'message': en, 'message_es': es, **extra})


def _released_item(cur, exception_id, lock=False):
    """The released hold review item a re-hold starts from, checked; 4xx otherwise."""
    cur.execute('SELECT id,kind,status,resolution_kind,transaction_id,lot_id,product_id,receipt_number,detail '
                'FROM exceptions WHERE id=%s' + (' FOR UPDATE' if lock else ''), (exception_id,))
    item = cur.fetchone()
    if not item or item['kind'] not in HOLD_KINDS:
        _rehold_fail(404, 'HOLD_ITEM_NOT_FOUND', 'FL cannot find a released hold with this number. Refresh Released holds and check the number.',
                     'FL no encuentra una retención liberada con este número. Actualiza la lista de retenciones liberadas y revisa el número.')
    if item['status'] != 'resolved' or item['resolution_kind'] != RELEASED:
        _rehold_fail(409, 'HOLD_NOT_RELEASED', 'The batch is still on hold. Keep it out of shipments and check its current hold details.',
                     'La tanda sigue retenida. No la envíes y revisa los datos de la retención actual.')
    root = _root(cur, item)
    if root is None:
        _rehold_fail(409, 'HOLD_ITEM_NOT_FOUND', 'This review item has no hold on record. Check the batch number and open its hold history.',
                     'No hay una retención registrada para este caso. Revisa el número de tanda y abre el historial de retenciones.')
    return dict(item), root


def _batch_lot(cur, root):
    cur.execute('SELECT lot_id, transaction_id FROM lot_holds WHERE id=%s', (root,))
    return cur.fetchone()


def _later_rehold(cur, batch_lot_id, root):
    """A re-hold of this batch placed after this item (open or released): re-hold from the latest one."""
    cur.execute('SELECT id FROM lot_holds WHERE lot_id=%s AND root_hold_id IS NULL AND reason_code=%s AND id>%s '
                'ORDER BY id DESC LIMIT 1', (batch_lot_id, REHOLD_REASON, root))
    row = cur.fetchone()
    return row['id'] if row else None


def rehold_plan(api, cur, exception_id, lock=False):
    """What putting this batch back on hold would do: the batch lot and every lot made or
    packed from it so far (posted makes and packs, voided ones left out), with what each
    still has on hand and what already shipped from it. Read-only."""
    if not rehold_active(cur):
        _rehold_fail(409, 'REHOLD_NOT_AVAILABLE', 'FL cannot put this batch back on hold here. Keep it separate and contact the owner before shipping.',
                     'Aquí no se puede volver a retener esta tanda. Mantenla separada y consulta al dueño antes de enviarla.')
    item, root = _released_item(cur, exception_id, lock=lock)
    batch = _batch_lot(cur, root)
    later = _later_rehold(cur, batch['lot_id'], root)
    if later is not None:
        cur.execute('SELECT id FROM exceptions WHERE kind=%s AND (detail->>%s)::bigint=%s', (REHOLD_KIND, 'hold_id', later))
        newer = cur.fetchone()
        _rehold_fail(409, 'REHOLD_NEWER_ITEM', 'This batch was put back on hold again later. Use that newer item.',
                     'Esta tanda se volvió a retener después. Usa ese elemento más reciente.',
                     exception_id=newer['id'] if newer else None)
    import lot_trace
    import wrong_lot_holds
    # 118: a "possible" link never widens a hold. 119: a correction that names both lots and the entry is followed.
    graph = lot_trace.forward(cur, batch['lot_id'], api, corrections=wrong_lot_holds.certain_links(api, cur))
    produced_by = {}
    for edge in graph['consumption']:
        if edge.get('lot_id') is not None:
            produced_by.setdefault(edge['lot_id'], edge['transaction_id'])
    held_now = open_holds(cur, [n['lot_id'] for n in graph['lots']])
    lots, shipments = [], []
    for node in graph['lots']:
        shipped = round(sum(s['quantity_lb'] for s in node['shipments']), 4)
        lots.append({'lot_id': node['lot_id'], 'lot_code': node['lot_code'], 'product_name': node['product_name'],
                     'on_hand_lb': round(node['on_hand'], 4), 'shipped_lb': shipped,
                     'batch': node['lot_id'] == batch['lot_id'], 'on_hold_now': node['lot_id'] in held_now,
                     'transaction_id': batch['transaction_id'] if node['lot_id'] == batch['lot_id']
                     else produced_by.get(node['lot_id'], batch['transaction_id'])})
        for s in node['shipments']:
            shipments.append({'lot_id': node['lot_id'], 'lot_code': node['lot_code'], 'product_name': node['product_name'],
                              'quantity_lb': s['quantity_lb'], 'customer_name': s.get('customer_name'),
                              'order_reference': s.get('order_reference'),
                              'order_numbers': [o['order_number'] for o in s.get('sales_orders') or []],
                              'shipped_at': s.get('shipped_at')})
    return {'exception_id': item['id'], 'released_root_hold_id': root, 'batch_lot_id': batch['lot_id'],
            'transaction_id': batch['transaction_id'], 'product_id': item['product_id'],
            'receipt_number': item['receipt_number'], 'lots': lots, 'shipments': shipments,
            'on_hand_lb': round(sum(l['on_hand_lb'] for l in lots), 4),
            'shipped_lb': round(sum(s['quantity_lb'] for s in shipments), 4),
            'message': 'Putting this batch back on hold holds the batch and every lot made or packed from it. '
                       'What is on hand cannot ship until Michael releases it again. What already shipped is not '
                       'changed; it is listed so you can follow up with the customer.',
            'message_es': 'Volver a retener esta tanda retiene la tanda y todos los lotes hechos o empacados con ella. '
                          'Lo que hay en existencia no se puede enviar hasta que Michael la libere otra vez. Lo que ya '
                          'se envió no cambia; aparece en la lista para que hables con el cliente.'}


def _nowait(cur, sql, args):
    """Take row locks without waiting; if any row is busy, stop the re-hold with nothing recorded."""
    try:
        cur.execute(sql, args)
        cur.fetchall()
    except psycopg2.errors.LockNotAvailable:
        _rehold_fail(409, 'REHOLD_BUSY',
                     'FL is saving another entry for this batch. Nothing was changed. Wait a minute, refresh the page and try again.',
                     'FL está guardando otra entrada de esta tanda. No se cambió nada. Espera un minuto, actualiza la página e inténtalo de nuevo.')


def rehold(api, cur, exception_id, actor_id, note):
    """Put a released batch back on hold, inside the caller's transaction. Returns the plan
    as recorded plus the new hold and review item."""
    note = ' '.join((note or '').split())
    if len(note) < REHOLD_NOTE_MIN:
        _rehold_fail(422, 'REHOLD_NOTE_REQUIRED', 'Type why the batch goes back on hold (at least 5 characters).',
                     'Escribe por qué la tanda vuelve a quedar retenida (al menos 5 caracteres).')
    if actor_id is None:
        _rehold_fail(403, 'NAMED_PERSON_REQUIRED', 'A batch is put back on hold by a named person, not a shared key.',
                     'Una tanda la vuelve a retener una persona con nombre, no una clave compartida.')
    plan = rehold_plan(api, cur, exception_id, lock=True)   # locks the released item: one re-hold at a time
    # Make and Pack lock their source lots (FOR UPDATE) before they post and carry holds. Lock
    # every lot found the same way, then read again: a make or pack that started earlier holds
    # its source lot, so this re-hold stops as busy instead of missing its new lot; one that
    # starts later waits for this re-hold and carries it (_carry). Repeat until no new lot
    # appears. Every lock here is NOWAIT (Codex 293-b): this re-hold never waits while holding
    # locks, so it can never deadlock with a void, a shipment, a make or a pack. It records
    # nothing and asks Michael to try again in a minute instead.
    locked = set()
    while True:
        new_ids = sorted({lot['lot_id'] for lot in plan['lots']} - locked)
        if not new_ids:
            break
        _nowait(cur, 'SELECT id FROM lots WHERE id=ANY(%s) ORDER BY id FOR UPDATE NOWAIT', (new_ids,))
        locked.update(new_ids)
        plan = rehold_plan(api, cur, exception_id)
    # The rows the new holds and review item point at: take their key-share locks now, so the
    # foreign-key checks below never wait either (a void locks its transaction FOR UPDATE).
    tx_ids = sorted({plan['transaction_id']} | {l['transaction_id'] for l in plan['lots']})
    _nowait(cur, 'SELECT id FROM transactions WHERE id=ANY(%s) ORDER BY id FOR KEY SHARE NOWAIT', (tx_ids,))
    _nowait(cur, 'SELECT id FROM products WHERE id=%s FOR KEY SHARE NOWAIT', (plan['product_id'],))
    _nowait(cur, 'SELECT id FROM actors WHERE id=ANY(%s) ORDER BY id FOR KEY SHARE NOWAIT',
            (sorted({actor_id, permissions.owner_actor_id(cur)} - {None}),))
    _nowait(cur, 'SELECT id FROM lot_holds WHERE id=%s FOR UPDATE NOWAIT', (plan['released_root_hold_id'],))
    lot_ids = [l['lot_id'] for l in plan['lots']]
    detail = {'note': note, 'rehold_of_exception_id': plan['exception_id'],
              'rehold_of_hold_id': plan['released_root_hold_id'], 'lot_ids': lot_ids}
    root = _insert(cur, plan['batch_lot_id'], plan['transaction_id'], actor_id, detail, reason=REHOLD_REASON)
    for lot in plan['lots']:
        if lot['lot_id'] != plan['batch_lot_id']:
            _insert(cur, lot['lot_id'], lot['transaction_id'], actor_id,
                    {'note': note, 'from_batch_lot_id': plan['batch_lot_id']}, root_hold_id=root, reason=REHOLD_REASON)
    cur.execute('''INSERT INTO exceptions(kind,status,severity,product_id,lot_id,transaction_id,receipt_number,
                       detail,owner_actor_id,opened_at)
                   VALUES (%s,'open','warn',%s,%s,%s,%s,%s,%s,clock_timestamp()) RETURNING id''',
                (REHOLD_KIND, plan['product_id'], plan['batch_lot_id'], plan['transaction_id'], plan['receipt_number'],
                 Json({'hold_id': root, 'note': note, 'actor_id': actor_id, 'rehold_of_exception_id': plan['exception_id'],
                       'lot_ids': lot_ids, 'on_hand_lb': plan['on_hand_lb'], 'shipped_lb': plan['shipped_lb'],
                       'shipments': [{k: v for k, v in s.items() if k != 'shipped_at'} for s in plan['shipments']],
                       'message': f'Put back on hold by Michael: {note}',
                       'message_es': f'Michael la volvió a retener: {note}'}),
                 permissions.owner_actor_id(cur)))
    item_id = cur.fetchone()['id']
    return dict(plan, hold_id=root, rehold_exception_id=item_id, note=note,
                message='Put back on hold. Nothing on hand from this batch can ship until Michael releases it again.',
                message_es='Retenida de nuevo. Nada en existencia de esta tanda se puede enviar hasta que Michael la libere otra vez.')
