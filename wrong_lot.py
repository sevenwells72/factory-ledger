"""Wrong-lot corrections (migration 118; Michael, 2026-12-16).

"Wrong lot used" on Adjust records BOTH lots in one entry with one receipt, for the
same pounds: the lot that was recorded wrongly gets them back, the lot that was really
used gives them. Total stock never changes, only the split. The person may start from
either lot, and may name the Make, Pack or Ship that was recorded wrong.

Nothing here blocks a correction. An unknown other lot, an unknown batch or shipment,
and two lots that differ in Regular, Yoshon or kosher status all save and go on the
review list (WRONG_LOT_REVIEW); a different status also notifies Michael. A
correction never releases a hold; with migration 119 it may place one afterwards
(wrong_lot_holds.py). A really used lot that goes below zero opens a shortage.

Recall searches read the two lots from the correction's CURRENT posted lines, so a void
undoes the link together with both sides, and a lot merge is followed:
  corrected          the batch or shipment is known: that entry is named with both lots
  possible           it is not known: everything linked to either lot is shown as possible
  other_lot_unknown  only one lot is known: the correction is shown on that lot
Nothing that a recall showed before is ever removed.

Independent of migration 098 (retired). Writing starts with the marker; recall searches
need only the table, so corrections already recorded stay visible if the marker is removed.
The recall links reuse the approach of pull request 238.
"""
from psycopg2.extras import Json

import exceptions_enforcement as a3b
import kosher_tiers
import lot_holds
import permissions

MARKER = '118_wrong_lot_corrections'
REASON = 'wrong_lot'
KIND = 'WRONG_LOT_REVIEW'
ENTRY_TYPES = ('make', 'pack', 'ship')
RECENT_ENTRIES = 20
SECOND_HALF_HOURS = 24
OTHER_LOT_UNKNOWN, ENTRY_UNKNOWN = 'OTHER_LOT_UNKNOWN', 'ENTRY_UNKNOWN'
STATUS_DIFFERS, ENTRY_VOIDED = 'STATUS_DIFFERS', 'ENTRY_VOIDED'
# 119 (wrong_lot_holds.py): what the hold after a correction did.
PACKED_LOT_HELD, HOLD_FAILED, HOLD_SAVED_LATER = 'PACKED_LOT_HELD', 'HOLD_FAILED', 'HOLD_SAVED_LATER'
TYPE_NAMES = {'make': ('Make', 'Producción'), 'pack': ('Pack', 'Empaque'), 'ship': ('shipment', 'envío')}


def active(cur):
    cur.execute('SELECT 1 FROM migration_markers WHERE name=%s', (MARKER,))
    return cur.fetchone() is not None


def available(cur):
    cur.execute("SELECT to_regclass('public.wrong_lot_corrections') IS NOT NULL AS present")
    return bool(cur.fetchone()['present'])


def lb(value):
    return f'{float(value):,.2f}'.rstrip('0').rstrip('.')


# ---------------------------------------------------------------------------
# 1. The entry that was recorded wrong
# ---------------------------------------------------------------------------
_ENTRIES = """
    SELECT t.id AS transaction_id, t.type, t.timestamp, t.effective_status, t.customer_name, t.order_reference,
           raw.receipt_number AS own_receipt, w.receipt_number AS ticket_receipt, raw.business_date,
           -SUM(i.quantity_lb) AS quantity_lb,
           (SELECT jsonb_agg(jsonb_build_object('lot_id', o.lot_id, 'lot_code', l.lot_code, 'product_id', o.product_id,
                                                'product_name', p.name, 'quantity_lb', o.quantity_lb)
                             ORDER BY p.name, l.lot_code)
            FROM (SELECT x.lot_id, x.product_id, SUM(x.quantity_lb) AS quantity_lb
                  FROM ledger_current_transaction_lines x WHERE x.transaction_id=t.id AND x.quantity_lb>0
                  GROUP BY x.lot_id, x.product_id) o
            JOIN products p ON p.id=o.product_id LEFT JOIN lots l ON l.id=o.lot_id) AS outputs
    FROM ledger_current_transaction_lines i
    JOIN ledger_current_transactions t ON t.id=i.transaction_id
    JOIN transactions raw ON raw.id=t.id
    LEFT JOIN write_tickets w ON w.id=raw.ticket_id
    WHERE i.quantity_lb<0 AND t.effective_status='posted' AND t.type = ANY(%(types)s) AND {where}
    GROUP BY t.id, t.type, t.timestamp, t.effective_status, t.customer_name, t.order_reference,
             raw.receipt_number, w.receipt_number, raw.business_date
"""


def _entry(row):
    outputs = [dict(o, quantity_lb=float(o['quantity_lb'])) for o in row['outputs'] or []]
    return {'transaction_id': row['transaction_id'], 'type': row['type'],
            'receipt_number': row['ticket_receipt'] or row['own_receipt'],
            'date': row['business_date'].isoformat() if row['business_date'] else None,
            'customer_name': row['customer_name'], 'order_reference': row['order_reference'],
            'quantity_lb': float(row['quantity_lb']), 'outputs': outputs}


def recent_entries(cur, lot_id, limit=RECENT_ENTRIES):
    """The latest Makes, Packs and shipments that used this lot, newest first."""
    cur.execute(_ENTRIES.format(where='i.lot_id=%(lot)s') + ' ORDER BY t.timestamp DESC, t.id DESC LIMIT %(limit)s',
                {'types': list(ENTRY_TYPES), 'lot': lot_id, 'limit': limit})
    return [dict(entry, label=entry_text(entry), label_es=entry_text(entry, 1)) for entry in map(_entry, cur.fetchall())]


def one_entry(cur, transaction_id, lot_id):
    cur.execute(_ENTRIES.format(where='i.lot_id=%(lot)s AND t.id=%(id)s'),
                {'types': list(ENTRY_TYPES), 'lot': lot_id, 'id': transaction_id})
    row = cur.fetchone()
    return _entry(row) if row else None


def voided_entry(cur, transaction_id, lot_id):
    """True when this Make, Pack or Ship used the lot but was voided in the meantime."""
    cur.execute("""SELECT 1 FROM ledger_current_transactions t JOIN transaction_lines i ON i.transaction_id=t.id
                   WHERE t.id=%s AND t.type=ANY(%s) AND t.effective_status<>'posted' AND i.lot_id=%s AND i.quantity_lb<0 LIMIT 1""",
                (transaction_id, list(ENTRY_TYPES), lot_id))
    return cur.fetchone() is not None


def entry_text(entry, es=0):
    """'Make #812 (MK-261208-001), 2026-12-08: Batch X, lot DEC 08 2026' in English or Spanish."""
    name = TYPE_NAMES.get(entry['type'], (entry['type'],) * 2)[es]
    number = entry['receipt_number'] or f'#{entry["transaction_id"]}'
    if entry['type'] == 'ship':
        target = entry['customer_name'] or ('customer not named', 'cliente sin nombre')[es]
    else:
        target = ', '.join(f'{o["product_name"]} {("lot", "lote")[es]} {o["lot_code"]}' for o in entry['outputs'])
    return f'{name} {number}' + (f', {entry["date"]}' if entry['date'] else '') + (f': {target}' if target else '')


# ---------------------------------------------------------------------------
# 2. What one correction records
# ---------------------------------------------------------------------------
def require_fields(cur, reason_code, other_lot_id, entry_id, *, on=None):
    """The two questions belong to 'Wrong lot used', and only once 118 is on."""
    if other_lot_id is None and entry_id is None:
        return
    if not (active(cur) if on is None else on):
        a3b.fail(409, 'WRONG_LOT_UNAVAILABLE', 'FL cannot record the other lot here. Nothing was recorded. Keep both label codes and ask the office for help.',
                 message_es='Aquí no se puede indicar el otro lote. No se registró nada. Guarda ambos códigos y pide ayuda a la oficina.')
    if reason_code != REASON:
        a3b.fail(422, 'WRONG_LOT_ONLY', 'The reason does not match the lot details. Check the reason and use “Wrong lot used” only for a lot correction.',
                 message_es='El motivo no corresponde a los datos del lote. Revisa el motivo y usa «Lote equivocado» solo para corregir un lote.')


def lock_lots(cur, *lot_ids, entry_id=None):
    """The corrected entry first, then the lots by id: the order a void takes them in, so the two never
    wait for each other."""
    if entry_id is not None:
        cur.execute('SELECT id FROM transactions WHERE id=%s FOR KEY SHARE', (entry_id,))
    ids = sorted({i for i in lot_ids if i is not None})
    if len(ids) > 1:
        cur.execute('SELECT id FROM lots WHERE id=ANY(%s) ORDER BY id FOR UPDATE', (ids,))


def _lot(api, cur, lot_id):
    cur.execute('''SELECT id, id AS lot_id, lot_code, product_id, status, supplier_lot_code, kosher_tier,
                          kosher_attested_by_actor_id, kosher_attested_at FROM lots WHERE id=%s''', (lot_id,))
    row = cur.fetchone()
    return dict(row, on_hand_lb=float(api.lot_on_hand(cur, lot_id))) if row else None


def plan(api, cur, product, lot_id, delta, *, other_lot_id=None, entry_id=None):
    """Both lots, the pounds and what goes on the review list. Call under the lot locks.

    delta > 0: the person started from the lot that was recorded wrongly (it gets pounds
    back). delta < 0: from the lot that was really used."""
    mine = _lot(api, cur, lot_id)
    other = None
    if other_lot_id is not None:
        other = _lot(api, cur, other_lot_id)
        if not other or other['product_id'] != product['id'] or other['id'] == lot_id:
            a3b.fail(422, 'WRONG_LOT_OTHER_LOT', 'Choose a different lot of the same product, or leave it as not known.',
                     message_es='Elige otro lote del mismo producto, o déjalo como desconocido.')
        if other['status'] == 'merged':
            a3b.fail(409, 'LOT_MERGED', f'Lot {other["lot_code"]} was merged; choose the surviving lot.',
                     message_es=f'El lote {other["lot_code"]} fue fusionado; elige el lote que quedó.')
    recorded, used = (mine, other) if float(delta) > 0 else (other, mine)
    entry, voided = None, False
    if entry_id is not None:
        entry = one_entry(cur, entry_id, recorded['id']) if recorded else None
        # Voided since it was picked: still saved, with the question on the review list.
        voided = not entry and bool(recorded) and voided_entry(cur, entry_id, recorded['id'])
        if not entry and not voided:
            a3b.fail(409, 'WRONG_LOT_ENTRY', 'That batch or shipment does not use the wrongly recorded lot any more. '
                     'Choose it again, or choose Not sure.',
                     message_es='Esa tanda o ese envío ya no usa el lote mal registrado. Elígelo otra vez, o elige No estoy seguro.')
    result = {'recorded': recorded, 'used': used, 'lb': abs(float(delta)), 'entry': entry,
              'entry_id': entry_id if entry or voided else None, 'status': None, 'reasons': []}
    import wrong_lot_holds
    if wrong_lot_holds.active(cur):
        result['holds_on'] = True
    if other is None:
        result['reasons'].append(OTHER_LOT_UNKNOWN)
    if entry is None:
        result['reasons'].append(ENTRY_VOIDED if voided else ENTRY_UNKNOWN)
    if other is not None:
        held = lot_holds.open_holds(cur, [recorded['id'], used['id']])      # wrong oats, or put back on hold
        kinds = [(side['kosher_tier'] or 'regular', side['id'] in held) for side in (recorded, used)]
        if kinds[0] != kinds[1]:
            result['reasons'].append(STATUS_DIFFERS)
            result['status'] = {name: kosher_tiers.lot_fields(cur, side)['kosher_label'] + (', ON HOLD' if side['id'] in held else '')
                                for name, side in (('recorded', recorded), ('used', used))}
    return result


def move(planned, recorded_after=None, used_after=None):
    """The two sides for the draft, the receipt, the shift summary and the weekly view."""
    a, b, pounds = planned['recorded'], planned['used'], planned['lb']
    if not a or not b:
        return None
    return {'restored_lot_id': a['id'], 'restored_lot_code': a['lot_code'], 'restored_before_lb': a['on_hand_lb'],
            'restored_after_lb': round(a['on_hand_lb'] + pounds, 4) if recorded_after is None else recorded_after,
            'used_lot_id': b['id'], 'used_lot_code': b['lot_code'], 'used_before_lb': b['on_hand_lb'],
            'used_after_lb': round(b['on_hand_lb'] - pounds, 4) if used_after is None else used_after, 'lb': pounds}


def facts(planned):
    a, b, entry = planned['recorded'], planned['used'], planned['entry']
    return {'recorded_lot_id': a and a['id'], 'recorded_lot_code': a and a['lot_code'],
            'used_lot_id': b and b['id'], 'used_lot_code': b and b['lot_code'], 'lb': planned['lb'],
            'entry': dict(entry, label=entry_text(entry), label_es=entry_text(entry, 1)) if entry else None,
            'status': planned['status'], 'review': list(planned['reasons']),
            **({'holds_on': True} if planned.get('holds_on') else {})}


def reason_texts(info):
    """[(code, English, Spanish)] for the draft, the review item and Michael's notice."""
    known = info['recorded_lot_code'] or info['used_lot_code']
    gains = bool(info['recorded_lot_code'])
    texts = {
        OTHER_LOT_UNKNOWN: (
            f'The other lot is not known. Only lot {known} changes, so total stock in FL is {lb(info["lb"])} lb too '
            f'{"high" if gains else "low"} until the other lot is found. This goes on the review list. Once the other lot is '
            'known, void this entry and enter it again with both lots.',
            f'No se sabe cuál es el otro lote. Solo cambia el lote {known}, así que el inventario total en FL queda '
            f'{lb(info["lb"])} lb {"de más" if gains else "de menos"} hasta saber cuál es. Esto pasa a la lista de revisión. Cuando '
            'se sepa, anula esta entrada y regístrala otra vez con los dos lotes.'),
        ENTRY_UNKNOWN: (
            'The batch or shipment is not known. This goes on the review list, and a recall search shows everything '
            'linked to either lot as possible.',
            'No se sabe cuál tanda o envío fue. Esto pasa a la lista de revisión, y una búsqueda de retiro muestra como '
            'posible todo lo ligado a cualquiera de los lotes.'),
        ENTRY_VOIDED: (
            'The batch or shipment that this corrects was voided. Check whether the correction must be voided too.',
            'La tanda o el envío que esto corrige fue anulado. Revisa si la corrección también debe anularse.'),
        PACKED_LOT_HELD: (
            'The lot really used is on hold, so what was made or packed from it was put on hold too. Both are released together, with '
            'the hold on that lot.',
            'El lote realmente usado está retenido, así que lo hecho o empacado con él también quedó retenido. Los dos se liberan '
            'juntos, con la retención de ese lote.'),
        HOLD_FAILED: (
            'FL COULD NOT CHECK OR SAVE THE HOLD for this correction. Nothing is on hold because of it yet. FL tries again by itself.',
            'FL NO PUDO REVISAR O GUARDAR LA RETENCIÓN de esta corrección. Todavía no hay nada retenido por ella. FL lo intenta otra '
            'vez solo.'),
        HOLD_SAVED_LATER: (
            'FL could not save the hold when this correction was recorded. It has checked again since, and what had to be held is on '
            'hold now.',
            'FL no pudo guardar la retención cuando se registró esta corrección. Ya la revisó otra vez, y lo que había que retener '
            'está retenido ahora.')}
    if info.get('status'):
        spanish = [info['status'][side].replace('ON HOLD', 'RETENIDO') for side in ('recorded', 'used')]
        ends = (('A hold is never released by this.', 'Esto nunca libera una retención.') if info.get('holds_on') else
                ('No hold is placed or released.', 'No se retiene ni se libera nada.'))
        texts[STATUS_DIFFERS] = (
            f'The lots are not the same kind: lot {info["recorded_lot_code"]} is {info["status"]["recorded"]}, lot '
            f'{info["used_lot_code"]} is {info["status"]["used"]}. It is recorded, goes on the review list and Michael is '
            f'notified. {ends[0]}',
            f'Los lotes no son del mismo tipo: el lote {info["recorded_lot_code"]} es {spanish[0]}, el lote '
            f'{info["used_lot_code"]} es {spanish[1]}. Se registra, pasa a la lista de revisión y se avisa a '
            f'Michael. {ends[1]}')
    return [(code, *texts[code]) for code in info['review'] if code in texts]


def warnings(info, moved=None, balance_after=None):
    """Plain notes for the draft. None needs a tick and none stops the entry."""
    result = []

    def add(code, en, es):
        result.append({'code': 'WRONG_LOT_' + code, 'requires_ack': False, 'message': en, 'message_es': es})
    if moved:
        add('BOTH_SIDES',
            f'This one entry records both sides: {lb(info["lb"])} lb back to lot {info["recorded_lot_code"]}, and '
            f'{lb(info["lb"])} lb taken from lot {info["used_lot_code"]}. Do not enter a separate correction for the other lot.',
            f'Esta sola entrada registra los dos lados: {lb(info["lb"])} lb regresan al lote {info["recorded_lot_code"]}, y '
            f'{lb(info["lb"])} lb salen del lote {info["used_lot_code"]}. No registres otra corrección para el otro lote.')
    for code, en, es in reason_texts(info):
        add(code, en, es)
    after = moved['used_after_lb'] if moved else balance_after
    if info['used_lot_code'] and after is not None and after < -a3b.EPSILON:
        add('SHORTAGE', f'Lot {info["used_lot_code"]} goes to {lb(after)} lb. It is recorded, and a shortage opens.',
            f'El lote {info["used_lot_code"]} queda en {lb(after)} lb. Se registra, y se abre un faltante.')
    return result


def second_half(cur, product_id, lot_id, delta, *, saved=False):
    """A posted two-sided correction of the last 24 hours with this product, these pounds and this lot.

    saved: the words for an entry that was just recorded (somebody else may have recorded both
    sides after this draft was made)."""
    if delta is None or lot_id is None or not active(cur):
        return None
    cur.execute("""
        SELECT c.transaction_id, a.lot_code AS recorded, b.lot_code AS used, c.quantity_lb,
               COALESCE(w.receipt_number, raw.receipt_number) AS receipt_number
        FROM wrong_lot_corrections c
        JOIN ledger_current_transactions t ON t.id=c.transaction_id AND t.effective_status='posted'
        JOIN transactions raw ON raw.id=t.id LEFT JOIN write_tickets w ON w.id=raw.ticket_id
        JOIN lots a ON a.id=c.recorded_lot_id JOIN lots b ON b.id=c.used_lot_id
        WHERE c.product_id=%s AND %s IN (c.recorded_lot_id, c.used_lot_id) AND abs(c.quantity_lb-%s) < 0.005
          AND raw.created_at >= clock_timestamp()-%s*interval '1 hour'
        ORDER BY c.transaction_id DESC LIMIT 1""", (product_id, lot_id, abs(float(delta)), SECOND_HALF_HOURS))
    row = cur.fetchone()
    if not row:
        return None
    number = row['receipt_number'] or f'#{row["transaction_id"]}'
    if saved:
        return {'code': 'WRONG_LOT_ALREADY_BOTH_SIDES', 'requires_ack': False,
                'refs': {'transaction_id': row['transaction_id'], 'receipt_number': row['receipt_number']},
                'message': f'Check this entry: wrong-lot correction {number} had already recorded BOTH sides, {lb(row["quantity_lb"])} '
                           f'lb back to lot {row["recorded"]} and taken from lot {row["used"]}. This entry was recorded too. If it '
                           'was the second side, void it.',
                'message_es': f'Revisa esta entrada: la corrección de lote {number} ya había registrado LOS DOS lados, '
                              f'{lb(row["quantity_lb"])} lb de regreso al lote {row["recorded"]} y tomadas del lote {row["used"]}. '
                              'Esta entrada también se registró. Si era el segundo lado, anúlala.'}
    return {'code': 'WRONG_LOT_ALREADY_BOTH_SIDES', 'requires_ack': False,
            'refs': {'transaction_id': row['transaction_id'], 'receipt_number': row['receipt_number']},
            'message': f'Stop and check: wrong-lot correction {number} already recorded BOTH sides: {lb(row["quantity_lb"])} lb '
                       f'back to lot {row["recorded"]} and {lb(row["quantity_lb"])} lb taken from lot {row["used"]}. If this is '
                       'the second side, do not record it. If it is something else, you can record it.',
            'message_es': f'Alto, revisa: la corrección de lote {number} ya registró LOS DOS lados: {lb(row["quantity_lb"])} lb de '
                          f'regreso al lote {row["recorded"]} y {lb(row["quantity_lb"])} lb tomadas del lote {row["used"]}. Si este '
                          'es el segundo lado, no lo registres. Si es otra cosa, puedes registrarlo.'}


# ---------------------------------------------------------------------------
# 3. In the posting transaction
# ---------------------------------------------------------------------------
def keep(api, cur, planned, *, product, transaction_id, ticket_id, receipt_number, actor_id):
    """Save the link, open the shortage and the review item, notify Michael. Returns the receipt facts."""
    info = facts(planned)
    cur.execute('''INSERT INTO wrong_lot_corrections(transaction_id, product_id, recorded_lot_id, used_lot_id, quantity_lb,
                                                     entry_transaction_id, status_differs)
                   VALUES (%s,%s,%s,%s,%s,%s,%s)''',
                (transaction_id, product['id'], info['recorded_lot_id'], info['used_lot_id'], planned['lb'],
                 planned['entry_id'], planned['status'] is not None))
    used = planned['used']
    if used:
        after = float(api.lot_on_hand(cur, used['id']))
        if after < -a3b.EPSILON:
            opened = a3b.record_shortages(cur, transaction_id, [dict(
                product_id=product['id'], lot_id=used['id'], short_lb=min(planned['lb'], -after), needed_lb=planned['lb'],
                on_hand_lb=used['on_hand_lb'], balance_after_lb=after)],
                ticket_id=ticket_id, receipt_number=receipt_number, action='adjust', actor_id=actor_id)
            info['shortage_exception_ids'] = [s['exception_id'] for s in opened]
    if info['review']:
        info['review_exception_id'] = _open_review(cur, info, product=product, transaction_id=transaction_id,
                                                   ticket_id=ticket_id, receipt_number=receipt_number)
    if info['status'] and not info.get('holds_on'):     # 119: said after the hold, so there is one email
        notify_status(api, cur, info, product, transaction_id, receipt_number)
    return info


def _open_review(cur, info, *, product, transaction_id, ticket_id, receipt_number):
    texts = reason_texts(info)
    owner = (a3b.floor_owner_id(cur) if a3b.OWNER_REVIEWS.isdisjoint(info['review']) else permissions.owner_actor_id(cur))
    detail = dict(info, message=' '.join(t[1] for t in texts), message_es=' '.join(t[2] for t in texts))
    cur.execute('''INSERT INTO exceptions(kind,status,severity,product_id,lot_id,transaction_id,receipt_number,ticket_id,detail,
                                          owner_actor_id,opened_at)
                   VALUES (%s,'open','warn',%s,%s,%s,%s,%s,%s,%s,clock_timestamp())
                   ON CONFLICT (transaction_id) WHERE kind='WRONG_LOT_REVIEW' AND status IN ('open','escalated')
                   DO UPDATE SET detail=EXCLUDED.detail, owner_actor_id=EXCLUDED.owner_actor_id RETURNING id''',
                (KIND, product['id'], info['used_lot_id'] or info['recorded_lot_id'], transaction_id, receipt_number,
                 ticket_id, Json(detail), owner))
    return cur.fetchone()['id']


def review_holds(cur, facts, holds, add=()):
    """119: put what the hold did on this correction's review item. Opens one only when `add` names something to review."""
    cur.execute('''SELECT detail FROM exceptions WHERE kind=%s AND transaction_id=%s AND status IN ('open','escalated')''',
                (KIND, facts['transaction_id']))
    item = cur.fetchone()
    info = dict(item['detail']) if item else {
        'recorded_lot_id': facts['recorded_lot_id'], 'recorded_lot_code': facts['recorded_lot_code'],
        'used_lot_id': facts['used_lot_id'], 'used_lot_code': facts['used_lot_code'], 'lb': facts['lb'], 'entry': None,
        'status': None, 'review': []}
    info.update(review=list(dict.fromkeys([*info['review'], *add])), holds_on=True)
    if holds:
        info['holds'] = holds
    if info['review']:
        _open_review(cur, info, product={'id': facts['product_id']}, transaction_id=facts['transaction_id'],
                     ticket_id=facts['ticket_id'], receipt_number=facts['receipt_number'])


def hold_saved_later(cur, transaction_id):
    """119: the hold that failed is settled now; the open review item says so."""
    cur.execute('''SELECT detail, product_id, ticket_id, receipt_number FROM exceptions
                   WHERE kind=%s AND transaction_id=%s AND status IN ('open','escalated')''', (KIND, transaction_id))
    item = cur.fetchone()
    if item and HOLD_FAILED in (item['detail'].get('review') or []):
        info = dict(item['detail'], review=[HOLD_SAVED_LATER if r == HOLD_FAILED else r for r in item['detail']['review']])
        _open_review(cur, info, product={'id': item['product_id']}, transaction_id=transaction_id,
                     ticket_id=item['ticket_id'], receipt_number=item['receipt_number'])


def notify_status(api, cur, info, product, transaction_id, receipt_number):
    import person_notices
    number = receipt_number or f'#{transaction_id}'
    texts = {code: (en, es) for code, en, es in reason_texts(info)}[STATUS_DIFFERS]
    entry = info['entry']
    person_notices.notify(
        api, cur, to=['Michael'], kind='wrong_lot_status', source_key=f'wrong_lot_status:{transaction_id}',
        subject=f'Wrong-lot correction between two kinds of lot: {product["name"]} {number}',
        body=(f'{product["name"]}, {lb(info["lb"])} lb: recorded on lot {info["recorded_lot_code"]}, really used lot '
              f'{info["used_lot_code"]}. {texts[0]} '
              + (f'Corrected entry: {entry["label"]}.' if entry else 'The batch or shipment is not known.')),
        subject_es=f'Corrección entre dos tipos de lote: {product["name"]} {number}',
        body_es=(f'{product["name"]}, {lb(info["lb"])} lb: registrado en el lote {info["recorded_lot_code"]}, realmente se usó '
                 f'el lote {info["used_lot_code"]}. {texts[1]} '
                 + (f'Entrada corregida: {entry["label_es"]}.' if entry else 'No se sabe cuál tanda o envío fue.')),
        link=f'receipt.html?number={receipt_number}' if receipt_number else 'exceptions.html')


def after_correction_event(cur, transaction_id, event_type, actor_id):
    """A void or restore, in its own transaction.

    Both sides and the recall link follow the entry's status by themselves (they are its
    posted lines). Here only the review list is kept in step: voiding the correction closes
    its item, restoring it opens it again, and whether the batch or shipment it corrects
    counts is looked up afresh every time, whatever was voided or restored first."""
    if event_type not in ('void', 'restore') or not available(cur):
        return
    cur.execute('''SELECT transaction_id FROM wrong_lot_corrections
                   WHERE transaction_id=%s OR second_transaction_id=%s''', (transaction_id, transaction_id))
    mine = cur.fetchone()
    if mine and event_type == 'void':
        cur.execute('''UPDATE exceptions SET status='resolved', resolved_at=clock_timestamp(), resolved_by_actor_id=%s,
                              resolution_kind='voided', resolution_note='The correction was voided.'
                       WHERE kind=%s AND transaction_id=%s AND status IN ('open','escalated')''',
                    (actor_id, KIND, mine['transaction_id']))
    cur.execute('''SELECT c.transaction_id, c.product_id, c.recorded_lot_id, c.used_lot_id, c.quantity_lb, c.entry_transaction_id,
                          a.lot_code AS recorded, b.lot_code AS used, raw.ticket_id, raw.receipt_number,
                          e.id IS NOT NULL AS entry_voided
                   FROM wrong_lot_corrections c
                   JOIN ledger_current_transactions t ON t.id=c.transaction_id AND t.effective_status='posted'
                   JOIN transactions raw ON raw.id=t.id
                   LEFT JOIN ledger_current_transactions e ON e.id=c.entry_transaction_id AND e.effective_status<>'posted'
                   LEFT JOIN lots a ON a.id=c.recorded_lot_id LEFT JOIN lots b ON b.id=c.used_lot_id
                   WHERE c.entry_transaction_id=%s OR c.transaction_id=%s ORDER BY c.transaction_id''',
                (transaction_id, mine['transaction_id'] if mine else None))
    for row in cur.fetchall():
        _review_again(cur, row, actor_id, restored=bool(mine))


def _review_again(cur, row, actor_id, restored):
    """Bring the review item of one posted correction in line with what is true now."""
    cur.execute('''SELECT id, detail, resolution_kind, status IN ('open','escalated') AS is_open
                   FROM exceptions WHERE kind=%s AND transaction_id=%s ORDER BY id DESC LIMIT 1''', (KIND, row['transaction_id']))
    item = cur.fetchone()
    detail = dict(item['detail'] or {}) if item else {}
    before = detail.get('review') or []
    # What a person already closed stays closed; an item closed only by the void comes back.
    standing = bool(item) and (item['is_open'] or (restored and item['resolution_kind'] == 'voided'))
    review = [r for r in before if r != ENTRY_VOIDED] if standing else []
    answered = restored and bool(item) and not standing and ENTRY_VOIDED in before
    if row['entry_voided'] and not answered:
        review.append(ENTRY_VOIDED)
    if not review:
        if item and item['is_open']:
            cur.execute('''UPDATE exceptions SET status='resolved', resolved_at=clock_timestamp(), resolved_by_actor_id=%s,
                                  resolution_kind='acknowledged', resolution_note='The batch or shipment was restored.'
                           WHERE id=%s''', (actor_id, item['id']))
        return
    info = {'recorded_lot_id': row['recorded_lot_id'], 'recorded_lot_code': row['recorded'],
            'used_lot_id': row['used_lot_id'], 'used_lot_code': row['used'], 'lb': float(row['quantity_lb']),
            'entry': detail.get('entry'), 'status': detail.get('status'), 'review': review,
            **{k: detail[k] for k in ('holds_on', 'holds') if k in detail}}
    if row['entry_voided']:
        info['voided_entry_transaction_id'] = row['entry_transaction_id']
    _open_review(cur, info, product={'id': row['product_id']}, transaction_id=row['transaction_id'],
                 ticket_id=row['ticket_id'], receipt_number=row['receipt_number'])


# ---------------------------------------------------------------------------
# 4. Recall searches: which corrections touch a lot, and what they link
# ---------------------------------------------------------------------------
def corrections(cur, api):
    """Every posted correction, oldest first, with its two lots, its entry and one label."""
    if not available(cur):
        return []
    cur.execute("""
        WITH legs AS (
            SELECT c.transaction_id, i.lot_id, SUM(i.quantity_lb) AS quantity_lb
            FROM wrong_lot_corrections c
            JOIN ledger_current_transactions t ON t.id IN (c.transaction_id, c.second_transaction_id)
                 AND t.effective_status='posted'
            JOIN ledger_current_transaction_lines i ON i.transaction_id=t.id
            GROUP BY c.transaction_id, i.lot_id
        )
        SELECT c.transaction_id, c.entry_transaction_id, t.timestamp, p.id AS product_id, p.name AS product_name,
               COALESCE(w.receipt_number, raw.receipt_number) AS receipt_number,
               a.id AS recorded_id, a.lot_code AS recorded_code, a.supplier_lot_code AS recorded_supplier, r.quantity_lb AS recorded_lb,
               b.id AS used_id, b.lot_code AS used_code, b.supplier_lot_code AS used_supplier, -u.quantity_lb AS used_lb
        FROM wrong_lot_corrections c
        JOIN ledger_current_transactions t ON t.id=c.transaction_id AND t.effective_status='posted'
        JOIN transactions raw ON raw.id=t.id LEFT JOIN write_tickets w ON w.id=raw.ticket_id
        JOIN products p ON p.id=c.product_id
        LEFT JOIN legs r ON r.transaction_id=c.transaction_id AND r.quantity_lb>0 LEFT JOIN lots a ON a.id=r.lot_id
        LEFT JOIN legs u ON u.transaction_id=c.transaction_id AND u.quantity_lb<0 LEFT JOIN lots b ON b.id=u.lot_id
        WHERE a.id IS NOT NULL OR b.id IS NOT NULL
        ORDER BY c.transaction_id""")
    rows = cur.fetchall()
    wanted = [r['entry_transaction_id'] for r in rows if r['entry_transaction_id']]
    entries = {}
    if wanted:
        # The entry counts only while it is posted and still uses the wrongly recorded lot.
        cur.execute(_ENTRIES.format(where='''(t.id, i.lot_id) IN (SELECT * FROM unnest(%(ids)s::int[], %(lots)s::int[]))'''),
                    {'types': list(ENTRY_TYPES), 'ids': wanted,
                     'lots': [r['recorded_id'] for r in rows if r['entry_transaction_id']]})
        entries = {row['transaction_id']: dict(_entry(row), **api._trace_stamp('entry', row['timestamp']))
                   for row in cur.fetchall()}
    result = []
    for row in rows:
        item = {'transaction_id': row['transaction_id'], 'receipt_number': row['receipt_number'],
                'product_id': row['product_id'], 'product_name': row['product_name'],
                'quantity_lb': float(row['recorded_lb'] if row['recorded_lb'] is not None else row['used_lb']),
                'recorded_lot': _lot_ref(row, 'recorded'), 'used_lot': _lot_ref(row, 'used'),
                'entry': entries.get(row['entry_transaction_id']),
                'entry_voided': bool(row['entry_transaction_id']) and row['entry_transaction_id'] not in entries,
                **api._trace_stamp('corrected', row['timestamp'])}
        item['link'] = ('other_lot_unknown' if not (item['recorded_lot'] and item['used_lot']) else
                        'corrected' if item['entry'] else 'possible')
        item['label'], item['label_es'] = _label(item, 0), _label(item, 1)
        result.append(item)
    return result


def _lot_ref(row, side):
    return None if row[side + '_id'] is None else {
        'lot_id': row[side + '_id'], 'lot_code': row[side + '_code'], 'supplier_lot_code': row[side + '_supplier']}


def _label(item, es):
    number = item['receipt_number'] or f'#{item["transaction_id"]}'
    pounds, a, b = lb(item['quantity_lb']), item['recorded_lot'], item['used_lot']
    entry = entry_text(item['entry'], es) if item['entry'] else None
    if item['link'] == 'corrected':
        return (f'CORRECTED ({number}): {entry} was recorded with lot {a["lot_code"]}, but {pounds} lb really came from lot '
                f'{b["lot_code"]}.',
                f'CORREGIDO ({number}): {entry} se registró con el lote {a["lot_code"]}, pero {pounds} lb salieron realmente del '
                f'lote {b["lot_code"]}.')[es]
    if item['link'] == 'possible':
        return (f'POSSIBLE ({number}): {pounds} lb recorded on lot {a["lot_code"]} really came from lot {b["lot_code"]}. The batch '
                'or shipment is not known, so everything linked to either lot is shown as possible.',
                f'POSIBLE ({number}): {pounds} lb registradas en el lote {a["lot_code"]} salieron realmente del lote '
                f'{b["lot_code"]}. No se sabe cuál tanda o envío fue, así que todo lo ligado a cualquiera de los lotes se muestra '
                'como posible.')[es]
    if a:
        return (f'OTHER LOT NOT KNOWN ({number}): {pounds} lb recorded on lot {a["lot_code"]} really came from another lot of this '
                'product, not known.' + (f' Entry: {entry}.' if entry else ''),
                f'OTRO LOTE DESCONOCIDO ({number}): {pounds} lb registradas en el lote {a["lot_code"]} salieron de otro lote de este '
                'producto, no se sabe cuál.' + (f' Entrada: {entry}.' if entry else ''))[es]
    return (f'OTHER LOT NOT KNOWN ({number}): {pounds} lb really came from lot {b["lot_code"]} but were recorded on another lot of '
            'this product, not known.',
            f'OTRO LOTE DESCONOCIDO ({number}): {pounds} lb salieron realmente del lote {b["lot_code"]}, pero se registraron en otro '
            'lote de este producto, no se sabe cuál.')[es]


def lot_ids(item):
    return [side['lot_id'] for side in (item['recorded_lot'], item['used_lot']) if side]


def touching(items, lot_id):
    return [c for c in items if lot_id in lot_ids(c)]


def note_for(item, lot_id):
    """A correction as seen from one of its lots: its role and the lot on the other side."""
    recorded = bool(item['recorded_lot']) and item['recorded_lot']['lot_id'] == lot_id
    return {'transaction_id': item['transaction_id'], 'receipt_number': item['receipt_number'], 'link': item['link'],
            'role': 'recorded' if recorded else 'used', 'quantity_lb': item['quantity_lb'],
            'other_lot': item['used_lot'] if recorded else item['recorded_lot'],
            'label': item['label'], 'label_es': item['label_es']}


def input_notes(items, lot_id, transaction_id):
    """What to say about this lot as an input of this Make, Pack or Ship: the corrections that concern it."""
    result = []
    for c in touching(items, lot_id):
        if c['entry']:
            if c['entry']['transaction_id'] == transaction_id and c['recorded_lot']['lot_id'] == lot_id:
                result.append(note_for(c, lot_id))
        else:
            result.append(note_for(c, lot_id))
    return result


def possible_lots(items, lot_id):
    """Every other lot joined to this one by corrections whose batch or shipment is not known."""
    seen, order, pending = {lot_id}, [], [lot_id]
    while pending:
        for c in touching(items, pending.pop(0)):
            if c['link'] != 'possible':
                continue
            for other in lot_ids(c):
                if other not in seen:
                    seen.add(other)
                    order.append(other)
                    pending.append(other)
    return order


def lot_row(cur, lot_id):
    cur.execute("""
        SELECT l.id, l.id AS lot_id, l.lot_code, l.supplier_lot_code, l.entry_source, l.entry_source_notes, l.lot_type,
               l.kosher_tier, l.kosher_attested_by_actor_id, l.kosher_attested_at,
               p.id AS product_id, p.name AS product_name, p.type AS product_type
        FROM lots l JOIN products p ON p.id = l.product_id WHERE l.id = %s""", (lot_id,))
    row = cur.fetchone()
    return dict(row) if row else None


def other_lots(cur, items, lot_id, transaction_id, lot_origin):
    """The lots on the other side for one input, each with its own origin and how it is linked."""
    wanted = {}
    for note in input_notes(items, lot_id, transaction_id):
        if note['link'] == 'corrected':
            other = note['other_lot']['lot_id']
            wanted[other] = ('corrected', wanted.get(other, (None, 0))[1] + note['quantity_lb'])
    # A lot really used can itself have been corrected again, with the entry not known.
    for start in [lot_id, *wanted]:
        for other in possible_lots(items, start):
            if other != lot_id:
                wanted.setdefault(other, ('possible', None))
    result = []
    for other, (link, quantity) in wanted.items():
        row = lot_row(cur, other)
        if row:
            row.pop('id')
            result.append(dict(row, link=link, corrected_lb=quantity, origin=lot_origin(cur, row)))
    return result


def annotate_tree(cur, origin, items, lot_origin, _path=frozenset(), shortages=None):
    """Include possible inputs without changing recorded use or attributing pounds."""
    if shortages is None:
        import pack_sources
        shortages = pack_sources.packs(cur)
    if not items and not shortages:
        return
    for txn in (origin or {}).get('transactions') or []:
        for node in txn.get('inputs') or []:
            lot_id = node.get('lot_id')
            notes = input_notes(items, lot_id, txn['transaction_id'])
            if lot_id not in _path:
                others = []
                if notes:
                    node['wrong_lot'] = notes
                    others = other_lots(cur, items, lot_id, txn['transaction_id'], lot_origin)
                for pack in shortages:
                    if pack['transaction_id'] != txn['transaction_id'] or pack['lot_id'] != lot_id:
                        continue
                    for source in pack['source_ids']:
                        if source in _path or any(o['lot_id'] == source for o in others):
                            continue
                        row = lot_row(cur, source)
                        if row:
                            others.append(dict(row, link='possible', corrected_lb=None,
                                               unresolved_lb=float(pack['short_lb']), origin=lot_origin(cur, row)))
                if others:
                    node['other_lots'] = others
                for other in others:
                    annotate_tree(cur, other['origin'], items, lot_origin, _path | {lot_id, other['lot_id']}, shortages)
            annotate_tree(cur, node.get('origin'), items, lot_origin, _path, shortages)


def in_tree(items, origin):
    """The corrections named anywhere in a backward tree."""
    found = set()

    def walk(node_origin):
        for txn in (node_origin or {}).get('transactions') or []:
            for node in txn.get('inputs') or []:
                found.update(n['transaction_id'] for n in node.get('wrong_lot') or [])
                walk(node.get('origin'))
                for other in node.get('other_lots') or []:
                    walk(other.get('origin'))
    walk(origin)
    return [c for c in items if c['transaction_id'] in found]


def upstream(cur, items, lot_ids_):
    """The corrections named on any Make or Pack behind these lots, however far back. Every lot is read
    once and one query reads a whole step, so shared ingredients cost nothing extra."""
    found, level = {}, set(lot_ids_)
    seen = set(level)
    while level and items:
        cur.execute("""
            SELECT i.lot_id, i.transaction_id FROM ledger_current_transaction_lines i
            WHERE i.transaction_id IN (
                SELECT t.id FROM ledger_current_transactions t
                JOIN ledger_current_transaction_lines o ON o.transaction_id=t.id AND o.lot_id=ANY(%s) AND o.quantity_lb>0
                WHERE t.effective_status='posted' AND t.type IN ('make','pack'))
              AND i.lot_id IS NOT NULL
            GROUP BY i.transaction_id, i.lot_id HAVING SUM(i.quantity_lb)<0""", (sorted(level),))
        level = set()
        for row in cur.fetchall():
            level.add(row['lot_id'])
            for note in input_notes(items, row['lot_id'], row['transaction_id']):
                found[note['transaction_id']] = True
                if note.get('other_lot'):
                    level |= {note['other_lot']['lot_id'], *possible_lots(items, note['other_lot']['lot_id'])}
        level -= seen
        seen |= level
    return [c for c in items if c['transaction_id'] in found]


def lookup(cur, api, own_lot_ids, inputs=(), summary=None):
    """For the older lookups (/trace/...): {} when nothing applies, else

      wrong_lot_corrections  every correction of these lots, or of an input lot in that very
                             entry, with both lots, the entry and one label
      possible_lots          every lot joined by a correction whose entry is not known, each
                             with its origin, batches and shipments, marked possible
      affected_batches, affected_shipments
                             everything downstream of these lots through recorded and corrected
                             entries, to the customer; link = linked, corrected or possible
    `inputs`: [(lot_id, transaction_id)] the lots a batch used. Recorded figures are not changed."""
    import pack_sources
    shortages = [p for p in pack_sources.packs(cur) if p['sources']]
    wider = {}
    items = corrections(cur, api)
    if not items and not shortages:
        return {}
    found, linked, own = {}, [], [i for i in own_lot_ids if i is not None]
    for lot_id in own:
        found.update({c['transaction_id']: c for c in touching(items, lot_id)})
    by_id = {c['transaction_id']: c for c in items}
    import lot_trace
    batches, shipments = {}, {}
    for lot_id in own:
        graph = lot_trace.forward(cur, lot_id, api, corrections=items, shortages=shortages)
        if not graph.get('wrong_lot_corrections') and not graph.get('wider_recall'):
            continue
        for scope in graph.get('wider_recall', []):
            wider[scope['exception_id'], scope['finished_lot_id']] = scope
        found.update({c['transaction_id']: c for c in graph.get('wrong_lot_corrections', [])})
        lots = {n['lot_id']: n for n in graph['lots']}
        # Reached only through a "possible" link = possible, also when the entry itself was corrected. The same
        # line reached from two starting lots is one row, and the surer of its two marks counts.
        def add(rows, key, node, line, values):
            link = 'possible' if node.get('possible') else 'corrected' if line.get('corrected') else 'linked'
            if line.get('corrected'):       # these pounds are part of what was recorded on that lot
                values['recorded_on_lots'] = sorted({n['other_lot']['lot_code'] for n in line['wrong_lot']})
            if key not in rows or rows[key]['link'] == 'possible':
                rows[key] = dict(values, link=link)
        for edge in graph['consumption']:
            source = lots[edge['source_lot_id']]
            add(batches, (edge['transaction_id'], edge['lot_id'], edge['source_lot_id'], bool(edge.get('corrected'))), source, edge, {
                'transaction_id': edge['transaction_id'], 'type': edge['type'], 'lot_id': edge['lot_id'],
                'lot_code': edge['batch_lot_code'], 'product_name': edge['batch_product'], 'produced_date': edge['produced_date'],
                'from_lot_code': source['lot_code']})
        for node in graph['lots']:
            for sh in node['shipments']:
                add(shipments, (sh['transaction_id'], node['lot_id'], bool(sh.get('corrected'))), node, sh, {
                    'transaction_id': sh['transaction_id'], 'customer_name': sh['customer_name'], 'shipped_date': sh['shipped_date'],
                    'lot_id': node['lot_id'], 'lot_code': node['lot_code'], 'product_name': node['product_name'],
                    'quantity_lb': sh['quantity_lb']})
    for lot_id, transaction_id in inputs:
        found.update({n['transaction_id']: by_id[n['transaction_id']] for n in input_notes(items, lot_id, transaction_id)})
    found.update({c['transaction_id']: c for c in upstream(cur, items, own)})
    if not found and not wider:
        return {}
    known = set(own) | {lot_id for lot_id, _ in inputs}
    # From an input on to the lot really used, which can have been corrected again.
    starts = [*own, *[lot_id for lot_id, _ in inputs]]
    starts += [note['other_lot']['lot_id'] for lot_id, transaction_id in inputs
               for note in input_notes(items, lot_id, transaction_id) if note['link'] == 'corrected']
    for lot_id in starts:
        linked += [other for other in possible_lots(items, lot_id) if other not in known and other not in linked]
    rows = [row for row in (lot_row(cur, other) for other in linked) if row]
    possible = [dict(summary(cur, row), link='possible') for row in rows] if summary else []
    for row in possible:        # a possible batch was itself made from lots that may have been corrected
        found.update({c['transaction_id']: c for c in in_tree(items, row.get('input_tree'))})
    result = {'wrong_lot_corrections': [found[key] for key in sorted(found)]}
    if wider:
        result['wider_recall'] = list(wider.values())
    if possible:
        result['possible_lots'] = possible
    if batches or shipments:
        result['affected_batches'], result['affected_shipments'] = list(batches.values()), list(shipments.values())
    return result
