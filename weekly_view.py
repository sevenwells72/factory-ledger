"""Michael's weekly view (card A49; Michael, 2026-12-15): one read-only page for one week.

`GET /reports/weekly?week=YYYY-MM-DD` answers one plain list for Monday to Sunday,
New York time, newest first: who, when, what, and the typed reason. `week` is any day
of the wanted week; without it, the current week. The page is dashboard/weekly.html.

What the list holds (every fact is already saved; nothing is written and no table is new):
* corrections: every adjustment, Found entry, void, restore and changed entry, with or
  without a receipt (entries of the old direct routes and of the GPTs have none);
* Makes and Packs that differed: ingredients over 10% off the recipe, left out or swapped;
  a coconut batch's yield difference; extra-kosher packed as regular;
* coconut batches nobody finished after two business days;
* review items closed or waived in the week, and the ones opened in it and not closed in it;
* orders closed, cancelled or reopened, changes to an order after it was entered (lines, date,
  customer PO, notes), and an ordered quantity corrected after shipping;
* shifts confirmed or reported as "something is missing".

An entry belongs to the week it was RECORDED in, so a back-dated entry is never missed.

Highlighted (including every ordered quantity corrected after shipping, A59): corrections over 500 lb or over 10%, coconut yield
differences over 3% and 25 lb, review items Luz closed with only a note, batches nobody
finished, waived photos. Also everything whose own receipt already told the person "this is
highlighted on the owner's weekly view": a reason of "unknown", a correction on a lot with no
stock on the books, and an ingredient off the recipe, left out or swapped by a person (the
automatic oat bran swap is listed without a highlight: nobody chose it). The marks are read
from what each entry stored when it was recorded, so a rule changed later never rewrites them.

Only Michael may open it; tapping his name is enough. The handler decides, so shared keys
(which the route gate lets read everything) are refused too.

The Monday email (`monday_notice`) is one rule of the daily reminder script
(scripts/notice_reminders.py): what the page is for, how to work through it and a link to
last week, to Michael only, no list inside.
"""
import logging
import re
from datetime import date, datetime, time, timedelta
from typing import Optional

from fastapi import Depends, HTTPException, Request

import batch_yield
import exceptions_enforcement as review_items
import coconut_choice
import formula_entry
import oat_bran_substitution
import permissions
import reconciliation
import shift_receipts
import shift_summary
import write_tickets

logger = logging.getLogger(__name__)

ROUTES = frozenset({('GET', '/reports/weekly')})

PHOTO_KINDS = frozenset({'RECEIVE_PHOTO_MISSING', 'BOL_PHOTO_MISSING', 'SHIPMENT_PROOF_MISSING'})
# Closed on something FL can check (a count, a photo, a receipt, a decision on a held entry).
# Every other way of closing rests on the note alone.
CHECKED_CLOSES = frozenset({'counted', 'missing_movement', 'voided', 'photo_attached', 'identified',
                            'approved', 'declined'})
NOTE_ONLY_PERSON = 'Luz'

RULES = {
    'DROPPED_REST': ('Order reduced to the quantity already shipped', 'Pedido reducido a la cantidad ya enviada'),
    'AFTER_SHIPPING': ('Ordered quantity corrected after shipping', 'Cantidad pedida corregida después del envío'),
    'OVER_500_LB': ('over 500 lb', 'más de 500 lb'),
    'OVER_10_PERCENT_OF_BOOK': ('over 10% of the lot', 'más del 10% del lote'),
    'BOOK_BALANCE_NOT_POSITIVE': ('the lot had no stock on the books', 'el lote no tenía existencia registrada'),
    'REASON_UNKNOWN': ('reason unknown', 'motivo desconocido'),
    'RECIPE': ('differs from the recipe', 'distinto de la receta'),
    'YIELD': ('yield difference over 3% and 25 lb', 'diferencia de rendimiento de más de 3% y 25 lb'),
    'UNFINISHED': ('not finished after two business days', 'sin terminar después de dos días hábiles'),
    'PHOTO_WAIVED': ('photo waived', 'foto dispensada'),
    'NOTE_ONLY': ('closed by Luz with only a note', 'cerrado por Luz solo con una nota'),
}
ENTRY_TYPES = {'receive': ('Receive', 'Recepción'), 'make': ('Make', 'Producción'), 'pack': ('Pack', 'Empaque'),
               'ship': ('Ship', 'Envío'), 'adjust': ('Adjustment', 'Ajuste')}
CLOSE_WORDS = {
    'counted': ('counted', 'contado'), 'missing_movement': ('missing entry recorded', 'entrada faltante registrada'),
    'voided': ('entry voided', 'entrada anulada'), 'unverified': ('without a count', 'sin conteo'),
    'identified': ('lot identified', 'lote identificado'), 'written_off': ('written off', 'dado de baja'),
    'acknowledged': ('reviewed', 'revisado'), 'photo_attached': ('photo attached', 'foto adjunta'),
    'waived': ('waived', 'dispensado'), 'released': ('released', 'liberado'), 'approved': ('approved', 'aprobado'),
    'declined': ('rejected', 'rechazado'), 'resolved': ('resolved', 'resuelto')}
CHANGED_FIELDS = {'product_id': ('product', 'producto'), 'lot_id': ('lot', 'lote'), 'quantity_lb': ('pounds', 'libras'),
                  'notes': ('note', 'nota'), 'occurred_at': ('time', 'hora'), 'reason_code': ('reason', 'motivo'),
                  'customer_name': ('customer', 'cliente'), 'bol_reference': ('BOL', 'BOL')}

lb = shift_summary.fmt_lb


# ---------------------------------------------------------------------------
# The week
# ---------------------------------------------------------------------------
def monday_of(day):
    return day - timedelta(days=day.weekday())


def week_bounds(monday):
    """The first instant of Monday and of the next Monday, New York time (7 x 24 h except at a clock change)."""
    return tuple(datetime.combine(d, time(0), tzinfo=permissions.PLANT_TIMEZONE)
                 for d in (monday, monday + timedelta(days=7)))


def _fail(status, code, en, es):
    raise HTTPException(status, {'error_code': code, 'message': en, 'message_es': es})


def require_michael(identity):
    """Michael by tapped name, own key, key session or PIN. Other names and shared keys: refused."""
    if (identity.get('key_kind') == 'actor' and identity.get('id') is not None
            and permissions.role_of(identity) in (permissions.OWNER, permissions.SELECTED_OWNER)):
        return identity
    _fail(403, 'OWNER_ONLY', 'Only Michael can open the weekly view.', 'Solo Michael puede abrir la vista semanal.')


# ---------------------------------------------------------------------------
# Small helpers
# ---------------------------------------------------------------------------
def _rows(cur, sql, args=()):
    cur.execute(sql, args)
    return [dict(row) for row in cur.fetchall()]


class People:
    """Actor id or stored operator name -> the name on the four buttons."""
    def __init__(self, cur):
        self.by_id = {}
        for row in _rows(cur, 'SELECT id,name,role FROM actors'):
            self.by_id[row['id']] = 'Michael' if row['role'] == permissions.OWNER else row['name']
        self.by_name = {row['name']: self.by_id[row['id']] for row in _rows(cur, 'SELECT id,name FROM actors')}
        cur.execute("SELECT to_regclass('public.person_choices') AS t")
        if cur.fetchone()['t']:
            for row in _rows(cur, 'SELECT actor_id,display_name FROM person_choices ORDER BY sort_order'):
                self.by_id[row['actor_id']] = row['display_name']

    def name(self, actor_id=None, operator=None):
        """(English, Spanish)"""
        known = self.by_id.get(actor_id) or self.by_name.get(operator)
        if known:
            return known, known
        if not operator or operator in ('legacy-shared-key', 'dashboard'):
            return 'Shared key, no name', 'Clave compartida, sin nombre'
        return operator, operator


def _row(key, at, kind, who, what, *, reason=None, reason_code=None, note=None, rules=(), details=(), receipt=None,
         happened_at=None, voided=False, exception_kind=None):
    """One line of the list. `what`, `who`, `reason` and each detail are (English, Spanish)."""
    at = at.astimezone(permissions.PLANT_TIMEZONE)
    note = ' '.join(str(note).split()) if note else None
    if note and reason and note.lower() in (reason[0].lower(), reason[1].lower()):
        note = None
    return {'key': key, 'at': at.isoformat(),
            'happened_at': happened_at.astimezone(permissions.PLANT_TIMEZONE).isoformat()
            if happened_at and happened_at.astimezone(permissions.PLANT_TIMEZONE).date() != at.date() else None,
            'kind': kind, 'exception_kind': exception_kind, 'who_en': who[0], 'who_es': who[1],
            'what_en': what[0], 'what_es': what[1],
            'details': [{'en': d[0], 'es': d[1]} for d in details],
            'reason_en': reason[0] if reason else None, 'reason_es': reason[1] if reason else None,
            'reason_code': reason_code, 'note': note,
            'highlighted': bool(rules), 'why': [{'code': r, 'en': RULES[r][0], 'es': RULES[r][1]} for r in rules],
            'receipt_number': receipt, 'voided': voided}


def _subject(product, lot):
    product = product or '?'
    return (f'{product}, lot {lot}', f'{product}, lote {lot}') if lot else (product, product)


def _reason(catalog, code):
    """A fixed reason's two labels. Other text was typed by the person and is their note."""
    if not code:
        return None
    row = catalog.reason(code)
    if row['label_en'] == code:             # not one of the fixed reasons
        return None
    return row['label_en'], row['label_es'] or row['label_en']


# ---------------------------------------------------------------------------
# 1. Entries with a receipt
# ---------------------------------------------------------------------------
def _receipts(api, cur, catalog, people, start, end):
    numbers = [r['receipt_number'] for r in _rows(cur, """
        SELECT receipt_number FROM write_tickets
        WHERE status='committed' AND receipt_number IS NOT NULL AND committed_at >= %s AND committed_at < %s
          AND action IN ('adjust','found','make','pack') ORDER BY id""", (start, end))]
    rows = []
    for number, (receipt, ticket) in shift_receipts.load(api, cur, numbers, catalog).items():
        action, response = ticket['action'], ticket['response'] or {}
        day = receipt['happened_at'].astimezone(permissions.PLANT_TIMEZONE).date()
        source = shift_summary.receipt_row(api, cur, catalog, number, day, receipt=receipt, ticket=ticket)
        base = {'receipt': number, 'happened_at': receipt['happened_at'],
                'voided': source['effective_status'] == 'voided'}
        who = people.name(ticket['actor_id'], ticket['operator_id'])
        subject = _subject((source['product'] or {}).get('name'), (source['lot'] or {}).get('lot_code'))
        if action in ('adjust', 'found'):
            rows.append(_correction(number, receipt['entered_at'], ticket, source, subject, who, base))
            continue
        details, rules, reasons, notes = [], [], [], []
        for review in response.get('ingredient_review') or []:
            bare = {**review, 'reason_code': None, 'note': None}
            details.append((formula_entry.describe(bare, 'en'), formula_entry.describe(bare, 'es')))
            if review.get('reason_code') not in (oat_bran_substitution.REASON, coconut_choice.REASON):
                rules.append('RECIPE')          # the automatic oat bran swap and the approved coconut choice: listed, not highlighted
            if review.get('reason_code'):
                reasons.append(tuple(formula_entry.reason_label(review['reason_code'], lang) for lang in ('en', 'es')))
            notes.append(review.get('note'))
        if not response.get('ingredient_review'):       # a Make not entered from the formula: only the swap is saved
            for swap in response.get('auto_substitutions') or []:
                details.append((swap['message_en'], swap['message_es']))
                reasons.append(tuple(formula_entry.reason_label(oat_bran_substitution.REASON, lang) for lang in ('en', 'es')))
            choice = response.get('coconut_choice') or {}
            if choice.get('differs'):
                details.append((choice['message_en'], choice['message_es']))
                reasons.append(tuple(formula_entry.reason_label(coconut_choice.REASON, lang) for lang in ('en', 'es')))
        for item in response.get('batch_yield') or []:
            done = item['kind'] == 'finished'
            pct = f' ({item["difference_pct"]:+.1f}%)'.replace('-', '−') if item.get('difference_pct') is not None else ''
            total = lb(item['total_difference_lb'], signed=True)
            details.append((f'{"Batch finished" if done else "Packed more than booked"}: lot {item["lot_code"]}, '
                            f'{total} lb of {lb(item["booked_lb"])} lb booked{pct}',
                            f'{"Lote terminado" if done else "Empacado más de lo registrado"}: lote {item["lot_code"]}, '
                            f'{total} lb de {lb(item["booked_lb"])} lb registradas{pct}'))
            if item['highlighted']:
                rules.append('YIELD')
        if any(flag['code'] == 'KOSHER_DOWNGRADE' for flag in source['flags']):
            details.append(('Extra-kosher batch packed as regular', 'Lote extra-kosher empacado como regular'))
        notes.append((ticket['draft'] or {}).get('note'))
        if details:
            reasons, notes = list(dict.fromkeys(reasons)), list(dict.fromkeys(n for n in notes if n))
            rows.append(_row(f'receipt:{number}', receipt['entered_at'], action, who, subject, details=details,
                             rules=list(dict.fromkeys(rules)), note='; '.join(notes),
                             reason=tuple('; '.join(r[i] for r in reasons) for i in (0, 1)) if reasons else None, **base))
    return rows


def _correction(number, entered_at, ticket, source, subject, who, base):
    detail, response, draft = source['detail'], ticket['response'] or {}, ticket['draft'] or {}
    review = response.get('correction_review') or draft.get('correction_review') or {}
    delta, move = float(detail['delta_lb']), detail.get('move')
    what = tuple(f'{s}: {lb(delta, signed=True)} lb' for s in subject)
    if move:
        what = (f'{subject[0]}: {lb(delta)} lb moved here from lot {move["used_lot_code"]}',
                f'{subject[1]}: {lb(delta)} lb traídas aquí del lote {move["used_lot_code"]}')
    entry = (response.get('wrong_lot') or {}).get('entry')      # 118: the batch or shipment that was recorded wrong
    rules = [rule for rule in review.get('rules') or [] if rule in RULES]
    if not review and review_items.is_large(delta):
        rules = ['OVER_500_LB']             # an entry from before the review was stored
    details = []
    if entry:
        details.append((f'Corrected entry: {entry["label"]}', f'Entrada corregida: {entry["label_es"]}'))
    if review.get('pct_of_book') is not None:
        share, book = review['pct_of_book'] * 100, lb(review['book_balance_before'])
        details.append((f'{f"{share:.0f}%" if share >= 1 else "Under 1%"} of the {book} lb on the lot',
                        f'{f"{share:.0f}%" if share >= 1 else "Menos del 1%"} de las {book} lb del lote'))
    reason = detail['reason_code']
    notes = (detail.get('note'), draft.get('notes_es') if ticket['action'] == 'found' else None)
    return _row(f'receipt:{number}', entered_at, ticket['action'], who, what, details=details, rules=rules,
                reason=(reason['label_en'], reason['label_es'] or reason['label_en']) if reason else None,
                reason_code=reason['code'] if reason else None, note='; '.join(dict.fromkeys(n for n in notes if n)), **base)


# ---------------------------------------------------------------------------
# 2. Adjustments without a receipt of their own (old direct route, GPTs, counts posted by a closed item)
# ---------------------------------------------------------------------------
def _other_adjustments(cur, catalog, people, start, end):
    rows = []
    yields = ('NOT EXISTS (SELECT 1 FROM batch_yield_differences y WHERE y.yield_transaction_id=t.id)'
              if batch_yield.live(cur) else 'true')
    for txn in _rows(cur, f"""
        SELECT t.id, t.created_at, t.occurred_at, t.operator_id, t.entered_by_actor_id, t.reason_code, t.adjust_reason,
               COALESCE(t.receipt_number, w.receipt_number) AS receipt_number, c.effective_status,
               c.effective_record->>'notes' AS notes
        FROM transactions t JOIN ledger_current_transactions c ON c.id=t.id
        LEFT JOIN write_tickets w ON w.id=t.ticket_id
        WHERE t.type='adjust' AND t.created_at >= %s AND t.created_at < %s
          AND (w.id IS NULL OR w.action NOT IN ('adjust','found')) AND {yields}
        ORDER BY t.id""", (start, end)):
        lines = _rows(cur, """
            SELECT l.quantity_lb, p.name AS product, x.lot_code,
                   (SELECT COALESCE(sum(b.quantity_lb),0) FROM (""" + reconciliation._LINES_AT + """) b
                    WHERE b.lot_id=l.lot_id AND b.transaction_id < l.transaction_id) AS book,
                   f.reason_notes, f.reason_notes_es
            FROM ledger_current_transaction_lines l JOIN products p ON p.id=l.product_id
            LEFT JOIN lots x ON x.id=l.lot_id
            LEFT JOIN LATERAL (SELECT a.reason_notes, a.reason_notes_es FROM inventory_adjustments a
                               WHERE a.lot_id=l.lot_id AND a.adjustment_type='found' AND a.quantity_adjustment=l.quantity_lb
                                 AND abs(extract(epoch FROM a.created_at-%(at)s)) < 10   -- saved in the same step
                               ORDER BY abs(extract(epoch FROM a.created_at-%(at)s)), a.id LIMIT 1) f ON true
            WHERE l.transaction_id=%(id)s ORDER BY l.id""",
            {'id': txn['id'], 'at': txn['created_at'], 'tx_ids': None})     # the book as it stood then: later voids aside
        is_found = (txn['notes'] or '').startswith(('Found inventory: ', 'Found inventory with new product: '))  # the old direct routes
        rules, texts = [], []
        for line in lines:
            delta, book = float(line['quantity_lb']), float(line['book'])
            texts.append(tuple(f'{s}: {lb(delta, signed=True)} lb' for s in _subject(line['product'], line['lot_code'])))
            if review_items.is_large(delta):
                rules.append('OVER_500_LB')
            if is_found:
                continue                        # a new lot starts empty: the size of the lot says nothing
            if txn['adjust_reason'] == 'Weekly staging count' and not staging_highlight(delta, book):
                continue
            if line['lot_code'] and book <= review_items.EPSILON:
                rules.append('BOOK_BALANCE_NOT_POSITIVE')
            elif line['lot_code'] and abs(delta) > review_items.LARGE_CORRECTION_PCT * book + review_items.EPSILON:
                rules.append('OVER_10_PERCENT_OF_BOOK')
        if txn['reason_code'] in review_items.UNKNOWN_REASONS:
            rules.append('REASON_UNKNOWN')
        # "Adjustment: -400 lb — the typed words": only the words after the dash are the person's.
        typed = (txn['notes'] or '').partition(' — ')[2]
        words = txn['adjust_reason'] if txn['adjust_reason'] != txn['reason_code'] else None
        found = [line[k] for line in lines for k in ('reason_notes', 'reason_notes_es')] if is_found else []
        rows.append(_row(f'transaction:{txn["id"]}', txn['created_at'], 'found' if is_found else 'adjust',
                         people.name(txn['entered_by_actor_id'], txn['operator_id']),
                         texts[0] if texts else ('Adjustment', 'Ajuste'), details=texts[1:],
                         rules=list(dict.fromkeys(rules)), reason=_reason(catalog, txn['reason_code']),
                         reason_code=txn['reason_code'],
                         note='; '.join(dict.fromkeys(t for t in (words, typed, *found) if t)),
                         receipt=txn['receipt_number'], happened_at=txn['occurred_at'],
                         voided=txn['effective_status'] == 'voided'))
    return rows


# ---------------------------------------------------------------------------
# 3. Voids, restores and changed entries
# ---------------------------------------------------------------------------
def _ledger_corrections(cur, catalog, people, start, end):
    events = _rows(cur, """
        SELECT c.id::text AS id, c.target_table, c.target_id, c.event_type, c.previous_values, c.replacement_values,
               c.reason, c.operator_id, c.created_at, t.id AS transaction_id, t.type, t.receipt_number,
               w.receipt_number AS own_receipt, w.actor_id, w.payload->>'reason' AS ticket_reason,
               w.payload->>'note' AS ticket_note
        FROM ledger_corrections c
        LEFT JOIN transaction_lines tl ON c.target_table='transaction_lines' AND tl.id=c.target_id
        LEFT JOIN transactions t ON t.id = CASE WHEN c.target_table='transactions' THEN c.target_id ELSE tl.transaction_id END
        LEFT JOIN write_tickets w ON w.action='void' AND w.status='committed' AND w.result_ref->>'correction_id'=c.id::text
        WHERE c.created_at >= %s AND c.created_at < %s ORDER BY c.created_at, c.id""", (start, end))
    ids = [e['transaction_id'] for e in events if e['transaction_id']]
    lines, yields = {}, set()
    for line in _rows(cur, """SELECT l.transaction_id, l.quantity_lb, p.name AS product, x.lot_code
                              FROM ledger_current_transaction_lines l JOIN products p ON p.id=l.product_id
                              LEFT JOIN lots x ON x.id=l.lot_id WHERE l.transaction_id=ANY(%s) ORDER BY l.id""", (ids,)):
        lines.setdefault(line['transaction_id'], []).append(line)
    if batch_yield.live(cur):
        yields = {r['id'] for r in _rows(cur, 'SELECT yield_transaction_id AS id FROM batch_yield_differences '
                                              'WHERE yield_transaction_id=ANY(%s)', (ids,))}
    rows, changes = [], {}
    for event in events:
        if event['event_type'] == 'amend':
            same = (event['reason'], event['operator_id'], event['created_at'].replace(second=0, microsecond=0))
            changes.setdefault(same, []).append(event)     # one decision often changes several lines
            continue
        if event['transaction_id'] in yields:
            continue                                       # voided or restored together with its Pack, listed there
        entry = ENTRY_TYPES.get(event['type'], (event['type'] or '?',) * 2)
        mine = lines.get(event['transaction_id']) or []
        # What the entry was about: the line that came in (the batch, the cases), otherwise the largest.
        main_line = max((l for l in mine if l['quantity_lb'] > 0), key=lambda l: l['quantity_lb'],
                        default=max(mine, key=lambda l: abs(l['quantity_lb']), default=None))
        subject = _subject(main_line['product'], main_line['lot_code']) if main_line else ('', '')
        amount = f', {lb(main_line["quantity_lb"], signed=True)} lb' if main_line else ''
        number = f' {event["receipt_number"]}' if event['receipt_number'] else ''
        raw = event['ticket_reason'] or event['reason']
        reason = _reason(catalog, raw)
        rows.append(_row(f'ledger:{event["id"]}', event['created_at'], event['event_type'],
                         people.name(event['actor_id'], event['operator_id']),
                         tuple(f'{entry[i]}{number}: {subject[i]}{amount}' for i in (0, 1)),
                         rules=['OVER_500_LB'] if any(review_items.is_large(float(l['quantity_lb'])) for l in mine) else [],
                         reason=reason, reason_code=raw if reason else None,
                         note='; '.join(t for t in (None if reason else raw, event['ticket_note']) if t),
                         receipt=event['own_receipt'] or event['receipt_number']))
    for (reason, operator, _), group in changes.items():
        details, big = [], False
        for event in group:
            text, pounds = _change(catalog, event)
            details.append(text)
            big = big or review_items.is_large(pounds)
        count = len(group)
        rows.append(_row(f'ledger:{group[0]["id"]}', group[-1]['created_at'], 'amend', people.name(operator=operator),
                         ('1 saved entry changed', '1 entrada guardada cambiada') if count == 1 else
                         (f'{count} saved lines changed', f'{count} líneas guardadas cambiadas'),
                         details=details, rules=['OVER_500_LB'] if big else [], note=reason,
                         receipt=group[0]['receipt_number']))
    return rows


def _short(text, limit=200):
    text = ' '.join(str(text or '—').split())
    return text if len(text) <= limit else text[:limit - 1].rstrip() + '…'


def _change(catalog, event):
    """((English, Spanish), pounds that moved) for one changed entry: only the fields that really changed."""
    before, after = event['previous_values'] or {}, event['replacement_values'] or {}
    texts, pounds = ([], []), 0.0

    def shown(field, value):
        if value is None:
            return '—'
        if field == 'product_id':
            return catalog.product(value)['name']
        if field == 'lot_id':
            return (catalog.lot(value) or {}).get('lot_code') or str(value)
        return lb(value, signed=True) if field == 'quantity_lb' else str(value)
    for field, value in after.items():
        if field not in CHANGED_FIELDS or before.get(field) == value:
            continue
        for i in (0, 1):
            texts[i].append(f'{CHANGED_FIELDS[field][i]}: ' + (
                _short(value) if field == 'notes' else f'{shown(field, before.get(field))} → {shown(field, value)}'))
        if field == 'quantity_lb':
            pounds = max(pounds, abs(float(value or 0) - float(before.get(field) or 0)))
        elif field in ('product_id', 'lot_id'):
            pounds = max(pounds, abs(float(after.get('quantity_lb') or before.get('quantity_lb') or 0)))
    entry = ENTRY_TYPES.get(event['type'], (event['type'] or '?',) * 2)
    number = event['receipt_number'] or f'#{event["transaction_id"]}'
    return tuple(f'{entry[i]} {number}: ' + ('; '.join(texts[i]) or ('other details', 'otros datos')[i])
                 for i in (0, 1)), pounds


# ---------------------------------------------------------------------------
# 4. Review items: closed and waived in the week, and opened in it
# ---------------------------------------------------------------------------
def _review_items(cur, people, start, end):
    rows = []
    for item in _rows(cur, """
        SELECT e.id, e.kind, e.status, e.opened_at, e.due_at, e.resolved_at, e.resolved_by_actor_id, e.resolution_kind,
               e.resolution_note, e.resolution_receipt_number, e.detail, e.receipt_number AS source_receipt,
               p.name AS product, l.lot_code, so.order_number, w.receipt_number AS ticket_receipt, w.actor_id,
               w.operator_id
        FROM exceptions e LEFT JOIN products p ON p.id=e.product_id LEFT JOIN lots l ON l.id=e.lot_id
        LEFT JOIN shipments s ON s.id=e.shipment_id
        LEFT JOIN sales_orders so ON so.id=COALESCE(e.sales_order_id, s.sales_order_id)
        LEFT JOIN LATERAL (SELECT receipt_number, actor_id, operator_id FROM write_tickets
                           WHERE id=e.ticket_id OR receipt_number=e.receipt_number
                           ORDER BY (id=e.ticket_id) DESC NULLS LAST LIMIT 1) w ON true
        WHERE (e.resolved_at >= %(start)s AND e.resolved_at < %(end)s)
           OR (e.opened_at >= %(start)s AND e.opened_at < %(end)s AND (e.resolved_at IS NULL OR e.resolved_at >= %(end)s))
        ORDER BY e.id""", {'start': start, 'end': end}):
        closed = item['resolved_at'] is not None and start <= item['resolved_at'] < end
        source = item['source_receipt'] or item['ticket_receipt']
        parts = [_subject(item['product'], item['lot_code'])] if item['product'] else []
        if not item['product'] and item['lot_code']:
            parts.append((f'lot {item["lot_code"]}', f'lote {item["lot_code"]}'))
        if item['order_number']:
            parts.append((f'order {item["order_number"]}', f'pedido {item["order_number"]}'))
        short = (item['detail'] or {}).get('short_lb')
        if item['kind'] == 'SHORTAGE' and short is not None:
            parts.append((f'{lb(short)} lb short', f'faltan {lb(short)} lb'))
        what = tuple(', '.join(p[i] for p in parts) for i in (0, 1))
        maker = people.name(item['actor_id'], item['operator_id']) if item['operator_id'] or item['actor_id'] else None
        details = []
        if source:
            details.append((f'Entry {source}' + (f' by {maker[0]}' if maker else ''),
                            f'Entrada {source}' + (f' de {maker[1]}' if maker else '')))
        if not closed:
            day = _day(item['due_at'])
            state = (('Still open' + (f', due {day[0]}' if day else ''), 'Sigue abierto' + (f', vence el {day[1]}' if day else ''))
                     if item['resolved_at'] is None else
                     tuple(f'{w} {d}' for w, d in zip(('Closed later, on', 'Cerrado después, el'), _day(item['resolved_at']))))
            rows.append(_row(f'opened:{item["id"]}', item['opened_at'], 'review_opened',
                             maker or ('Factory Ledger', 'Factory Ledger'), what, details=details + [state],
                             receipt=source, exception_kind=item['kind']))
            continue
        words = CLOSE_WORDS.get(item['resolution_kind'], (str(item['resolution_kind'] or '?').replace('_', ' '),) * 2)
        details.append(tuple(f'{w} {d}' for w, d in zip(('Opened', 'Abierto el'), _day(item['opened_at']))))
        rules = []
        if item['status'] == 'waived' and item['kind'] in PHOTO_KINDS:
            rules.append('PHOTO_WAIVED')
        if (people.by_id.get(item['resolved_by_actor_id']) == NOTE_ONLY_PERSON
                and item['resolution_kind'] not in CHECKED_CLOSES):
            rules.append('NOTE_ONLY')
        rows.append(_row(f'closed:{item["id"]}', item['resolved_at'],
                         'review_waived' if item['status'] == 'waived' else 'review_closed',
                         people.name(item['resolved_by_actor_id']) if item['resolved_by_actor_id']
                         else ('Factory Ledger', 'Factory Ledger'),
                         what, details=details, rules=rules, reason=words, reason_code=item['resolution_kind'],
                         note=item['resolution_note'], receipt=item['resolution_receipt_number'] or source,
                         exception_kind=item['kind']))
    return rows


def _day(value):
    """'Dec 8' / '8 dic' for an instant or a date; None stays None."""
    if value is None:
        return None
    if isinstance(value, datetime):
        value = value.astimezone(permissions.PLANT_TIMEZONE).date()
    return shift_summary.short_date(value, 'en'), shift_summary.short_date(value, 'es')


# ---------------------------------------------------------------------------
# 5. Coconut batches nobody finished
# ---------------------------------------------------------------------------
def _unfinished(cur, people, start, end, now):
    """Batches past their two business days at the end of any day of the week, so one finished
    late in the same week still shows. The day is the deadline: for a batch still open from an
    earlier week, it lies before this week."""
    last = min(end, now)
    moments = [start]
    while moments[-1] < last:
        moments.append(min(last, datetime.combine(moments[-1].date() + timedelta(days=1), time(0),
                                                  tzinfo=permissions.PLANT_TIMEZONE)))
    found, still = {}, set()
    for moment in moments:                  # the first is Monday 00:00: a batch finished that Monday still counts
        batches = reconciliation._unfinished_batches(cur, moment)
        still = {b['lot_id'] for b in batches}
        found.update({b['lot_id']: {**b, 'seen_at': moment} for b in batches})
    rows = []
    for lot_id, batch in found.items():
        # The Make that counts (made_at is its time): never one that was already voided then.
        [maker] = _rows(cur, 'SELECT t.operator_id, t.entered_by_actor_id, t.receipt_number FROM (' + reconciliation._LINES_AT
                        + """) x JOIN transactions t ON t.id=x.transaction_id
                           WHERE x.lot_id=%(lot)s AND x.type='make' AND x.quantity_lb>0 ORDER BY t.created_at, t.id LIMIT 1""",
                        {'at': batch['seen_at'], 'tx_ids': None, 'lot': lot_id})
        made = _day(batch['made_at'])
        left = lb(batch['balance_lb'])
        state = ((f'{left} lb still on the batch', f'quedan {left} lb en el lote') if lot_id in still else
                 ('Finished after the deadline', 'Terminado después del plazo'))
        rows.append(_row(f'unfinished:{lot_id}', batch['due_at'], 'unfinished',
                         people.name(maker['entered_by_actor_id'], maker['operator_id']),
                         _subject(batch['product_name'], batch['lot_code']),
                         details=[(f'Made {made[0]}', f'Producido el {made[1]}'), state],
                         rules=['UNFINISHED'], receipt=maker['receipt_number']))
    return rows


# ---------------------------------------------------------------------------
# 6. Orders closed, cancelled, changed or reopened; shifts confirmed
# ---------------------------------------------------------------------------
# An order leaves the open list through its own ticket, a status ticket, or (older screens) no ticket.
ORDER_EXIT = """(w.status='committed' AND (w.action IN ('close_order','cancel_order')
                  OR (w.action='update_order_status' AND w.payload->>'status' IN ('cancelled','invoiced'))))"""


def _orders(cur, people, start, end):
    rows = []
    for t in _rows(cur, f"""
        SELECT 'receipt:'||w.receipt_number AS key, w.receipt_number, w.actor_id, w.operator_id, w.committed_at AS at,
               CASE WHEN w.action='cancel_order' OR w.payload->>'status'='cancelled' THEN 'cancel_order' ELSE 'close_order' END AS kind,
               w.payload->>'reason' AS reason, w.payload->>'note' AS note, so.order_number, c.name AS customer
        FROM write_tickets w LEFT JOIN sales_orders so ON so.id::text=w.payload->>'order_id'
        LEFT JOIN customers c ON c.id=so.customer_id
        WHERE {ORDER_EXIT} AND w.committed_at >= %(start)s AND w.committed_at < %(end)s
        UNION ALL
        SELECT 'order:'||so.id, NULL, NULL, so.state_changed_by, so.state_changed_at,
               CASE WHEN so.state='cancelled' THEN 'cancel_order' ELSE 'close_order' END,
               so.state_reason, so.state_note, so.order_number, c.name
        FROM sales_orders so LEFT JOIN customers c ON c.id=so.customer_id
        WHERE so.state IN ('closed','cancelled') AND so.state_changed_at >= %(start)s AND so.state_changed_at < %(end)s
          AND NOT EXISTS (SELECT 1 FROM write_tickets w WHERE {ORDER_EXIT} AND w.payload->>'order_id'=so.id::text
                          -- the ticket that made this change: same outcome, committed moments after it
                          AND (w.action='cancel_order' OR w.payload->>'status' IS NOT DISTINCT FROM 'cancelled')=(so.state='cancelled')
                          AND w.committed_at >= so.state_changed_at AND w.committed_at < so.state_changed_at + interval '60 seconds')
        ORDER BY at""", {'start': start, 'end': end}):
        what = ', '.join(x for x in (t['order_number'], t['customer']) if x)
        rows.append(_row(t['key'], t['at'], t['kind'], people.name(t['actor_id'], t['operator_id']), (what, what),
                         reason_code=t['reason'], note=t['note'], receipt=t['receipt_number']))
    return rows


ORDER_CHANGES = ('update_order_line', 'add_order_lines', 'cancel_order_line', 'update_order_header', 'reopen_order')
HEADER_FIELDS = {'customer_id': ('customer', 'cliente'), 'customer_po': ('customer PO', 'PO del cliente'),
                 'requested_ship_date': ('ship-by date', 'fecha de envío'), 'notes': ('note', 'nota'),
                 'notes_es': ('Spanish note', 'nota en español')}


def _amount(value):
    """Pounds as typed: 1,092.54, never rounded to a whole pound."""
    return f'{float(value or 0):,.2f}'.rstrip('0').rstrip('.')


def _line_text(line):
    """'Pallets: 2 each' / 'Classic Granola: 800 lb' for one ordered line."""
    if line.get('is_service') or not line.get('quantity_lb'):
        unit = line.get('original_unit') or line.get('unit') or ''
        return f'{line.get("product") or "?"}: {_amount(line.get("original_quantity") or line.get("quantity"))} {unit}'.strip()
    return f'{line.get("product") or "?"}: {_amount(line["quantity_lb"])} lb'


def _order_changes(cur, people, start, end):
    """Orders changed after they were entered, and reopened ones. Every change goes through a ticket
    (the direct routes have had none since November 10, 2026); what it replaced is on the ticket's draft."""
    rows = []
    for t in _rows(cur, """
        SELECT w.receipt_number, w.actor_id, w.operator_id, w.committed_at AS at, w.action, w.payload, w.response, w.draft,
               so.order_number, c.name AS customer, p.name AS product, sol.quantity_lb AS line_lb
        FROM write_tickets w LEFT JOIN sales_orders so ON so.id::text=w.payload->>'order_id'
        LEFT JOIN customers c ON c.id=so.customer_id
        LEFT JOIN sales_order_lines sol ON sol.id::text=w.payload->>'line_id' LEFT JOIN products p ON p.id=sol.product_id
        WHERE w.status='committed' AND w.action=ANY(%s) AND w.committed_at >= %s AND w.committed_at < %s
        ORDER BY w.id""", (list(ORDER_CHANGES), start, end)):
        if isinstance(t['response'], dict) and t['response'].get('replayed'):
            continue
        try:
            what, kind, details, note = _order_change(t)
        except Exception:   # a ticket saved in an unknown shape still shows: who, when and which order
            logger.exception('WEEKLY_VIEW order ticket not understood receipt=%s', t['receipt_number'])
            what = ', '.join(x for x in (t['order_number'], t['customer']) if x)
            kind, details, note = 'reopen_order' if t['action'] == 'reopen_order' else 'order_changed', [], None
        # The recorded response is evidence even when an older ticket lacks the full detail shape.
        saved = t['response'] if isinstance(t['response'], dict) else {}
        rules = []
        if saved.get('after_shipping'):
            rules.append('AFTER_SHIPPING')
        elif saved.get('dropped_rest'):
            rules.append('DROPPED_REST')
            note = saved['dropped_rest'].get('reason') or note
        rows.append(_row(f'receipt:{t["receipt_number"]}', t['at'], kind, people.name(t['actor_id'], t['operator_id']),
                         (what, what), details=details, note=note, receipt=t['receipt_number'], rules=rules))
    # Reopened on the older direct route: no ticket, only the order itself says so, and only until
    # its next close or cancel (the order keeps its latest change, not a history).
    for o in _rows(cur, """
        SELECT so.id, so.order_number, so.state_changed_at AS at, so.state_changed_by, so.state_note, c.name AS customer
        FROM sales_orders so LEFT JOIN customers c ON c.id=so.customer_id
        WHERE so.state='open' AND so.state_changed_at >= %(start)s AND so.state_changed_at < %(end)s
          AND COALESCE(so.state_changed_by,'') NOT LIKE 'migration-%%'
          AND NOT EXISTS (SELECT 1 FROM write_tickets w WHERE w.status='committed' AND w.action='reopen_order'
                          AND w.payload->>'order_id'=so.id::text AND w.committed_at >= so.state_changed_at
                          AND w.committed_at < so.state_changed_at + interval '60 seconds')
        ORDER BY so.id""", {'start': start, 'end': end}):
        what = ', '.join(x for x in (o['order_number'], o['customer']) if x)
        rows.append(_row(f'order:{o["id"]}', o['at'], 'reopen_order', people.name(operator=o['state_changed_by']),
                         (what, what), note=o['state_note']))
    return rows


def _order_change(t):
    """(order and customer, kind, details, note) of one committed order ticket."""
    action, payload, response, draft = t['action'], t['payload'] or {}, t['response'] or {}, t['draft'] or {}
    before = draft.get('order') or {}
    # Someone else changed the order between the draft and Record: the draft's old values are not what was replaced.
    moved = bool(response.get('state_changed'))
    # The customer the order had then, not the one it has today; left out when the draft cannot prove it.
    what = ', '.join(x for x in (t['order_number'], None if moved else before.get('customer') or t['customer']) if x)
    kind, details, note = 'order_changed', [], payload.get('reason')
    shipped = response.get('after_shipping')
    if shipped:
        kind, note = 'order_quantity_corrected', shipped.get('reason')
        old, new, sent = (_amount(shipped[k]) for k in ('old_quantity_lb', 'new_quantity_lb', 'shipped_lb'))
        details = [(f'{shipped["product"]}: {old} lb → {new} lb ordered', f'{shipped["product"]}: {old} lb → {new} lb pedidas'),
                   (f'{sent} lb shipped; the shipment and the stock did not change',
                    f'{sent} lb enviadas; el envío y el inventario no cambiaron')]
    elif action == 'update_order_line':
        product = t['product'] or '?'
        if payload.get('quantity_lb') is not None:
            new, old = _amount(payload['quantity_lb']), None if moved else _old_quantity(draft)
            details.append((f'{product}: now {new} lb' + (f' (was about {old} lb)' if old else ''),
                            f'{product}: ahora {new} lb' + (f' (antes unas {old} lb)' if old else '')))
        if payload.get('unit_price') is not None:
            price = _price(payload['unit_price'])
            details.append((f'{product}: price now {price}', f'{product}: precio ahora {price}'))
    elif action == 'add_order_lines':
        details = [(f'Added {text}', f'Agregado {text}') for text in map(_line_text, response.get('lines_added') or [])]
    elif action == 'cancel_order_line':
        text = f'{t["product"] or "?"}' + (f', {_amount(t["line_lb"])} lb' if t['line_lb'] else '')
        details = [(f'Line cancelled: {text}', f'Línea cancelada: {text}')]
    elif action == 'update_order_header':
        for field, names in HEADER_FIELDS.items():   # not allow_duplicate_po: a permission, not a change
            if field not in (payload.get('fields') or []):
                continue
            old = before.get('customer' if field == 'customer_id' else field)
            new = response.get('customer_name') if field == 'customer_id' else payload.get(field)
            if field in ('notes', 'notes_es'):
                details.append(tuple(f'{name}: {_short(new)}' for name in names))
                continue
            (old_en, old_es), (new_en, new_es) = ((_ship_date(old), _ship_date(new)) if field == 'requested_ship_date'
                                                  else ((old or '—',) * 2, (new or '—',) * 2))
            details.append((f'{names[0]}: now {new_en}', f'{names[1]}: ahora {new_es}') if moved else
                           (f'{names[0]}: {old_en} → {new_en}', f'{names[1]}: {old_es} → {new_es}'))
    else:
        kind, note = 'reopen_order', payload.get('note')
    return what, kind, details, note


def _old_quantity(draft):
    """The pounds before the change, to the whole pound: only the sentence on the draft holds them."""
    found = re.search(r'quantity ([\d,.]+) lb → ', draft.get('summary') or '')
    return found.group(1) if found else None


def _price(value):
    """$1.61, or $1.6125 when the price has more decimals."""
    return f'${value:,.2f}' if abs(round(value, 2) - value) < 1e-9 else f'${value:,.4f}'.rstrip('0')


def _ship_date(value):
    return _day(date.fromisoformat(str(value)[:10])) if value else ('none', 'ninguna')


def _shifts(cur, people, start, end):
    rows = []
    for s in _rows(cur, 'SELECT id,business_date,actor_id,outcome,notes,confirmed_at FROM shift_confirmations '
                        'WHERE confirmed_at >= %s AND confirmed_at < %s ORDER BY id', (start, end)):
        day = _day(s['business_date'])
        missing = s['outcome'] == 'discrepancy'
        rows.append(_row(f'shift:{s["id"]}', s['confirmed_at'], 'shift_missing' if missing else 'shift_confirmed',
                         people.name(s['actor_id']), (f'Shift of {day[0]}', f'Turno del {day[1]}'), note=s['notes']))
    return rows


# ---------------------------------------------------------------------------
# The page and the Monday email
# ---------------------------------------------------------------------------
def build(api, cur, monday, now):
    start, end = week_bounds(monday)
    people, catalog = People(cur), shift_summary.Catalog(cur)
    rows = _receipts(api, cur, catalog, people, start, end)
    rows += _other_adjustments(cur, catalog, people, start, end)
    rows += _ledger_corrections(cur, catalog, people, start, end)
    rows += _review_items(cur, people, start, end)
    rows += _unfinished(cur, people, start, end, now)
    rows += _orders(cur, people, start, end)
    rows += _order_changes(cur, people, start, end)
    rows += _shifts(cur, people, start, end)
    rows.sort(key=lambda r: (datetime.fromisoformat(r['at']), r['key']), reverse=True)
    cur.execute("""SELECT count(*) AS open, count(*) FILTER (WHERE due_at < %s) AS overdue
                   FROM exceptions WHERE status IN ('open','escalated')""", (now,))
    waiting = dict(cur.fetchone())
    this_week = monday_of(now.astimezone(permissions.PLANT_TIMEZONE).date())
    return {'week': {'start': monday.isoformat(), 'end': (monday + timedelta(days=6)).isoformat(),
                     'previous': (monday - timedelta(days=7)).isoformat(),
                     'next': (monday + timedelta(days=7)).isoformat() if monday < this_week else None,
                     'current': monday == this_week},
            'plant_timezone': 'America/New_York', 'generated_at': now.isoformat(),
            'open_now': waiting, 'count': len(rows), 'highlighted': sum(r['highlighted'] for r in rows), 'rows': rows}


# The Monday email: (English, Spanish), one paragraph each. The steps name what the page and
# Exceptions really show ("Highlighted", "Receipt", "Open Exceptions"); change them together.
MONDAY_TEXT = (
    ('This is your weekly review from Factory Ledger. It comes every Monday morning and covers the week that ended '
     'yesterday, Monday to Sunday.',
     'Esta es su revisión semanal de Factory Ledger. Llega cada lunes por la mañana y cubre la semana que terminó '
     'ayer, de lunes a domingo.'),
    ('WHY YOU GET IT', 'POR QUÉ LA RECIBE'),
    ('The Week page lists what was corrected, changed or did not go as planned: stock corrections, voided entries, '
     'Makes and Packs that differed from the plan, unfinished batches, order changes and review items. Each line '
     'shows who did it, when, and the reason they gave. The point is to catch mistakes early and to notice a problem '
     'that keeps coming back.',
     'La página Semana muestra lo que se corrigió, se cambió o no salió como estaba previsto: correcciones de '
     'inventario, entradas anuladas, producciones y empaques distintos de lo previsto, lotes sin terminar, cambios '
     'en pedidos y asuntos de revisión. Cada línea muestra quién lo hizo, cuándo y el motivo que dio. El objetivo es '
     'detectar errores pronto y notar un problema que se repite.'),
    ('HOW TO WORK THROUGH THE PAGE', 'CÓMO REVISAR LA PÁGINA'),
    ('1. Open the page with the link below. Start with the lines marked "Highlighted". Each one '
     'says why it is marked, for example a correction over 500 lb. Some weeks have none.',
     '1. Abra la página con el enlace de abajo. Empiece por las líneas marcadas "Resaltado". Cada una '
     'dice por qué está marcada, por ejemplo una corrección de más de 500 lb. Algunas semanas no hay ninguna.'),
    ('2. Read the reason on every other line too. A line that is not highlighted can still carry an important note. '
     'If a note says not to ship something, tell Arturo and Luz right away: a note alone does not stop a shipment.',
     '2. Lea también el motivo de todas las demás líneas. Una línea sin resaltar puede tener una nota importante. Si '
     'una nota dice que algo no se debe enviar, avise a Arturo y a Luz de inmediato: una nota por sí sola no detiene '
     'un envío.'),
    ('3. If something is unclear, open the Receipt link on that line to see the full entry, then ask the person named '
     'on the line.',
     '3. Si algo no está claro, abra el enlace Recibo de esa línea para ver la entrada completa y pregunte a la '
     'persona que aparece en la línea.'),
    ('4. If an entry is wrong, have it corrected or voided in Factory Ledger. The Week page is only for reading; '
     'nothing can be changed there.',
     '4. Si una entrada está mal, pida que se corrija o se anule en Factory Ledger. La página Semana es solo para '
     'leer; ahí no se puede cambiar nada.'),
    ('5. Near the top, select "Open Exceptions" to see the review items that are open now. Start with the ones past '
     'their date. Use "Explain" to see what happened and "Resolve" to close an item. If you are not sure what '
     'happened, leave it open and find out first.',
     '5. Cerca del principio, seleccione "Abrir Excepciones" para ver los asuntos de revisión abiertos ahora. Empiece '
     'por los vencidos. Use "Explicar" para ver qué pasó y "Resolver" para cerrar un asunto. Si no está seguro de qué '
     'pasó, déjelo abierto y averígüelo primero.'),
    ('6. Look for repeats: the same product, person or reason more than once. Use "Week before" to compare.',
     '6. Busque repeticiones: el mismo producto, persona o motivo más de una vez. Use "Semana anterior" para '
     'comparar.'),
    ('WHEN YOU ARE DONE', 'CUÁNDO TERMINA'),
    ('You are done when you have read every line, you understand each highlighted one, and someone is working on every '
     'review item past its date. There is no button to press at the end.',
     'Termina cuando ha leído todas las líneas, entiende cada línea resaltada y alguien está atendiendo cada asunto '
     'vencido. No hay que presionar ningún botón al final.'),
    ('Only Michael can open the Week page. If this email was forwarded to you, go through the page together with '
     'Michael.',
     'Solo Michael puede abrir la página Semana. Si le reenviaron este correo, revise la página junto con Michael.'),
)


def monday_notice(cur, today):
    """Reminder rule (scripts/notice_reminders.py): Monday mornings, one email to Michael:
    what the page is for, how to work through it (MONDAY_TEXT), and a link to the week that ended
    yesterday. The list itself is never in the email."""
    if today.weekday() != 0:
        return []
    week = today - timedelta(days=7)
    first, last = _day(week), _day(today - timedelta(days=1))
    return [{'to': ['Michael'], 'kind': 'weekly_view', 'source_key': 'weekly-view',
             'subject': f'Factory Ledger: your week, {first[0]} to {last[0]}',
             'subject_es': f'Factory Ledger: su semana, del {first[1]} al {last[1]}',
             'body': '\n\n'.join(en for en, _ in MONDAY_TEXT),
             'body_es': '\n\n'.join(es for _, es in MONDAY_TEXT),
             'link': f'weekly.html?week={week.isoformat()}'}]


def register_routes(app, api):
    # Left out of the published API description on purpose: no GPT or connector may offer it.
    @app.get('/reports/weekly', include_in_schema=False)
    def weekly_view(request: Request, week: Optional[date] = None, _: bool = Depends(api.verify_api_key)):
        require_michael(write_tickets.identity(api, request))
        now = api.get_plant_now()
        today = now.astimezone(permissions.PLANT_TIMEZONE).date()
        monday = monday_of(week or today)
        if monday > today:
            _fail(422, 'WEEK_IN_FUTURE', 'This week has not started yet.', 'Esta semana aún no empieza.')
        if monday.year < 2020:
            _fail(422, 'WEEK_TOO_EARLY', 'Factory Ledger has no entries that old.',
                  'Factory Ledger no tiene entradas tan antiguas.')
        with api.get_transaction() as cur:
            return build(api, cur, monday, now)


def staging_highlight(delta, book):
    size = abs(delta)
    return size > 500 or (size >= 25 and size > 0.10 * max(0, book))
