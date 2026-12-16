"""Coconut batch yield rule (owner decisions 2026-12-10; replaces card A06).

A product with `products.batch_yield_factor` (migration 110: the six coconut
batch products only, granola is out of scope) follows this rule:

* Make: the weighed-output box stays optional. Left blank, Factory Ledger books
  number of batches x the formula's ingredient total (water included) x the
  factor: 364.18 lb per batch for sweetened (389.5 x 0.935), 312 lb for toasted
  (factor 1.0). A typed weighed output is used instead, as before.
* Pack: the form's "This finishes the batch" box is ticked by default.
  - Ticked, on a batch lot the person named: what is left on the lot after this
    pack is posted as a NEGATIVE yield difference, so the batch ends at zero.
  - A pack that takes more than the lot has (including a later pack on a batch
    already finished): the extra is posted as a POSITIVE yield difference
    instead of opening a shortage.
  - Either way only while the batch's total yield difference stays within
    AUTO_LIMIT_PCT (10%) of the booked output. Past that an over-pack opens a
    SHORTAGE as before, and a finish is refused on the draft (untick the box,
    or count the batch).
  - Unticked: nothing is written off; the batch stays open (a pack that takes more
    than the lot has is still a yield difference, as above). A batch with stock left
    and no finish shows on the daily review after UNFINISHED_BUSINESS_DAYS (2).
    Factory Ledger never zeroes a batch on its own.
* A yield difference over HIGHLIGHT_PCT (3%) AND over HIGHLIGHT_LB (25 lb) of
  the booked output is highlighted on the owner's weekly view.
* Only lots the person NAMED on the Pack form are settled: pounds typed per lot,
  or batches listed with the pounds blank (PR 269). With the box ticked such a
  list is split oldest batch first (pack_lot_list.oldest_first), so the older
  batches finish with nothing left over and the newest, which stays open, takes
  the rest. A FIFO pack (no lot named) keeps today's behaviour: Factory Ledger
  chose those lots, nobody confirmed them, so their leftovers are never written
  off on its guess.

The yield difference is its own `adjust` transaction (reason_code
'yield_difference', same person and time as the pack) linked to the pack in
`batch_yield_differences`. Voiding the pack voids it too (main.py
_append_transaction_correction); it cannot be voided on its own.
Ingredient consumption never changes (recipe x batches).
"""
from fastapi import HTTPException

MARKER = '110_batch_yield'
REASON = 'yield_difference'
HIGHLIGHT_PCT = 3.0
HIGHLIGHT_LB = 25.0
AUTO_LIMIT_PCT = 10.0
UNFINISHED_BUSINESS_DAYS = 2
EPSILON = 0.0001
TOO_LARGE = 'BATCH_YIELD_TOO_LARGE'
NOT_NAMED = 'BATCH_FINISH_NEEDS_LOT'
DIFFERENCE = 'BATCH_YIELD_DIFFERENCE'


def live(cur):
    cur.execute('SELECT 1 FROM migration_markers WHERE name=%s', (MARKER,))
    return cur.fetchone() is not None


def factor(cur, product):
    """The product's yield factor when the rule is live for it, else None."""
    value = (product or {}).get('batch_yield_factor')
    if value is None:
        return None
    return float(value) if live(cur) else None


def per_batch_output(cur, product):
    """Booked pounds per batch under the rule: formula total x factor (2 decimals), or None."""
    f = factor(cur, product)
    if f is None:
        return None
    cur.execute('SELECT COALESCE(sum(quantity_lb),0) AS lb FROM batch_formulas WHERE product_id=%s', (product['id'],))
    total = float(cur.fetchone()['lb'])
    if total <= 0:
        return None
    return round(total * f, 2)


def applies_to_product_id(cur, product_id):
    if not product_id or not live(cur):
        return False
    cur.execute('SELECT batch_yield_factor FROM products WHERE id=%s', (product_id,))
    row = cur.fetchone()
    return bool(row and row['batch_yield_factor'] is not None)


def _fmt(value):
    return f'{float(value):,.2f}'.rstrip('0').rstrip('.')


def _lot_facts(api, cur, lot_id):
    """Booked output (posted make lines), packed so far, posted yield differences, finished?"""
    cur.execute(f'''SELECT
            COALESCE(sum(tl.quantity_lb) FILTER (WHERE t.type='make' AND tl.quantity_lb>0),0) AS booked,
            COALESCE(-sum(tl.quantity_lb) FILTER (WHERE t.type='pack' AND tl.quantity_lb<0),0) AS packed,
            COALESCE(sum(tl.quantity_lb) FILTER (WHERE t.type='adjust' AND t.reason_code=%s),0) AS yield_lb
        FROM {api.POSTED_LINES} tl JOIN transactions t ON t.id=tl.transaction_id
        WHERE tl.lot_id=%s''', (REASON, lot_id))
    row = cur.fetchone()
    cur.execute('''SELECT EXISTS (SELECT 1 FROM batch_yield_differences d
                     JOIN ledger_current_transactions p ON p.id=d.pack_transaction_id
                    WHERE d.lot_id=%s AND d.kind='finished' AND p.effective_status='posted') AS finished''', (lot_id,))
    return {'booked_lb': float(row['booked']), 'packed_lb': float(row['packed']),
            'yield_lb': float(row['yield_lb']), 'finished': bool(cur.fetchone()['finished'])}


def _entry(lot, facts, quantity, difference, kind, finishes):
    booked = facts['booked_lb']
    total = round(facts['yield_lb'] + difference, 4)
    # Limits are decided on the exact share; the 3-decimal figure is for display only.
    share = total / booked * 100 if booked > EPSILON else None
    pct = round(share, 3) if share is not None else None
    within = share is not None and abs(share) <= AUTO_LIMIT_PCT + 1e-9
    return {'lot_id': lot['id'], 'lot_code': lot['lot_code'], 'product_id': lot['product_id'],
            'product_name': lot['product_name'], 'kind': kind, 'finishes': finishes,
            'booked_lb': round(booked, 4), 'packed_before_lb': round(facts['packed_lb'], 4),
            'this_pack_lb': round(float(quantity), 4), 'difference_lb': round(difference, 4),
            'total_difference_lb': total, 'difference_pct': pct, 'within_limit': within,
            'highlighted': share is not None and abs(share) > HIGHLIGHT_PCT and abs(total) > HIGHLIGHT_LB,
            'already_finished': facts['finished']}


def plan(api, cur, source, payload, input_plan, states, draft, lock=False):
    """Pack validate (prepare and commit): what this pack settles on each batch lot.

    Mutates draft: drops the shortages a within-limit over-pack replaces, adds
    draft['batch_yield'] (entries to post) and draft['batch_yield_notices'], and
    appends a blocker when a finish would write off more than the limit."""
    if factor(cur, source) is None:
        return
    # Picked by the person: pounds typed per lot, or batches listed with pounds blank (PR 269,
    # source_lot_ids; owner 2026-12-14). Only a FIFO pack, with no lot chosen, settles nothing.
    named = bool(payload.get('lot_allocations') or payload.get('source_lot_ids'))
    finishes = bool(payload.get('finishes_batch'))
    lots = {s['id']: s for s in states}
    entries, notices, blockers, absorbed = [], [], [], set()
    if finishes and not named:
        notices.append({'code': NOT_NAMED, 'requires_ack': False,
            'message': f'{source["name"]}: no batch lot was named, so nothing is settled. Choose the batch on the tag to finish it.',
            'message_es': f'{source["name"]}: no se eligió el lote, así que no se ajusta nada. Elige el lote de la etiqueta para terminarlo.'})
    named_ids = [item['lot_id'] for item in input_plan or [] if named and item['product_id'] == source['id']]
    batch_items = []
    for item in input_plan or []:
        if item['product_id'] != source['id'] or not named:
            continue
        facts = _lot_facts(api, cur, item['lot_id'])
        if facts['booked_lb'] <= EPSILON:
            continue                       # no Make on this lot: nothing to settle against
        batch_items.append((item, facts))
    # A pack that names several batches finishes the older ones; the newest is the
    # one still being packed, so it stays open (the review lists it if nobody finishes it).
    # Newest = latest received/made date, then highest id, over EVERY named lot of the
    # batch product (a lot with no Make, such as opening stock, counts too): the same lot
    # the lot-list split (pack_lot_list._newest) gives the remainder to.
    still_open = None
    if finishes and batch_items and len(set(named_ids)) > 1:
        cur.execute('SELECT id, coalesce(received_at, created_at) AS made_at FROM lots WHERE id = ANY(%s)',
                    (sorted(set(named_ids)),))
        still_open = max(cur.fetchall(), key=lambda r: (str(r['made_at'] or ''), r['id']))['id']
    if still_open is not None:
        lot = lots[still_open]
        notices.append({'code': DIFFERENCE, 'requires_ack': False,
            'message': f'{lot["product_name"]} lot {lot["lot_code"]}: this pack uses more than one batch, so the newest batch '
                       f'({lot["lot_code"]}) stays open; the older ones are finished.',
            'message_es': f'{lot["product_name"]} lote {lot["lot_code"]}: este empaque usa más de un lote, así que el más nuevo '
                          f'({lot["lot_code"]}) queda abierto; los anteriores se terminan.'})
    for item, facts in batch_items:
        lot = lots[item['lot_id']]
        on_hand, quantity = float(lot['on_hand_lb']), float(item['quantity_lb'])
        if on_hand < -EPSILON:
            continue                       # already below zero: a shortage case, not a yield difference
        lot_finishes = finishes and lot['id'] != still_open
        after = on_hand - quantity
        if after < -EPSILON:
            short = quantity - max(on_hand, 0.0)
            entry = _entry(lot, facts, quantity, short, 'over_pack', lot_finishes)
            if entry['within_limit']:
                entries.append(entry)
                absorbed.add(lot['id'])
            else:
                notices.append({'code': TOO_LARGE, 'requires_ack': False,
                    'message': (f'{lot["product_name"]} lot {lot["lot_code"]}: packing {_fmt(short)} lb more than the batch has '
                                f'would make its yield difference {entry["difference_pct"]:+.1f}% of the {_fmt(entry["booked_lb"])} lb booked, '
                                f'over the {AUTO_LIMIT_PCT:g}% limit, so a shortage opens instead.'),
                    'message_es': (f'{lot["product_name"]} lote {lot["lot_code"]}: empacar {_fmt(short)} lb más de lo que tiene el lote '
                                   f'deja una diferencia de {entry["difference_pct"]:+.1f}%, más del límite de {AUTO_LIMIT_PCT:g}%; se abre un faltante.')})
        elif lot_finishes:
            entry = _entry(lot, facts, quantity, -after if after > EPSILON else 0.0, 'finished', True)
            if entry['within_limit']:
                entries.append(entry)
            else:
                blockers.append({'code': TOO_LARGE, 'severity': 'block',
                    'message': (f'{lot["product_name"]} lot {lot["lot_code"]}: finishing the batch now would write off '
                                f'{_fmt(after)} lb ({entry["difference_pct"]:+.1f}% of the {_fmt(entry["booked_lb"])} lb booked), '
                                f'more than the {AUTO_LIMIT_PCT:g}% limit. If more of this batch will be packed later, untick '
                                '"This finishes the batch". Otherwise count the batch first.'),
                    'message_es': (f'{lot["product_name"]} lote {lot["lot_code"]}: terminar el lote ahora daría de baja '
                                   f'{_fmt(after)} lb ({entry["difference_pct"]:+.1f}% de {_fmt(entry["booked_lb"])} lb), más del límite de '
                                   f'{AUTO_LIMIT_PCT:g}%. Si se empacará más después, desmarca "Esto termina el lote"; si no, cuenta el lote primero.')})
    if absorbed:
        draft['shortages'] = [s for s in draft.get('shortages') or [] if s['lot_id'] not in absorbed]
    for entry in entries:
        if abs(entry['difference_lb']) <= EPSILON and entry['kind'] == 'finished':
            words, words_es = 'nothing left over', 'sin sobrante'
        else:
            words = f'yield difference {"+" if entry["difference_lb"] > 0 else ""}{_fmt(entry["difference_lb"])} lb'
            words_es = f'diferencia de rendimiento {"+" if entry["difference_lb"] > 0 else ""}{_fmt(entry["difference_lb"])} lb'
        tail = ' Highlighted on the owner\'s weekly view.' if entry['highlighted'] else ''
        tail_es = ' Se resalta en la vista semanal del dueño.' if entry['highlighted'] else ''
        notices.append({'code': DIFFERENCE, 'requires_ack': False,
            'message': (f'{entry["product_name"]} lot {entry["lot_code"]}: booked {_fmt(entry["booked_lb"])} lb; '
                        f'{"this finishes the batch" if entry["kind"] == "finished" else "packed more than the batch has"} '
                        f'with {words} (batch total {entry["difference_pct"]:+.1f}%). The batch ends at zero.{tail}'),
            'message_es': (f'{entry["product_name"]} lote {entry["lot_code"]}: registrado {_fmt(entry["booked_lb"])} lb; '
                           f'{"esto termina el lote" if entry["kind"] == "finished" else "se empacó más de lo que tiene el lote"} '
                           f'con {words_es} (total {entry["difference_pct"]:+.1f}%). El lote queda en cero.{tail_es}'),
            'refs': {'lot_id': entry['lot_id'], 'difference_lb': entry['difference_lb'],
                     'difference_pct': entry['difference_pct'], 'highlighted': entry['highlighted']}})
    draft['batch_yield'] = entries
    draft['batch_yield_notices'] = notices
    if blockers:
        if lock:
            # Commit re-reads the balances under the lot locks: refuse rather than post.
            raise HTTPException(409, {'error_code': TOO_LARGE, 'message': blockers[0]['message'],
                                      'message_es': blockers[0]['message_es'], 'blockers': blockers})
        draft['blockers'] = list(draft.get('blockers') or []) + blockers


def warnings(draft):
    return list(draft.get('batch_yield_notices') or [])


def record(api, cur, request, pack_transaction_id, entries):
    """Post each settled lot's yield difference in the pack's database transaction."""
    if not entries:
        return []
    cur.execute('SELECT occurred_at, created_at_source FROM transactions WHERE id=%s', (pack_transaction_id,))
    pack = cur.fetchone()
    actor_id, operator = api._entered_by_actor_id(request), api._operator_id(request)
    recorded = []
    for entry in entries:
        yield_tx = None
        delta = float(entry['difference_lb'])
        if abs(delta) > EPSILON:
            note = (f'Batch yield difference: {"+" if delta > 0 else ""}{_fmt(delta)} lb on lot {entry["lot_code"]} '
                    f'(booked {_fmt(entry["booked_lb"])} lb; {"batch finished" if entry["kind"] == "finished" else "packed more than booked"}; '
                    f'pack TX {pack_transaction_id})')
            cur.execute('''INSERT INTO transactions (type, timestamp, adjust_reason, notes, occurred_at, created_at_source,
                                                     operator_id, entered_by_actor_id, reason_code)
                           VALUES ('adjust', %s, %s, %s, %s, %s, %s, %s, %s)
                           RETURNING id, occurred_at, business_date''',
                        (api.get_plant_now(), 'Batch yield difference', note, pack['occurred_at'],
                         pack['created_at_source'], operator, actor_id, REASON))
            row = cur.fetchone()
            yield_tx = row['id']
            cur.execute('INSERT INTO transaction_lines (transaction_id, product_id, lot_id, quantity_lb) VALUES (%s,%s,%s,%s)',
                        (yield_tx, entry['product_id'], entry['lot_id'], delta))
            if api.trace_emit_enabled():
                api.emit_trace_event(cur, yield_tx, 'adjust', 'object', [(entry['lot_id'], 'adjusted', delta)],
                                     row['occurred_at'], row['business_date'], operator_id=api.actor_name(request))
        cur.execute('''INSERT INTO batch_yield_differences (lot_id, product_id, pack_transaction_id, yield_transaction_id, kind,
                           booked_lb, difference_lb, total_difference_lb, difference_pct, highlighted,
                           entered_by_actor_id, operator_id)
                       VALUES (%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s) RETURNING id''',
                    (entry['lot_id'], entry['product_id'], pack_transaction_id, yield_tx, entry['kind'],
                     entry['booked_lb'], delta, entry['total_difference_lb'], entry['difference_pct'] or 0,
                     entry['highlighted'], actor_id, operator))
        recorded.append(dict(entry, id=cur.fetchone()['id'], yield_transaction_id=yield_tx,
                             balance_after_lb=round(api.lot_on_hand(cur, entry['lot_id']), 4)))
    return recorded


# --- voids -------------------------------------------------------------------------

def linked_to_pack(cur, transaction_id):
    """Yield adjustments a pack posted (empty before migration 110)."""
    cur.execute("SELECT to_regclass('public.batch_yield_differences') IS NOT NULL AS ok")
    if not cur.fetchone()['ok']:
        return []
    cur.execute('''SELECT yield_transaction_id FROM batch_yield_differences
                   WHERE pack_transaction_id=%s AND yield_transaction_id IS NOT NULL ORDER BY id''', (transaction_id,))
    return [r['yield_transaction_id'] for r in cur.fetchall()]


def refuse_direct_correction(cur, transaction_id, event_type):
    """A yield adjustment follows its pack: void or restore the pack instead."""
    if event_type not in ('void', 'restore'):
        return
    cur.execute("SELECT to_regclass('public.batch_yield_differences') IS NOT NULL AS ok")
    if not cur.fetchone()['ok']:
        return
    cur.execute('SELECT pack_transaction_id FROM batch_yield_differences WHERE yield_transaction_id=%s', (transaction_id,))
    row = cur.fetchone()
    if row:
        raise HTTPException(409, {'error_code': 'YIELD_DIFFERENCE_FOLLOWS_PACK',
            'message': f'Transaction #{transaction_id} is the batch yield difference of pack #{row["pack_transaction_id"]}; '
                       f'{event_type} the pack instead and this follows it.',
            'message_es': f'La transacción #{transaction_id} es la diferencia de rendimiento del empaque '
                          f'#{row["pack_transaction_id"]}; corrige el empaque y esta lo sigue.'})


def refuse_unsafe_restore(api, cur, transaction_id):
    """Restoring (un-voiding) a pack that settled a batch also restores its yield
    difference, which was worked out against the batch as it stood then. Refuse when
    that is no longer safe: lock the batch lots first (the same lots a Pack commit locks),
    then refuse if
    * another posted pack recorded after this one has settled the same batch (the batch
      would be settled twice), or
    * the pack and its yield difference together would leave a batch below zero (a
      shortage must never appear without its SHORTAGE flag).
    Void the later pack first, or enter this pack again."""
    cur.execute("SELECT to_regclass('public.batch_yield_differences') IS NOT NULL AS ok")
    if not cur.fetchone()['ok']:
        return
    cur.execute('SELECT DISTINCT lot_id FROM batch_yield_differences WHERE pack_transaction_id=%s ORDER BY lot_id',
                (transaction_id,))
    lot_ids = [r['lot_id'] for r in cur.fetchall()]
    if not lot_ids:
        return
    cur.execute('SELECT id FROM lots WHERE id = ANY(%s) ORDER BY id FOR UPDATE', (lot_ids,))
    cur.execute('''SELECT o.pack_transaction_id AS other
                   FROM batch_yield_differences o
                   JOIN ledger_current_transactions p ON p.id=o.pack_transaction_id AND p.effective_status='posted'
                  WHERE o.lot_id = ANY(%s) AND o.pack_transaction_id > %s
                  ORDER BY o.pack_transaction_id LIMIT 1''', (lot_ids, transaction_id))
    row = cur.fetchone()
    if row:
        raise HTTPException(409, {'error_code': 'BATCH_ALREADY_FINISHED',
            'message': f'Pack #{transaction_id} settled its batch, but pack #{row["other"]} has settled the same batch since. '
                       f'Void pack #{row["other"]} first, or enter this pack again.',
            'message_es': f'El empaque #{transaction_id} ajustó su lote, pero el empaque #{row["other"]} lo ajustó después. '
                          f'Anula primero el empaque #{row["other"]}, o vuelve a registrar este empaque.'})
    for lot_id in lot_ids:
        cur.execute('''SELECT COALESCE(sum(tl.quantity_lb),0) AS lb FROM ledger_current_transaction_lines tl
                       WHERE tl.lot_id=%s AND (tl.transaction_id=%s OR tl.transaction_id IN (
                             SELECT yield_transaction_id FROM batch_yield_differences
                              WHERE pack_transaction_id=%s AND yield_transaction_id IS NOT NULL))''',
                    (lot_id, transaction_id, transaction_id))
        change = float(cur.fetchone()['lb'])
        after = float(api.lot_on_hand(cur, lot_id)) + change
        if after < -EPSILON:
            cur.execute('SELECT lot_code FROM lots WHERE id=%s', (lot_id,))
            code = cur.fetchone()['lot_code']
            raise HTTPException(409, {'error_code': 'BATCH_RESTORE_BELOW_ZERO',
                'message': f'Restoring pack #{transaction_id} would leave batch {code} at {_fmt(after)} lb, because the batch has '
                           f'changed since that pack settled it. Enter the pack again instead.',
                'message_es': f'Restaurar el empaque #{transaction_id} dejaría el lote {code} en {_fmt(after)} lb, porque el lote '
                              f'cambió desde que ese empaque lo ajustó. Vuelve a registrar el empaque.'})
